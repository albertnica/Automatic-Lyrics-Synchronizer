"""
modules/external_providers.py
Multi-provider synchronized lyrics client (Musixmatch + NetEase) backed by `syncedlyrics`.

Why:
Provides high-quality community/catalog synced LRC lyrics after LRCLIB and before
Genius/Whisper ASR, with per-provider pacing, circuit-breaking on upstream auth/rate-limit
failures, duration sanity validation, and remix timestamp protection.
"""

import logging
import re
import time
from typing import Any, Dict, List, Optional

from modules.lrclib_client import (
    _REMIX_WORD_RE,
    _artist_tokens,
    _extract_core_title,
    _strip_feat_only,
    _synced_to_plain,
)
from modules.logs_manager import dbg, info, warn

logger = logging.getLogger(__name__)

_LRC_TS_RE = re.compile(r"^\s*\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$", re.MULTILINE)
_TRUNCATED_MARKERS = (
    "this lyrics is not for commercial use",
    "******* this lyrics is not for commercial use",
)

_UNSET = object()
_syncedlyrics_mod: Any = _UNSET


def _get_syncedlyrics() -> Any:
    """Lazily import `syncedlyrics` so startup stays fast and missing package degrades cleanly."""
    global _syncedlyrics_mod
    if _syncedlyrics_mod is _UNSET:
        try:
            import syncedlyrics as _sl
            # Silence noisy internal syncedlyrics HTTP/debug logs
            logging.getLogger("syncedlyrics").setLevel(logging.WARNING)
            _syncedlyrics_mod = _sl
        except Exception as e:
            warn(f"syncedlyrics package unavailable ({e}); skipping Musixmatch/NetEase lookup.")
            _syncedlyrics_mod = None
    return _syncedlyrics_mod


def _validate_synced_lrc(lrc_text: str, duration: Optional[float] = None) -> bool:
    """
    Validate that an LRC payload contains genuine synchronized lyrics matching track duration.

    Why:
    `syncedlyrics.search()` accepts a free-text query and returns only the LRC text without
    candidate duration metadata. Checking timestamp density, truncation banners, and duration
    bounds filters out homonymous false positives and 30% copyright previews.
    """
    if not lrc_text or not lrc_text.strip():
        return False

    low = lrc_text.lower()
    if any(marker in low for marker in _TRUNCATED_MARKERS):
        return False

    timestamps: List[float] = []
    non_empty_timed = 0
    for line in lrc_text.splitlines():
        m = _LRC_TS_RE.match(line)
        if not m:
            continue
        sec = int(m.group(1)) * 60.0 + float(m.group(2))
        timestamps.append(sec)
        if m.group(3).strip():
            non_empty_timed += 1

    if non_empty_timed < 4 or not timestamps:
        return False

    if duration and duration > 0:
        max_ts = max(timestamps)
        # Reject mismatched tracks whose lyrics run well past the audio file duration
        if max_ts > float(duration) + 18.0:
            dbg(f"external_providers: rejected LRC (max_ts={max_ts:.1f}s > dur={duration:.1f}s + 18s)")
            return False
        # Reject suspiciously short/truncated 30% previews on full-length songs
        if float(duration) >= 60.0 and max_ts < float(duration) * 0.25:
            dbg(f"external_providers: rejected truncated LRC (max_ts={max_ts:.1f}s < 25% of {duration:.1f}s)")
            return False

    return True


def _has_usable_plain_text(text: str) -> bool:
    """Verify plain lyrics contain enough lines and are not a truncated commercial preview."""
    if not text or not text.strip():
        return False
    low = text.lower()
    if any(marker in low for marker in _TRUNCATED_MARKERS):
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return len(lines) >= 4


class ExternalLyricsResolver:
    """
    Stateful per-run resolver for Musixmatch and NetEase via `syncedlyrics`.

    Maintains per-provider rate-limit pacing and a consecutive-error circuit breaker
    so temporary Musixmatch auth/rate-limit blocks never stall batch synchronization.
    """

    def __init__(
        self,
        providers: Optional[List[str]] = None,
        musixmatch_min_interval_s: float = 0.65,
        max_consecutive_errors: int = 3,
    ) -> None:
        self.providers: List[str] = list(providers) if providers else ["Musixmatch", "NetEase"]
        self.musixmatch_min_interval_s = musixmatch_min_interval_s
        self.max_consecutive_errors = max_consecutive_errors
        self._last_call_ts: Dict[str, float] = {}
        self._consecutive_errors: Dict[str, int] = {}
        self._disabled_providers: set = set()

    def _pace(self, provider: str) -> None:
        """Apply gentle per-provider spacing to minimize Musixmatch rate-limiting."""
        if provider.lower() != "musixmatch":
            return
        last = self._last_call_ts.get(provider)
        if last is not None:
            wait = self.musixmatch_min_interval_s - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        self._last_call_ts[provider] = time.monotonic()

    def _record_error(self, provider: str, err: Exception) -> None:
        count = self._consecutive_errors.get(provider, 0) + 1
        self._consecutive_errors[provider] = count
        dbg(f"external_providers: {provider} error #{count}: {err}")
        if count >= self.max_consecutive_errors and provider not in self._disabled_providers:
            self._disabled_providers.add(provider)
            warn(
                f"external_providers: pausing '{provider}' for the rest of this run "
                f"after {count} consecutive failures ({err})."
            )

    def _record_success(self, provider: str) -> None:
        self._consecutive_errors[provider] = 0

    def fetch_lyrics(
        self,
        track_name: str,
        artist_name: str,
        duration: Optional[float] = None,
        allow_plain: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Query configured external providers (Musixmatch, NetEase) in priority order.

        Returns:
            Dict with keys {'provider', 'source_tag', 'syncedLyrics', 'plainLyrics'}
            or None when no valid result is found.
        """
        sl = _get_syncedlyrics()
        if sl is None or not track_name or not artist_name:
            return None

        is_remix = bool(_REMIX_WORD_RE.search(track_name))
        clean_title = _strip_feat_only(track_name) or track_name.strip()
        core_title = _extract_core_title(track_name) or clean_title
        artists = _artist_tokens(artist_name)
        primary_artist = artists[0] if artists else artist_name.strip()

        # For remixes, `syncedlyrics` cannot verify whether the returned LRC is for the remix
        # or the original arrangement; request base lyrics only as plain text for Whisper alignment.
        query = f"{core_title if is_remix else clean_title} {primary_artist}".strip()
        if not query:
            return None

        # Pass 1: Synced LRC lookup (only trusted directly on non-remix tracks)
        if not is_remix:
            for provider in self.providers:
                if provider in self._disabled_providers:
                    continue
                self._pace(provider)
                try:
                    lrc = sl.search(query, synced_only=True, providers=[provider])
                    self._record_success(provider)
                except Exception as e:
                    self._record_error(provider, e)
                    continue

                if lrc and _validate_synced_lrc(lrc, duration=duration):
                    prov_key = provider.lower()
                    info(f"External synced hit ({provider}) for '{artist_name} - {track_name}'")
                    return {
                        "provider": provider,
                        "source_tag": f"{prov_key}_synced",
                        "syncedLyrics": lrc.strip(),
                        "plainLyrics": None,
                    }

        # Pass 2: Plain lyrics fallback (for remixes or when synced lookup missed and caller needs plain text)
        if allow_plain:
            for provider in self.providers:
                if provider in self._disabled_providers:
                    continue
                self._pace(provider)
                try:
                    raw = sl.search(query, plain_only=not is_remix, providers=[provider])
                    self._record_success(provider)
                except Exception as e:
                    self._record_error(provider, e)
                    continue

                if raw:
                    plain = _synced_to_plain(raw) if _LRC_TS_RE.search(raw) else raw.strip()
                    if _has_usable_plain_text(plain):
                        info(f"External plain lyrics hit ({provider}) for '{artist_name} - {track_name}'")
                        return {
                            "provider": provider,
                            "source_tag": f"{provider.lower()}_plain",
                            "syncedLyrics": None,
                            "plainLyrics": plain,
                        }

        return None
