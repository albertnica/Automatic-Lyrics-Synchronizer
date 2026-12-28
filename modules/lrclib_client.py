"""
modules/lrclib_client.py
Native client for LRCLIB REST API (https://lrclib.net).

Why:
Replaces external desktop binaries (e.g. LRCGET) with direct HTTP requests
to retrieve canonical synced and plain-text lyrics with zero system dependencies.
"""

import logging
import re
from difflib import SequenceMatcher
from typing import Optional, Dict, Any, List
import requests

logger = logging.getLogger(__name__)

LRCLIB_BASE_URL = "https://lrclib.net/api"
DEFAULT_USER_AGENT = "Automatic-Lyrics-Synchronizer/1.0.0 (https://github.com/alfa/Automatic-Lyrics-Synchronizer)"
TIMEOUT_SECONDS = 10

_REMIX_KEYWORDS = (
    "remix", "mix", "edit", "vip", "rework", "bootleg",
    "version", "extended", "acoustic", "live", "instrumental",
)
_REMIX_WORD_RE = re.compile(r"\b(?:" + "|".join(_REMIX_KEYWORDS) + r")\b", re.IGNORECASE)
_TRAILING_REMIX_CLAUSE_RE = re.compile(
    r"\s*[-–—]\s*[^-–—]*\b(?:" + "|".join(_REMIX_KEYWORDS) + r")\b.*$",
    re.IGNORECASE,
)
_FEAT_CUTOFF_RE = re.compile(r"(?i)\s*(?:[\(\[\{].*?[\)\]\}]|\b(?:feat\.?|ft\.?|featuring)\b.*)$")
_LRC_TAG_RE = re.compile(r"^\[\d+:\d+(?:\.\d+)?\]\s*")


def get_lyrics(
    track_name: str,
    artist_name: str,
    album_name: Optional[str] = None,
    duration: Optional[float] = None,
    timeout: int = TIMEOUT_SECONDS,
) -> Optional[Dict[str, Any]]:
    """
    Fetch exact lyrics record from LRCLIB using track metadata.

    Why:
    LRCLIB provides an exact-match endpoint (`/api/get`) that resolves directly
    to verified community lyrics when artist, title, and duration align closely.

    Args:
        track_name: Song title.
        artist_name: Primary artist or band name.
        album_name: Optional album name to refine matching.
        duration: Optional song duration in seconds (integer or float).
        timeout: HTTP request timeout in seconds.

    Returns:
        Dictionary containing 'syncedLyrics', 'plainLyrics', 'instrumental',
        and metadata fields, or None if no match is found or an error occurs.
    """
    if not track_name or not artist_name:
        logger.debug("LRCLIB get_lyrics skipped: missing track_name or artist_name")
        return None

    params: Dict[str, Any] = {
        "track_name": track_name.strip(),
        "artist_name": artist_name.strip(),
    }
    if album_name and album_name.strip():
        params["album_name"] = album_name.strip()
    if duration and duration > 0:
        params["duration"] = int(round(duration))

    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "application/json",
    }

    url = f"{LRCLIB_BASE_URL}/get"
    try:
        response = requests.get(url, params=params, headers=headers, timeout=timeout)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, dict):
                logger.info(
                    "LRCLIB hit: found lyrics for '%s - %s' (synced: %s, instrumental: %s)",
                    artist_name,
                    track_name,
                    bool(data.get("syncedLyrics")),
                    bool(data.get("instrumental")),
                )
                return data
        elif response.status_code == 404:
            logger.debug("LRCLIB: no exact match found for '%s - %s'", artist_name, track_name)
        else:
            logger.warning(
                "LRCLIB returned unexpected status code %s for '%s - %s'",
                response.status_code,
                artist_name,
                track_name,
            )
    except requests.RequestException as e:
        logger.warning("LRCLIB request failed for '%s - %s': %s", artist_name, track_name, e)

    return None


def search_lyrics(
    query: Optional[str] = None,
    track_name: Optional[str] = None,
    artist_name: Optional[str] = None,
    limit: int = 5,
    timeout: int = TIMEOUT_SECONDS,
) -> List[Dict[str, Any]]:
    """
    Search LRCLIB for candidate lyrics records.

    Why:
    When exact metadata lookup fails (e.g. slight duration mismatch or title variations),
    the search endpoint (`/api/search`) surfaces nearby candidates that can be ranked.

    Args:
        query: Generic search query string.
        track_name: Specific track title filter.
        artist_name: Specific artist filter.
        limit: Maximum number of candidate results to return.
        timeout: HTTP request timeout in seconds.

    Returns:
        List of matching dictionary records.
    """
    params: Dict[str, Any] = {}
    if query and query.strip():
        params["q"] = query.strip()
    if track_name and track_name.strip():
        params["track_name"] = track_name.strip()
    if artist_name and artist_name.strip():
        params["artist_name"] = artist_name.strip()

    if not params:
        return []

    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "application/json",
    }

    url = f"{LRCLIB_BASE_URL}/search"
    try:
        response = requests.get(url, params=params, headers=headers, timeout=timeout)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, list):
                return data[:limit]
    except requests.RequestException as e:
        logger.warning("LRCLIB search request failed: %s", e)

    return []


def _norm(text: Optional[str]) -> str:
    """Normalize text for case- and punctuation-insensitive matching."""
    if not text:
        return ""
    s = text.lower().replace("’", "'").replace("‘", "'").replace("`", "'")
    s = re.sub(r"[^\w\s']+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^the\s+", "", s)


def _strip_feat_only(title: str) -> str:
    """Remove only (feat. ...)/(ft. ...) credits while preserving remix descriptors in parens."""
    s = re.sub(r"(?i)[\(\[\{]\s*(?:feat\.?|ft\.?|featuring|with)\b[^\)\]\}]*[\)\]\}]", " ", title or "")
    s = re.sub(r"(?i)\s*\b(?:feat\.?|ft\.?|featuring)\b.*$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_feat_and_parens(title: str) -> str:
    """Remove parentheticals and trailing feat./ft. credits from a title."""
    s = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", title or "")
    s = re.sub(r"(?i)\s*\b(?:feat\.?|ft\.?|featuring)\b.*$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_core_title(title: str) -> str:
    """Extract base song title without remix clauses, parentheticals, or feat. tags."""
    s = _TRAILING_REMIX_CLAUSE_RE.sub("", title or "")
    s = _strip_feat_and_parens(s)
    s = re.sub(r"\s*[-–—]\s*$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _artist_tokens(artist: Optional[str]) -> List[str]:
    """Split collaborative artist credits into normalized individual artist names."""
    if not artist:
        return []
    cleaned = re.sub(r"(?i)\s*\b(?:feat\.?|ft\.?|featuring)\b.*$", "", str(artist))
    parts = re.split(r"\s*(?:,|&|/| x | and )\s*", cleaned, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p and p.strip()]


def _artist_matches(requested_artist: str, candidate_artist: Optional[str]) -> bool:
    """Return True if any normalized requested artist token matches the candidate artist."""
    if not requested_artist or not candidate_artist:
        return False
    cand_norm = _norm(candidate_artist)
    cand_tokens = [_norm(t) for t in _artist_tokens(candidate_artist)]
    req_tokens = [_norm(t) for t in _artist_tokens(requested_artist)]
    for rt in req_tokens:
        if not rt:
            continue
        if rt in cand_norm:
            return True
        for ct in cand_tokens:
            if ct and SequenceMatcher(None, rt, ct).ratio() >= 0.85:
                return True
    return SequenceMatcher(None, _norm(requested_artist), cand_norm).ratio() >= 0.85


def _synced_to_plain(synced_lrc: str) -> str:
    """Strip LRC timestamp tags to produce clean plain lyrics for ASR alignment."""
    lines = [_LRC_TAG_RE.sub("", ln).strip() for ln in synced_lrc.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def get_lyrics_with_fallback(
    track_name: str,
    artist_name: str,
    album_name: Optional[str] = None,
    duration: Optional[float] = None,
    timeout: int = TIMEOUT_SECONDS,
) -> Optional[Dict[str, Any]]:
    """
    Fetch lyrics from LRCLIB trying exact `/api/get` first, then ranked `/api/search`
    fallbacks across multi-artist splits, `(feat. ...)` cleanup, and remix base titles.

    Why:
    Collaborative EDM tracks and remixes rarely match `/api/get` verbatim because tags
    include multiple comma-separated artists or `- Remixer Remix` suffixes. When a remix
    or duration-mismatched entry is matched via `/api/search`, only `plainLyrics` is
    returned so downstream Whisper ASR aligns the lyrics to the remix's actual timing.
    """
    if not track_name or not artist_name:
        return None

    # 1. Fast exact lookup
    exact = get_lyrics(track_name, artist_name, album_name, duration, timeout=timeout)
    if exact and (exact.get("syncedLyrics") or exact.get("plainLyrics")):
        return exact

    is_remix_req = bool(_REMIX_WORD_RE.search(track_name))
    clean_title = _strip_feat_and_parens(track_name)
    core_title = _extract_core_title(track_name) or clean_title
    artists = _artist_tokens(artist_name)
    primary_artist = artists[0] if artists else artist_name.strip()

    # 2. Build ordered search queries from most specific to broadest
    search_attempts: List[Dict[str, Optional[str]]] = []
    seen_attempts = set()

    def _add_attempt(tn: Optional[str] = None, an: Optional[str] = None, q: Optional[str] = None) -> None:
        key = (tn or "", an or "", q or "")
        if key not in seen_attempts and any(key):
            seen_attempts.add(key)
            search_attempts.append({"track_name": tn, "artist_name": an, "query": q})

    if clean_title and primary_artist:
        _add_attempt(tn=clean_title, an=primary_artist)
    if core_title and primary_artist and core_title.lower() != clean_title.lower():
        _add_attempt(tn=core_title, an=primary_artist)
    if core_title and primary_artist:
        _add_attempt(q=f"{core_title} {primary_artist}")
    # Also try second listed artist in case primary credit is a remixer/collaborator
    if len(artists) > 1 and core_title:
        _add_attempt(tn=core_title, an=artists[1])

    candidates: List[Dict[str, Any]] = []
    seen_ids = set()
    for att in search_attempts:
        hits = search_lyrics(
            query=att["query"],
            track_name=att["track_name"],
            artist_name=att["artist_name"],
            limit=8,
            timeout=timeout,
        )
        for h in hits:
            hid = h.get("id")
            if hid is not None and hid in seen_ids:
                continue
            if not (h.get("syncedLyrics") or h.get("plainLyrics")):
                continue
            seen_ids.add(hid)
            candidates.append(h)
        if candidates:
            # Stop issuing extra HTTP queries once we have verified candidates
            break

    if not candidates:
        return None

    norm_req_full = _norm(_strip_feat_only(track_name))
    norm_req_core = _norm(core_title)

    scored: List[tuple] = []
    for cand in candidates:
        cand_track = cand.get("trackName") or ""
        cand_artist = cand.get("artistName") or ""
        if not _artist_matches(artist_name, cand_artist):
            continue

        cand_full = _norm(_strip_feat_only(cand_track))
        cand_core = _norm(_extract_core_title(cand_track))
        sim_full = SequenceMatcher(None, norm_req_full, cand_full).ratio() if norm_req_full and cand_full else 0.0
        sim_core = SequenceMatcher(None, norm_req_core, cand_core).ratio() if norm_req_core and cand_core else 0.0
        best_title_sim = max(sim_full, sim_core)
        if best_title_sim < 0.80:
            continue

        cand_dur = cand.get("duration")
        dur_diff = abs(float(cand_dur) - float(duration)) if (cand_dur and duration) else 999.0
        cand_is_remix = bool(_REMIX_WORD_RE.search(cand_track))

        # Only trust syncedLyrics when duration aligns closely and remix status matches
        can_use_synced = bool(cand.get("syncedLyrics")) and dur_diff <= 3.0 and (
            not is_remix_req or (cand_is_remix and sim_full >= 0.88)
        )

        # Rank: usable synced match > close duration > title similarity > plain lyrics length
        rank_key = (
            1 if can_use_synced else 0,
            1 if dur_diff <= 3.0 else 0,
            round(best_title_sim, 2),
            -dur_diff,
        )
        scored.append((rank_key, can_use_synced, cand))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)
    _, can_use_synced, best = scored[0]

    result = dict(best)
    if not can_use_synced:
        # Downgrade mismatched-duration/remix hits to plainLyrics so Whisper aligns timing accurately
        plain = (result.get("plainLyrics") or "").strip()
        if not plain and result.get("syncedLyrics"):
            plain = _synced_to_plain(result["syncedLyrics"])
        result["syncedLyrics"] = None
        result["plainLyrics"] = plain
        if not plain:
            return None

    logger.info(
        "LRCLIB fallback hit for '%s - %s' -> '%s - %s' (synced_applied=%s)",
        artist_name,
        track_name,
        result.get("artistName"),
        result.get("trackName"),
        bool(result.get("syncedLyrics")),
    )
    return result

