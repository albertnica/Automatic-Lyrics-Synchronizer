"""
main.py
CLI entry point for Automatic Lyrics Synchronizer.

Why:
Delegates batch execution directly to the decoupled `LyricsSyncService` pipeline
so CLI runs share the exact same provider-first waterfall (LRCLIB -> Musixmatch/NetEase
-> DB fallback -> Genius -> multi-model ASR) and provenance tracking as the Web Studio.
"""

import sys

# Reconfigure stdout/stderr to UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from modules.pipeline import LyricsSyncService


def process_all() -> dict:
    """Run batch synchronization across the configured songs folder."""
    service = LyricsSyncService(
        progress_callback=lambda ev: print(f"[{ev.get('stage', 'INFO')}] {ev.get('message', '')}")
    )
    return service.process_tracks()


if __name__ == "__main__":
    process_all()
