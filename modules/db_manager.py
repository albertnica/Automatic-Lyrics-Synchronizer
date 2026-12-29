"""
db_manager.py
Minimal management of the lyrics output folder and the normalized lyrics DB.

Responsibilities:
- Ensure required folders exist.
- Initialize and clean output folders.
- Copy generated LRC files into the normalized DB using canonical "<Title> - <Artist>.lrc" names.
- Restore or search for exact/case-insensitive DB entries.
"""

import os
import glob
import json
import shutil
import time
from typing import Dict, Any, Optional
from .utils import sanitize_filename
from .logs_manager import dbg, info
from config import LYRICS_FOLDER, LYRICS_DB_FOLDER

SOURCES_INDEX_NAME = ".sources.json"

# Provenance tiers that represent human-verified or community-timed lyrics and
# should NOT be re-queried or overwritten by automated runs.
TRUSTED_DB_SOURCES = {
    "manual",
    "lrclib_synced",
    "musixmatch_synced",
    "netease_synced",
    "external_synced",
}


def _sources_index_path() -> str:
    """Return path to the canonical provenance index inside LYRICS_DB_FOLDER."""
    return os.path.join(LYRICS_DB_FOLDER, SOURCES_INDEX_NAME)


def _load_sources_index() -> Dict[str, Any]:
    """Load the provenance JSON index safely, returning an empty dict if absent or corrupt."""
    path = _sources_index_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        dbg(f"db_manager: failed loading {SOURCES_INDEX_NAME}: {e}")
        return {}


def _save_sources_index(data: Dict[str, Any]) -> None:
    """Persist the provenance JSON index atomically."""
    os.makedirs(LYRICS_DB_FOLDER, exist_ok=True)
    path = _sources_index_path()
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    except Exception as e:
        dbg(f"db_manager: failed saving {SOURCES_INDEX_NAME}: {e}")
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def record_db_source(
    db_filename: str,
    source: str,
    model: Optional[str] = None,
    score: Optional[float] = None,
) -> None:
    """
    Record the provenance of a canonical DB entry (e.g. 'manual', 'lrclib_synced',
    'musixmatch_synced', 'netease_synced', 'asr') along with ASR model/score when applicable.
    """
    if not db_filename or not source:
        return
    key = os.path.basename(db_filename).lower()
    index = _load_sources_index()
    entry: Dict[str, Any] = {
        "source": str(source),
        "updated_at": round(time.time(), 2),
    }
    if model:
        entry["model"] = str(model)
    if score is not None:
        try:
            entry["score"] = round(float(score), 2)
        except Exception:
            pass
    index[key] = entry
    _save_sources_index(index)


def load_all_db_metadata() -> Dict[str, Dict[str, Any]]:
    """
    Return the full provenance mapping keyed by lowercase DB filename.

    Why:
    Allows endpoints like `GET /api/songs` to enrich hundreds of tracks in O(1)
    memory lookups instead of re-reading `.sources.json` per track.
    """
    raw = _load_sources_index()
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            out[k.lower()] = v
        elif isinstance(v, str):
            out[k.lower()] = {"source": v}
    return out


def get_db_metadata(db_path: Optional[str]) -> Dict[str, Any]:
    """
    Return full provenance metadata ({'source', 'model', 'score', 'updated_at'})
    for a `.lyrics_db/` file, or an empty dict if untagged.
    """
    if not db_path:
        return {}
    key = os.path.basename(db_path).lower()
    entry = _load_sources_index().get(key)
    if isinstance(entry, dict):
        return dict(entry)
    if isinstance(entry, str):
        return {"source": entry}
    return {}


def get_db_source(db_path: Optional[str]) -> Optional[str]:
    """
    Return the recorded provenance string for a `.lyrics_db/` file, or None if untagged
    (e.g. legacy entries archived before provenance tracking).
    """
    return get_db_metadata(db_path).get("source")


def is_trusted_db_source(db_path: Optional[str]) -> bool:
    """
    Return True when the canonical DB entry is marked as manual or community-synced,
    meaning automated runs can restore it immediately without querying online providers.
    """
    return get_db_source(db_path) in TRUSTED_DB_SOURCES


def backfill_sources_from_logs(logs_folder: str, songs_folder: str) -> int:
    """
    Populate `.lyrics_db/.sources.json` from historical `.logs/*/.log.txt` run records
    for DB entries that do not yet have recorded provenance (never overwrites existing entries).

    Returns:
        Number of newly backfilled provenance entries.
    """
    import re
    from . import utils as mutils

    if not os.path.isdir(logs_folder) or not os.path.isdir(LYRICS_DB_FOLDER):
        return 0

    # Map track audio basename -> canonical DB filename (lowercase) using audio tags
    basename_to_db_key: Dict[str, str] = {}
    if os.path.isdir(songs_folder):
        for fname in os.listdir(songs_folder):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in {".flac", ".mp3", ".wav", ".ogg", ".m4a"}:
                continue
            meta = mutils.extract_audio_info(os.path.join(songs_folder, fname))
            a, t = meta.get("artist"), meta.get("title")
            if a and t:
                key = f"{sanitize_filename(f'{t} - {a}')}.lrc".lower()
                basename_to_db_key[fname] = key

    existing_db_keys = {f.lower() for f in os.listdir(LYRICS_DB_FOLDER) if f.lower().endswith(".lrc")}
    score_re = re.compile(r"(?:chosen_score|score)=([-\d.]+)")

    # Scan run logs chronologically so the newest historical event wins per track
    discovered: Dict[str, Dict[str, Any]] = {}
    log_files = sorted(glob.glob(os.path.join(logs_folder, "*", ".log.txt")))
    for lp in log_files:
        try:
            with open(lp, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    basename, status = parts[1].strip(), parts[2].strip()
                    extra = "\t".join(parts[3:]) if len(parts) > 3 else ""
                    db_key = basename_to_db_key.get(basename)
                    if not db_key or db_key not in existing_db_keys:
                        continue

                    if status.startswith("chosen:"):
                        model_name = status.split("chosen:", 1)[1].strip()
                        m_score = score_re.search(extra)
                        entry: Dict[str, Any] = {
                            "source": "asr",
                            "model": model_name,
                            "updated_at": round(time.time(), 2),
                        }
                        if m_score:
                            try:
                                entry["score"] = round(float(m_score.group(1)), 2)
                            except Exception:
                                pass
                        discovered[db_key] = entry
                    elif status in ("lrclib_synced_hit", "upgraded_lrclib_synced"):
                        discovered[db_key] = {"source": "lrclib_synced", "updated_at": round(time.time(), 2)}
                    elif status in ("musixmatch_synced_hit", "upgraded_musixmatch_synced"):
                        discovered[db_key] = {"source": "musixmatch_synced", "updated_at": round(time.time(), 2)}
                    elif status in ("netease_synced_hit", "upgraded_netease_synced"):
                        discovered[db_key] = {"source": "netease_synced", "updated_at": round(time.time(), 2)}
        except Exception as e:
            dbg(f"backfill_sources_from_logs: skipping {lp}: {e}")

    index = _load_sources_index()
    added = 0
    for k, meta_entry in discovered.items():
        if k not in index:
            index[k] = meta_entry
            added += 1

    if added > 0:
        _save_sources_index(index)
    return added


def ensure_folders():
    """
    Ensure the lyrics output and DB folders exist.
    """
    os.makedirs(LYRICS_FOLDER, exist_ok=True)
    os.makedirs(LYRICS_DB_FOLDER, exist_ok=True)


def initialize_folders():
    """
    Initialize (recreate) lyrics and DB folders, removing existing contents.
    """
    info("Initializing folders...")
    if os.path.exists(LYRICS_FOLDER):
        info(f"  Removing existing '{LYRICS_FOLDER}' directory...")
        shutil.rmtree(LYRICS_FOLDER)
    os.makedirs(LYRICS_FOLDER, exist_ok=True)
    os.makedirs(LYRICS_DB_FOLDER, exist_ok=True)
    dbg(f"created folders: {LYRICS_FOLDER}, {LYRICS_DB_FOLDER}")


def copy_to_lyrics_db(
    lrc_path: str,
    title: str,
    artist: str,
    source: Optional[str] = None,
    model: Optional[str] = None,
    score: Optional[float] = None,
):
    """
    Copy an LRC file into the canonical lyrics DB under a sanitized name and optionally
    record its provenance (source, ASR model, alignment score). Protects existing 'manual'
    entries unless source == 'manual'.
    """
    try:
        os.makedirs(LYRICS_DB_FOLDER, exist_ok=True)
        normalized_name = sanitize_filename(f"{title} - {artist}")
        db_filename = f"{normalized_name}.lrc"
        db_path = os.path.join(LYRICS_DB_FOLDER, db_filename)

        # Never let automated runs overwrite a hand-edited manual LRC
        if os.path.exists(db_path) and get_db_source(db_path) == "manual" and source != "manual":
            dbg(f"preserving manual DB entry (skipping automated overwrite): {db_filename}")
            return

        try:
            if os.path.exists(db_path):
                os.remove(db_path)
                dbg(f"removed existing DB entry to overwrite: {db_filename}")
            shutil.copy2(lrc_path, db_path)
            if source:
                record_db_source(db_filename, source, model=model, score=score)
            dbg(f"copied to DB: {db_filename} (source={source}, model={model})")
        except Exception as e:
            info(f"warning: error copying to DB: {e}")
    except Exception as e:
        info(f"warning: error copying to DB: {e}")


def restore_from_lyrics_db(title: str, artist: str, target_lrc_path: str) -> bool:
    """
    Restore a canonical LRC from the DB to a target path if it exists.
    """
    try:
        normalized_name = sanitize_filename(f"{title} - {artist}")
        db_filename = f"{normalized_name}.lrc"
        db_path = os.path.join(LYRICS_DB_FOLDER, db_filename)
        if os.path.exists(db_path):
            shutil.copy2(db_path, target_lrc_path)
            info(f"Restored from DB: {db_filename}")
            return True
        else:
            dbg(f"not found in DB: {db_filename}")
            return False
    except Exception as e:
        info(f"warning: error restoring from DB: {e}")
        return False


def search_similar_in_db(title: str, artist: str) -> Optional[str]:
    """
    Search for an exact or case-insensitive matching LRC in the DB and return its path.
    """
    try:
        if not os.path.exists(LYRICS_DB_FOLDER):
            return None
        target_norm = sanitize_filename(f"{title} - {artist}")
        target_filename = f"{target_norm}.lrc"
        target_path = os.path.join(LYRICS_DB_FOLDER, target_filename)
        if os.path.exists(target_path):
            info(f"Found exact DB entry: {target_filename}")
            return target_path
        # case-insensitive scan
        db_files = glob.glob(os.path.join(LYRICS_DB_FOLDER, "*.lrc"))
        target_lower = target_norm.lower()
        for f in db_files:
            base = os.path.splitext(os.path.basename(f))[0]
            if base.lower() == target_lower:
                info(f"Found DB entry by case-insensitive match: {os.path.basename(f)}")
                return f
        return None
    except Exception as e:
        info(f"warning: error searching DB: {e}")
        return None


def delete_from_lyrics_db(
    title: Optional[str],
    artist: Optional[str],
    track_base: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Remove a specific track's canonical `.lyrics_db/` LRC file and its `.sources.json`
    provenance entry so the pipeline treats it as brand-new on reprocessing.

    Why:
    Uses exact canonical key matching (case-insensitive) rather than loose substring search
    so resetting one song can never delete homonymous or similarly titled tracks.
    """
    candidate_keys = set()
    if title and artist:
        candidate_keys.add(f"{sanitize_filename(f'{title} - {artist}')}.lrc".lower())
    elif track_base:
        candidate_keys.add(f"{sanitize_filename(track_base)}.lrc".lower())
        if " - " in track_base:
            parts = track_base.split(" - ", 1)
            candidate_keys.add(
                f"{sanitize_filename(f'{parts[1].strip()} - {parts[0].strip()}')}.lrc".lower()
            )

    removed_files = []
    removed_keys = []

    if os.path.isdir(LYRICS_DB_FOLDER) and candidate_keys:
        for fname in list(os.listdir(LYRICS_DB_FOLDER)):
            if fname.lower() in candidate_keys:
                fpath = os.path.join(LYRICS_DB_FOLDER, fname)
                if os.path.isfile(fpath):
                    try:
                        os.remove(fpath)
                        removed_files.append(fpath)
                        info(f"Removed DB entry: {fname}")
                    except OSError as e:
                        dbg(f"db_manager: failed removing {fpath}: {e}")

    if candidate_keys:
        index = _load_sources_index()
        keys_to_pop = [k for k in index.keys() if k.lower() in candidate_keys]
        if keys_to_pop:
            for k in keys_to_pop:
                index.pop(k, None)
                removed_keys.append(k)
            _save_sources_index(index)

    return {
        "removed_files": removed_files,
        "removed_keys": removed_keys,
    }
