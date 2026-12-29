"""
server/routers/lyrics.py
Endpoints for reading, parsing, and committing synchronized LRC lyrics files.

Why:
Supplies the dual-track LRC micro-editor with parsed timestamp cues and provides
atomic persistence back to both `lyrics/` and canonical `.lyrics_db/`.
"""

import json
import os
import re
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query

from config import LOGS_FOLDER, LYRICS_FOLDER, LYRICS_DB_FOLDER, SONGS_FOLDER
from modules import db_manager, decision_logic, utils as mutils
from server.schemas import (
    AsrModelRawOutput,
    AsrRawChunk,
    AsrRawResponse,
    AsrRawWord,
    LrcDocument,
    LrcSaveRequest,
    LyricLine,
    TrackPurgeResponse,
)

router = APIRouter(prefix="/api/lyrics", tags=["Lyrics"])

LRC_LINE_REGEX = re.compile(r"^\s*\[(\d+):(\d+(?:\.\d+)?)\](.*)$")
DEBUG_SCORE_REGEX = re.compile(r"^Final score:\s*([-+]?\d+(?:\.\d+)?)", re.MULTILINE)
_KNOWN_HF_ORGS = ("openai", "distil-whisper", "Qwen", "facebook", "Systran", "nvidia", "jonatasgrosman")


def parse_lrc_lines(raw_text: str) -> List[LyricLine]:
    """
    Parse raw LRC text into a structured list of LyricLine objects with numeric seconds.
    """
    lines: List[LyricLine] = []
    for line in raw_text.splitlines():
        line_clean = line.strip()
        match = LRC_LINE_REGEX.match(line_clean)
        if match:
            minutes = int(match.group(1))
            seconds = float(match.group(2))
            text = match.group(3).strip()
            total_seconds = round(minutes * 60 + seconds, 3)
            tag = f"[{minutes:02d}:{seconds:05.2f}]"
            lines.append(
                LyricLine(
                    time=total_seconds,
                    timestamp_tag=tag,
                    text=text,
                )
            )
    return lines


def _restore_model_display_name(model_key: str, preferred_model: Optional[str] = None) -> str:
    """
    Restore a slash-separated Hugging Face model ID from its sanitized log filename suffix.

    Why:
    Pipeline logs flatten '/' to '_' when building `<track>__<model>.jsonl` filenames.
    """
    if preferred_model and preferred_model.replace("/", "_").lower() == model_key.lower():
        return preferred_model
    for org in _KNOWN_HF_ORGS:
        prefix = f"{org}_"
        if model_key.lower().startswith(prefix.lower()):
            return f"{org}/{model_key[len(prefix):]}"
    return model_key


def _parse_asr_jsonl(jsonl_path: str) -> List[AsrRawChunk]:
    """
    Parse raw ASR chunk JSONL lines into validated AsrRawChunk items.
    """
    chunks: List[AsrRawChunk] = []
    try:
        with open(jsonl_path, "r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    obj = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                text = str(obj.get("text") or "").strip()
                ts = obj.get("timestamp")
                start: Optional[float] = None
                end: Optional[float] = None

                if isinstance(ts, (list, tuple)) and len(ts) >= 1 and ts[0] is not None:
                    try:
                        start = round(float(ts[0]), 3)
                    except (TypeError, ValueError):
                        start = None
                    if len(ts) >= 2 and ts[1] is not None:
                        try:
                            end = round(float(ts[1]), 3)
                        except (TypeError, ValueError):
                            end = None
                elif "start" in obj and obj["start"] is not None:
                    try:
                        start = round(float(obj["start"]), 3)
                    except (TypeError, ValueError):
                        start = None
                    if obj.get("end") is not None:
                        try:
                            end = round(float(obj["end"]), 3)
                        except (TypeError, ValueError):
                            end = None

                if start is None:
                    continue

                raw_words: List[AsrRawWord] = []
                tok_list = obj.get("tokens") or obj.get("words")
                if isinstance(tok_list, list):
                    for tok in tok_list:
                        if not isinstance(tok, dict):
                            continue
                        w_txt = str(tok.get("word") or tok.get("text") or "").strip()
                        if not w_txt:
                            continue
                        w_s = tok.get("start")
                        w_e = tok.get("end")
                        if w_s is None and isinstance(tok.get("timestamp"), (list, tuple)) and len(tok["timestamp"]) >= 1:
                            w_s = tok["timestamp"][0]
                            w_e = tok["timestamp"][1] if len(tok["timestamp"]) >= 2 else None
                        try:
                            w_s_f = max(0.0, round(float(w_s), 3))
                        except (TypeError, ValueError):
                            continue
                        try:
                            w_e_f = max(w_s_f, round(float(w_e), 3)) if w_e is not None else None
                        except (TypeError, ValueError):
                            w_e_f = None
                        raw_words.append(AsrRawWord(word=w_txt, start=w_s_f, end=w_e_f))

                chunks.append(AsrRawChunk(start=max(0.0, start), end=end, text=text, words=raw_words))
    except OSError:
        return []
    return chunks


def _read_debug_score(debug_log_path: str) -> Optional[float]:
    """
    Extract (or retroactively normalize) a 0-100% alignment confidence score from `*_debug.log`.
    """
    if not os.path.isfile(debug_log_path):
        return None
    try:
        with open(debug_log_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return decision_logic.parse_normalized_score_from_debug_log(content)
    except OSError:
        return None


@router.get("/{track_base}/asr-raw", response_model=AsrRawResponse)
async def get_asr_raw(
    track_base: str,
    preferred_model: Optional[str] = Query(
        None,
        description="Optional winning ASR model ID (e.g. openai/whisper-large-v3-turbo) to highlight first",
    ),
) -> AsrRawResponse:
    """
    Locate and return the latest raw ASR model JSONL transcriptions for a track under `.logs/`.

    Why:
    Allows the LRC micro-editor to inspect the exact timestamped words inferred by each ASR
    model before canonical lyric alignment, making hallucination triage and manual fixes fast.
    """
    safe_base = os.path.basename(track_base)
    if not os.path.isdir(LOGS_FOLDER):
        return AsrRawResponse(track_base=safe_base, available=False)

    prefix = f"{safe_base}__"
    run_dirs = sorted(
        (
            d
            for d in os.listdir(LOGS_FOLDER)
            if os.path.isdir(os.path.join(LOGS_FOLDER, d))
        ),
        reverse=True,
    )

    preferred_key = preferred_model.replace("/", "_").lower() if preferred_model else None

    for run_id in run_dirs:
        run_path = os.path.join(LOGS_FOLDER, run_id)
        try:
            entries = os.listdir(run_path)
        except OSError:
            continue

        raw_files = sorted(
            fname
            for fname in entries
            if fname.startswith(prefix)
            and fname.endswith(".jsonl")
            and not fname.endswith("_aligned.jsonl")
        )
        if not raw_files:
            continue

        models: List[AsrModelRawOutput] = []
        for fname in raw_files:
            model_key = fname[len(prefix) : -len(".jsonl")]
            jsonl_path = os.path.join(run_path, fname)
            chunks = _parse_asr_jsonl(jsonl_path)
            if not chunks:
                continue
            debug_path = os.path.join(run_path, f"{safe_base}__{model_key}_debug.log")
            score = _read_debug_score(debug_path)
            display_name = _restore_model_display_name(model_key, preferred_model)
            is_winner = bool(preferred_key and model_key.lower() == preferred_key)
            models.append(
                AsrModelRawOutput(
                    model=display_name,
                    model_key=model_key,
                    is_winner=is_winner,
                    score=score,
                    run_id=run_id,
                    chunks=chunks,
                )
            )

        if not models:
            continue

        # If caller didn't pass a winning model, mark the highest-scoring evaluated model as winner
        if not any(m.is_winner for m in models):
            scored = [m for m in models if m.score is not None]
            if scored:
                best = max(scored, key=lambda m: m.score if m.score is not None else float("-inf"))
                best.is_winner = True
            else:
                models[0].is_winner = True

        models.sort(
            key=lambda m: (
                0 if m.is_winner else 1,
                -(m.score if m.score is not None else float("-inf")),
                m.model,
            )
        )
        winner = next((m.model for m in models if m.is_winner), models[0].model)
        return AsrRawResponse(
            track_base=safe_base,
            available=True,
            winning_model=winner,
            models=models,
        )

    return AsrRawResponse(track_base=safe_base, available=False)


def _resolve_track_metadata(safe_base: str, folder: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """
    Locate the matching audio file for `safe_base` and extract its embedded (artist, title) tags.
    """
    search_dirs = [d for d in (folder, SONGS_FOLDER) if d and os.path.isdir(d)]
    for sdir in search_dirs:
        for ext in (".flac", ".mp3", ".wav", ".ogg", ".m4a"):
            audio_candidate = os.path.join(sdir, f"{safe_base}{ext}")
            if os.path.isfile(audio_candidate):
                meta = mutils.extract_audio_info(audio_candidate)
                return meta.get("artist"), meta.get("title")
    return None, None


@router.delete("/{track_base}/traceability", response_model=TrackPurgeResponse)
async def purge_track_traceability(
    track_base: str,
    folder: Optional[str] = Query(None, description="Optional source folder where song/LRC resides"),
) -> TrackPurgeResponse:
    """
    Remove all stored lyrics, canonical `.lyrics_db/` entry, `.sources.json` provenance,
    and per-track ASR log artifacts for a single song without touching the audio file.

    Why:
    Enables one-click clean reprocessing of any mis-matched, poorly aligned, or stale track.
    """
    safe_base = os.path.basename(track_base)
    deleted_files: List[str] = []

    # 1. Remove generated LRC in lyrics/ and optional custom source folder
    lrc_candidates = [os.path.join(LYRICS_FOLDER, f"{safe_base}.lrc")]
    if folder and os.path.isdir(folder):
        custom_lrc = os.path.join(folder, f"{safe_base}.lrc")
        if os.path.abspath(custom_lrc) != os.path.abspath(lrc_candidates[0]):
            lrc_candidates.append(custom_lrc)

    for candidate in lrc_candidates:
        if os.path.isfile(candidate):
            try:
                os.remove(candidate)
                deleted_files.append(candidate)
            except OSError as e:
                raise HTTPException(status_code=500, detail=f"Failed removing LRC '{candidate}': {e}")

    # 2. Resolve canonical (artist, title) from audio tags and remove .lyrics_db + .sources.json entry
    artist, title = _resolve_track_metadata(safe_base, folder)
    db_result = db_manager.delete_from_lyrics_db(title=title, artist=artist, track_base=safe_base)
    deleted_files.extend(db_result["removed_files"])

    # 3. Clear per-track ASR artifacts under .logs/<run_id>/<safe_base>__* (preserves .log.txt history)
    cleared_logs_count = 0
    if os.path.isdir(LOGS_FOLDER):
        log_prefix = f"{safe_base}__"
        for run_id in os.listdir(LOGS_FOLDER):
            run_path = os.path.join(LOGS_FOLDER, run_id)
            if not os.path.isdir(run_path):
                continue
            try:
                for fname in os.listdir(run_path):
                    if fname.startswith(log_prefix):
                        fpath = os.path.join(run_path, fname)
                        if os.path.isfile(fpath):
                            os.remove(fpath)
                            cleared_logs_count += 1
            except OSError:
                continue

    return TrackPurgeResponse(
        track_base=safe_base,
        resolved_title=title,
        resolved_artist=artist,
        deleted_files=deleted_files,
        removed_db_keys=db_result["removed_keys"],
        cleared_logs_count=cleared_logs_count,
    )


@router.get("/{track_base}", response_model=LrcDocument)
async def get_lyrics(track_base: str, folder: Optional[str] = Query(None, description="Optional folder to locate LRC")) -> LrcDocument:
    """
    Load an LRC file by song base name from custom folder, lyrics/ or .lyrics_db/.
    """
    safe_base = os.path.basename(track_base)
    lrc_path = os.path.join(LYRICS_FOLDER, f"{safe_base}.lrc")
    folder_lrc = os.path.join(folder, f"{safe_base}.lrc") if folder and os.path.isdir(folder) else None

    raw_content = ""
    exists = False

    if folder_lrc and os.path.isfile(folder_lrc):
        exists = True
        with open(folder_lrc, "r", encoding="utf-8", errors="replace") as f:
            raw_content = f.read()
    elif os.path.isfile(lrc_path):
        exists = True
        with open(lrc_path, "r", encoding="utf-8", errors="replace") as f:
            raw_content = f.read()
    elif os.path.isdir(LYRICS_DB_FOLDER):
        for fname in os.listdir(LYRICS_DB_FOLDER):
            if fname.lower().endswith(".lrc") and safe_base.lower() in fname.lower():
                candidate = os.path.join(LYRICS_DB_FOLDER, fname)
                exists = True
                with open(candidate, "r", encoding="utf-8", errors="replace") as f:
                    raw_content = f.read()
                break

    parsed_lines = parse_lrc_lines(raw_content) if raw_content else []

    return LrcDocument(
        track_base=safe_base,
        raw_content=raw_content,
        lines=parsed_lines,
        exists=exists,
    )


@router.put("/{track_base}", response_model=LrcDocument)
async def save_lyrics(
    track_base: str,
    payload: LrcSaveRequest,
    folder: Optional[str] = Query(None, description="Optional folder to save LRC alongside song")
) -> LrcDocument:
    """
    Commit edited LRC content to `lyrics/`, source folder (if present), and archive to canonical `.lyrics_db/`.
    """
    safe_base = os.path.basename(track_base)
    os.makedirs(LYRICS_FOLDER, exist_ok=True)
    lrc_path = os.path.join(LYRICS_FOLDER, f"{safe_base}.lrc")

    try:
        with open(lrc_path, "w", encoding="utf-8") as f:
            f.write(payload.raw_content)

        # Also write directly to custom source folder if provided
        if folder and os.path.isdir(folder):
            custom_lrc = os.path.join(folder, f"{safe_base}.lrc")
            with open(custom_lrc, "w", encoding="utf-8") as f:
                f.write(payload.raw_content)

        # Resolve canonical artist/title from matching audio tags before archiving as 'manual'
        artist, title = _resolve_track_metadata(safe_base, folder)

        if artist and title:
            db_manager.copy_to_lyrics_db(lrc_path, title, artist, source="manual")
        elif " - " in safe_base:
            parts = safe_base.split(" - ", 1)
            db_manager.copy_to_lyrics_db(lrc_path, parts[1].strip(), parts[0].strip(), source="manual")
        else:
            db_manager.copy_to_lyrics_db(lrc_path, safe_base, "Unknown Artist", source="manual")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to write LRC: {e}")

    parsed_lines = parse_lrc_lines(payload.raw_content)

    return LrcDocument(
        track_base=safe_base,
        raw_content=payload.raw_content,
        lines=parsed_lines,
        exists=True,
    )

