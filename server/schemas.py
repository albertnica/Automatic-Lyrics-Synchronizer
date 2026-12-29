"""
server/schemas.py
Pydantic V2 schemas for API requests, responses, and real-time state.

Why:
Enforces strict contract validation, response integrity, and self-documenting
OpenAPI documentation for the Web Studio frontend.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class SongItem(BaseModel):
    """
    Representation of an audio file discovered in the songs folder.
    """
    filename: str = Field(..., description="Audio file base name including extension")
    path: str = Field(..., description="Absolute or relative file path")
    title: Optional[str] = Field(None, description="Extracted track title")
    artist: Optional[str] = Field(None, description="Extracted artist name")
    album: Optional[str] = Field(None, description="Extracted album name")
    duration: Optional[float] = Field(None, description="Track duration in seconds")
    has_lrc: bool = Field(False, description="True if a synchronized LRC exists in lyrics/ or .lyrics_db/")
    lrc_created_at: Optional[float] = Field(
        None,
        description="Unix timestamp of the resolved LRC file creation date, if available",
    )
    lrc_source: Optional[str] = Field(
        None,
        description="Provenance source of the LRC ('lrclib_synced', 'musixmatch_synced', 'netease_synced', 'asr', 'manual')",
    )
    lrc_model: Optional[str] = Field(
        None,
        description="ASR model identifier when generated via inference (e.g. 'openai/whisper-large-v3-turbo')",
    )
    lrc_score: Optional[float] = Field(
        None,
        description="Alignment decision score when generated via ASR inference",
    )


class ModelInfo(BaseModel):
    """
    Summary of an ASR model candidate from Hugging Face or local cache.
    """
    id: str = Field(..., description="Repository model identifier, e.g. openai/whisper-large-v3-turbo")
    name: str = Field(..., description="Human-readable model name")
    description: str = Field("", description="Model size, speed, and capability summary")
    is_cached: bool = Field(False, description="Whether the model weights are already downloaded locally")
    is_recommended: bool = Field(False, description="Whether this is a curated default model")
    downloads: Optional[int] = Field(0, description="Hugging Face download count")
    likes: Optional[int] = Field(0, description="Hugging Face like count")


class ModelCatalogResponse(BaseModel):
    """
    Initial catalog response providing curated choices and local cache status.
    """
    recommended: List[ModelInfo]
    cached_models: List[str]
    cache_dir: str


class SyncRequest(BaseModel):
    """
    Payload to trigger a synchronization job.
    """
    mode: str = Field("folder", description="'folder' to process directory or 'file' for single track")
    folder_path: Optional[str] = Field(None, description="Custom directory containing audio tracks")
    file_path: Optional[str] = Field(None, description="Specific audio path when mode is 'file'")
    models: Optional[List[str]] = Field(None, description="List of ASR models in priority order")
    force_asr: bool = Field(False, description="Whether to bypass LRCLIB/DB and force multi-model ASR transcription")
    refresh_from_providers: bool = Field(
        False,
        description="When True, query LRCLIB / Musixmatch / NetEase before .lyrics_db/ and overwrite non-manual DB entries when synced lyrics are found",
    )


class SyncTaskResponse(BaseModel):
    """
    Response acknowledging task creation.
    """
    task_id: str
    status: str
    message: str


class LyricLine(BaseModel):
    """
    Parsed line cue with second timestamp and text.
    """
    time: float = Field(..., description="Timestamp in seconds")
    timestamp_tag: str = Field(..., description="Original LRC format tag e.g. [01:23.45]")
    text: str = Field(..., description="Lyric text content")


class LrcDocument(BaseModel):
    """
    Full representation of an LRC lyric file for editor manipulation.
    """
    track_base: str
    raw_content: str
    lines: List[LyricLine]
    exists: bool


class LrcSaveRequest(BaseModel):
    """
    Payload for committing modified LRC content.
    """
    raw_content: str = Field(..., description="Full raw LRC formatted string")


class AsrRawWord(BaseModel):
    """
    Single word-level timestamp emitted by the granular DTW ASR engine.
    """
    word: str = Field(..., description="Inferred word text")
    start: float = Field(..., description="Word start timestamp in seconds")
    end: Optional[float] = Field(None, description="Word end timestamp in seconds")


class AsrRawChunk(BaseModel):
    """
    Single raw timestamped segment emitted by an ASR model before lyric alignment.
    """
    start: float = Field(..., description="Segment start timestamp in seconds")
    end: Optional[float] = Field(None, description="Segment end timestamp in seconds, if present")
    text: str = Field(..., description="Raw words inferred by the ASR model for this span")
    words: List[AsrRawWord] = Field(
        default_factory=list,
        description="Optional per-word DTW timestamps belonging to this segment",
    )


class AsrModelRawOutput(BaseModel):
    """
    Complete raw ASR transcription output for a single evaluated model on a track.
    """
    model: str = Field(..., description="Display model identifier, e.g. openai/whisper-large-v3-turbo")
    model_key: str = Field(..., description="Filesystem-safe model suffix used in log filenames")
    is_winner: bool = Field(False, description="True if this model produced the winning alignment")
    score: Optional[float] = Field(None, description="Decision engine alignment score from debug log, if available")
    run_id: str = Field(..., description="Run log folder identifier under .logs/")
    chunks: List[AsrRawChunk] = Field(default_factory=list, description="Chronological raw ASR chunks")


class AsrRawResponse(BaseModel):
    """
    Collection of raw ASR model transcriptions discovered in .logs/ for a track.
    """
    track_base: str
    available: bool = False
    winning_model: Optional[str] = None
    models: List[AsrModelRawOutput] = Field(default_factory=list)


class TrackPurgeResponse(BaseModel):
    """
    Audit summary returned after wiping all cached lyrics, DB provenance, and ASR logs for a track.
    """
    track_base: str
    resolved_title: Optional[str] = None
    resolved_artist: Optional[str] = None
    deleted_files: List[str] = Field(default_factory=list)
    removed_db_keys: List[str] = Field(default_factory=list)
    cleared_logs_count: int = 0


class ShutdownResponse(BaseModel):
    """
    Response confirming initiation of studio server shutdown.
    """
    message: str = Field(..., description="Status message of the shutdown command")


