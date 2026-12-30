# Automatic Lyrics Synchronizer (Studio v2.5)

A high-performance Python 3.13+ synchronization pipeline and two-page Web Studio designed to retrieve, transcribe, word-align, and micro-edit synchronized `.lrc` lyrics for local audio libraries (`FLAC`, `MP3`, `WAV`, `M4A`, `OGG`).

Combines a multi-provider community lyrics waterfall (**LRCLIB**, **Musixmatch**, **NetEase**, and **Genius** fallback), a **20 ms word-level Whisper Cross-Attention DTW** ASR engine (plus **Distil-Whisper** and **Qwen3-ASR / ForcedAligner** support), normalized **0–100%** alignment confidence scoring, canonical provenance tracking (`.lyrics_db/.sources.json`), and a keyboard-driven 3-panel waveform micro-editor.

---

## Web Studio Previews

### 1. Synchronization & Model Discovery (`/sync`)
Minimalist setup featuring a native folder picker, Batch Directory vs. Individual Track modes, Hugging Face model search with local cache badges (`Ready` / `Download`), evaluation priority ordering, hover-documented execution modes, and live SSE progress streaming.

![Synchronization & Model Discovery](docs/screenshots/sync_studio.png)

### 2. 3-Panel LRC Studio & Micro-Editor (`/editor`)
3-column workspace with a collapsible Track Library (dynamic source/model filter chips, `A–Z` / `Created` / `Score` sorting, and 0–100% confidence badges), 60fps pointer-capture drag-to-scrub Wavesurfer.js deck with lyric tick markers and `x1 | x2` speed toggle, and a `Sync | Edit | RAW` cue timeline with clickable per-word ASR inspection.

![LRC Studio & Micro-Editor](docs/screenshots/lrc_editor.png)

---

## Key Features

### Multi-Tier Lyrics Waterfall & Provenance DB
1. **Canonical Database & Provenance Registry (`.lyrics_db/` + `.sources.json`)**:
   - Archives synchronized lyrics under canonical `<Title> - <Artist>.lrc` keys while recording exact provenance (`lrclib_synced`, `netease_synced`, `musixmatch_synced`, `asr`, `manual`), winning ASR model, and normalized confidence score.
   - Manual `/editor` edits and user-supplied local `.lrc` files are tagged `manual` and protected against automated overwrites.
2. **Local Overrides**: Automatically ingests user-dropped `.lrc` files (non-destructively) and supports local `<track>.txt` lyric overrides.
3. **LRCLIB Native REST Client**: Zero-dependency Python integration against `https://lrclib.net/api` (`/api/get` exact lookup + ranked `/api/search` fallback with artist normalization and remix duration protection).
4. **External Synced Providers (`syncedlyrics`)**: Queries **Musixmatch** and **NetEase** with pacing, circuit-breaking, duration validation, and remix safety—even when LRCLIB only returns plain lyrics—before falling back to ASR.
5. **Genius API Fallback**: Authenticated plain-text retrieval with multi-artist and remix-title fallback queries when synced providers miss.

### Granular Word-Level ASR & Alignment Engine
- **20 ms Whisper Cross-Attention DTW (`modules/whisper_transcription.py`)**:
  - Splits long audio into `16–28.5 s` windows along natural RMS energy valleys so words are not sliced mid-syllable.
  - Decodes in FP16 (`batch_size=1`) followed by a single teacher-forced forward pass over Whisper's calibrated `alignment_heads` + median filtering + monotonic DTW (`< 2 GB` peak VRAM on 8 GB GPUs, deterministic VRAM cleanup between models).
  - Refines inter-phrase silence gaps, strips common Whisper silence/outro hallucinations, and emits compact phrase chunks embedding exact per-word `tokens` (`[{word, start, end}]`).
- **Qwen3-ASR & Generic HF Fallback**: Native support for Alibaba's `Qwen3ASRModel` + `Qwen/Qwen3-ForcedAligner-0.6B`, with automatic fallback to `transformers.pipeline` for non-Whisper Hugging Face ASR architectures.
- **Strict Anchor Alignment & Vocal-Onset Interpolation (`modules/lyrics_checker.py`)**:
  - Sanitizes Genius Cyrillic homoglyphs (`е → e`, `а → a`, etc.), section headers (`[Chorus]`, `[Verse]`), and NetEase credit lines without altering genuine lyric line breaks or splitting acronyms/proper nouns.
  - Semi-global phonetic/fuzzy DP alignment records **only genuine positive matches** (never stealing timestamps from mismatches), estimates line starts via weighted word clusters with leading-word back-projection, prunes out-of-order conflicts via weighted LIS, and interpolates unanchored lines proportionally by syllable weight with vocal-band (`250–3500 Hz`) energy onset snapping.
- **Normalized 0–100% Confidence Scoring (`modules/decision_logic.py`)**:
  - Length-invariant confidence score combining sequential DP word F1 (`65%`) and anchored lyric-line coverage (`35%`), divided by the repetition-loop multiplier, so every track is directly comparable regardless of song length.

### Two-Page Web Studio
- **`/sync` Execution Modes**:
  - **Normal** *(both checkboxes unchecked)*: Restores existing `.lyrics_db/` entries instantaneously and only runs providers/ASR on new or reset tracks.
  - **Check LRCLIB / Musixmatch First**: Queries synced providers before `.lyrics_db/` to upgrade older non-manual entries while keeping `manual` edits untouched.
  - **Force ASR Multi-Model Evaluation**: Bypasses `.lyrics_db/` and pre-synced provider LRCs (using plain text only as reference) so all active ASR models run and compete on every track.
- **`/editor` Micro-Editing & Inspection**:
  - **Track Library**: Collapsible sidebar (`B`), instant search, live provenance filter chips (`All`, `ASR`, `Missing`, `Manual`, `LRCLIB`, `NetEase`, `MXM`, `DB`), contextual ASR model sub-filters, `A–Z` / `Created` / `Score` sorting, and traffic-light confidence badges (`≥ 75%` green, `50–74%` amber, `< 50%` red).
  - **Waveform Deck**: Click-or-drag scrubbing with floating `[mm:ss.xx]` hover preview, lyric cue tick markers, `x1 | x2` playback speed switch, full-width non-truncating track title, and one-click **Track Traceability Reset** (purges a track's LRC, `.lyrics_db/` entry, `.sources.json` key, and per-track `.logs/` artifacts without touching the audio file).
  - **`Sync | Edit | RAW` Modes**:
    - **`Sync`**: Manual-focus cue navigation (playback and scrubbing never steal your selected line), click any line to seek, hover `±50ms` / `±200ms` micro-nudges.
    - **`Edit`** (`E` toggle): Inline lyric editing, `Enter` to insert a line below, `Backspace` on empty line to delete, `+ Line at Playhead`, chronological `Sort`, and `Raw / Paste` bulk editor (supporting plain lyrics or LRC, including authoring from scratch for `Missing` tracks).
    - **`RAW`** *(shown whenever `.logs/` contains ASR output for the track)*: Multi-model switcher with normalized `%` scores, clickable per-word 20 ms chips that seek directly to each inferred word, `+ Cue` per segment, `Copy`, and `Use as Lyrics`.
- **Graceful Lifecycle Management**:
  - `Stop Server` button in the header cleanly shuts down the background Uvicorn process via `POST /api/shutdown`.

---

## Quick Start

### Prerequisites
- **Python 3.13+** (tested on Python 3.15 Windows AMD64)
- **CUDA-enabled PyTorch** (strongly recommended for fast local GPU Whisper DTW inference)
- **Windows / Linux / macOS**

### 1. Automated Setup (Windows)
Run `setup.bat` to install all dependencies (`requirements.txt`, `--no-deps qwen-asr==0.0.6`, and latest `syncedlyrics`), gracefully stop any running studio instance, and launch the Web Studio:
```powershell
.\setup.bat
```

### 1b. Manual Installation
```powershell
git clone https://github.com/your-username/Automatic-Lyrics-Synchronizer.git
cd Automatic-Lyrics-Synchronizer

pip install -r requirements.txt
pip install --no-deps qwen-asr==0.0.6
```

*(Optional) Install CUDA GPU-accelerated PyTorch:*
```powershell
pip install --force-reinstall torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
```

*(Optional) Credentials*: Create `credentials.json` in the project root for Genius API fallback and optional Hugging Face Hub authentication:
```json
{
  "genius_access_token": "YOUR_GENIUS_TOKEN",
  "HF_TOKEN": "YOUR_HF_TOKEN"
}
```

### 2. Launching the Web Studio
On Windows, double-click or execute `run.bat` to launch Uvicorn cleanly in the background (logs written to `.logs/server.log` and `.logs/server_error.log`), open the browser automatically, and close the launcher terminal:
```powershell
.\run.bat
```
Or run manually on any platform:
```powershell
python -m uvicorn server.main:app --host 127.0.0.1 --port 8585
```
Open **[http://127.0.0.1:8585](http://127.0.0.1:8585)** (`/sync` and `/editor`).

### 3. CLI Batch Mode
To run batch synchronization directly via terminal (delegates to the same `LyricsSyncService` pipeline):
```powershell
python main.py
```

---

## Keyboard Shortcuts (`/editor`)

| Shortcut | Action |
|---|---|
| **Drag** on waveform | Scrub audio smoothly at 60fps with live hover timecode |
| <kbd>Space</kbd> | Play / Pause audio |
| <kbd>Q</kbd> | Play immediately from the selected line's timestamp |
| <kbd>W</kbd> / <kbd>S</kbd> or <kbd>↑</kbd> / <kbd>↓</kbd> | Move selection to previous / next lyric line (without interrupting audio) |
| <kbd>A</kbd> / <kbd>D</kbd> or <kbd>←</kbd> / <kbd>→</kbd> | Seek audio backward / forward by 5 seconds |
| <kbd>Shift</kbd> + <kbd>A</kbd>/<kbd>D</kbd> or <kbd>←</kbd>/<kbd>→</kbd> | Fine-tune active line timestamp by ±50 ms |
| <kbd>R</kbd> | Stamp current playhead timestamp onto the active line |
| <kbd>E</kbd> | Toggle **Edit / Sync** mode |
| <kbd>B</kbd> | Toggle **Track Library** sidebar |
| <kbd>Ctrl</kbd> + <kbd>S</kbd> | Sort chronologically and save LRC to `lyrics/` & `.lyrics_db/` (protected as `manual`) |
| <kbd>Enter</kbd> *(Edit mode)* | Insert a new line below and focus it |
| <kbd>Backspace</kbd> *(Edit mode, empty line)* | Delete empty line and focus previous |
| <kbd>Esc</kbd> *(Edit mode)* | Blur active text field to return to playback hotkeys |

---

## REST API Overview

| Method & Endpoint | Description |
|---|---|
| `GET /api/songs` | List audio tracks with tags, LRC creation date, source, ASR model, and normalized `%` score |
| `GET /api/songs/stream/{filename}` | Stream audio directly to Wavesurfer.js |
| `GET /api/models/catalog` / `search` | Inspect local Hugging Face cache readiness and search ASR models |
| `POST /api/sync/run` & `GET /api/sync/stream/{task_id}` | Trigger batch/single sync jobs and subscribe to live SSE telemetry |
| `GET` / `PUT /api/lyrics/{track_base}` | Read parsed LRC cues or commit edits to `lyrics/` and `.lyrics_db/` (`source="manual"`) |
| `GET /api/lyrics/{track_base}/asr-raw` | Retrieve raw multi-model `.jsonl` chunks, 20 ms word timestamps, and normalized scores from `.logs/` |
| `DELETE /api/lyrics/{track_base}/traceability` | Purge a single track's LRC, canonical `.lyrics_db/` entry, `.sources.json` record, and per-track `.logs/` |
| `POST /api/shutdown` | Gracefully terminate the local Web Studio server |

---

## Project Structure

```text
Automatic-Lyrics-Synchronizer/
├── docs/
│   └── screenshots/              # Web Studio UI visual assets
│       ├── sync_studio.png
│       └── lrc_editor.png
├── modules/
│   ├── db_manager.py             # Canonical .lyrics_db/ storage & atomic .sources.json provenance index
│   ├── decision_logic.py         # Alignment-aware normalized 0-100% multi-model scoring engine
│   ├── external_providers.py     # Musixmatch & NetEase resolver via syncedlyrics (pacing + circuit breaker)
│   ├── ingest.py                 # Non-destructive folder prep & authoritative local LRC ingestion
│   ├── logs_manager.py           # Timestamped per-run logging (.logs/<run_id>/)
│   ├── lrc_postprocess.py        # LRC post-processing & duration-clamped trailing timestamp utilities
│   ├── lrc_writer.py             # JSONL-to-LRC serializer
│   ├── lrclib_client.py          # Native LRCLIB REST client (/api/get + ranked /api/search fallback)
│   ├── lyrics_checker.py         # Homoglyph sanitizer, strict phonetic/fuzzy DP, cluster/LIS & vocal-onset alignment
│   ├── lyrics_retrieving.py      # Genius API client with remix & multi-artist fallbacks
│   ├── model_manager.py          # Hugging Face model search & offline cache inspection
│   ├── pipeline.py               # Core LyricsSyncService multi-tier orchestrator
│   ├── utils.py                  # Mutagen audio metadata extraction & filename/timestamp helpers
│   └── whisper_transcription.py  # Valley-windowed Whisper Cross-Attention DTW (20ms) & Qwen3-ASR engine
├── server/
│   ├── folder_picker.py          # Native Windows Explorer dialog subprocess
│   ├── main.py                   # FastAPI application, favicon/static serving & graceful shutdown
│   ├── routers/                  # Modular API routers (songs, models, sync, lyrics)
│   └── schemas.py                # Pydantic V2 request & response schemas
├── web/
│   ├── index.html                # Page 1: Synchronization, model setup & live SSE telemetry
│   ├── editor.html               # Page 2: 3-Panel LRC Studio, drag-scrubbing waveform & Sync/Edit/RAW modes
│   ├── style.css                 # Obsidian glassmorphic studio stylesheet
│   ├── favicon.svg / favicon.ico # Custom browser tab icons
├── config.py                     # Global configuration, default models & provider settings
├── main.py                       # CLI batch entrypoint delegating to LyricsSyncService
├── setup.bat / run.bat           # Windows dependency setup & hidden background studio launcher
└── requirements.txt              # Production dependency manifest
```

---

## License & Credits
Licensed under the MIT License. Built with FastAPI, Wavesurfer.js, PyTorch, Hugging Face Transformers, Librosa, `syncedlyrics`, and Qwen3-ASR.
