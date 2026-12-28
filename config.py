# Toggle debug verbosity. When DEBUG is True many extra details are printed to stdout.
DEBUG = False

# Directory names
SONGS_FOLDER = "songs"           # Where your audio files (.flac) live
LYRICS_FOLDER = "lyrics"         # Output folder where generated .lrc files are written
LYRICS_DB_FOLDER = ".lyrics_db"  # Persistent database of processed lyrics (normalized: "<Title> - <Artist>.lrc")
LOGS_FOLDER = ".logs"            # Root logs folder

# Transcription models to try (order = preference/try order)
TRANSCRIBE_MODELS = ["openai/whisper-large-v3-turbo", "openai/whisper-medium", "openai/whisper-small"]

# Paths / filenames
CREDENTIALS_PATH = "credentials.json"    # Optional (Genius token etc.)
LOG_NAME = ".log.txt"

# If True, when lyrics are not found on Genius
# the pipeline continues using the transcriptions (it chooses
# the transcription with fewer repeated words). If False (default),
# the run is aborted when lyrics are missing.
FALLBACK_TO_TRANSCRIPTION_ON_MISSING_LYRICS = False

# External synced-lyrics providers queried after LRCLIB via `syncedlyrics`
EXTERNAL_SYNCED_PROVIDERS = ["Musixmatch", "NetEase"]

# When True, legacy/ASR entries in .lyrics_db/ are checked against LRCLIB,
# Musixmatch, and NetEase first so human-timed LRCs automatically upgrade
# older ASR outputs (manual /editor edits and already-curated entries are never overwritten).
UPGRADE_UNTAGGED_DB_FROM_PROVIDERS = True
