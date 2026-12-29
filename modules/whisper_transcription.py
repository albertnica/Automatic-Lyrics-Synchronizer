"""
modules/whisper_transcription.py
Granular word-level ASR transcription engine powered by Hugging Face Whisper
(Cross-Attention DTW) with Qwen3-ASR and generic HF pipeline fallbacks.

Why:
Standard `transformers.pipeline(..., chunk_length_s=30)` merges vocals into coarse
30-80s segments without word boundaries, while `return_timestamps="word"` inside
`generate()` retains all encoder/decoder attentions across every decoding step and
exhausts 8 GB consumer GPUs. This module separates fast single-window decoding from
a single teacher-forced forward pass over `alignment_heads` cross-attentions (~1.9 GB
peak VRAM, ~8s/track on RTX 3060 Ti) to produce true 20ms word-level timestamps.
"""

import gc
import logging
import os
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from config import TRANSCRIBE_MODELS
from .logs_manager import dbg, info, warn

# Lazy-loaded ML handles so FastAPI startup/reload and DB/LRCLIB-only runs
# do not pay the ~20s cold import cost of torch, transformers, librosa, and qwen_asr.
_UNSET = object()
pipeline: Any = _UNSET
transformers_logging: Any = _UNSET
AutoProcessor: Any = _UNSET
WhisperForConditionalGeneration: Any = _UNSET
Qwen3ASRModel: Any = _UNSET
torch: Any = _UNSET

# Reduce transformers telemetry and verbose logs before lazy import.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
try:
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("transformers.generation_utils").setLevel(logging.ERROR)
except Exception:
    pass

# Known Whisper hallucination phrases emitted on pure instrumental intros/outros.
_HALLUCINATION_EXACT = {
    "thanks for watching",
    "thank you for watching",
    "thanks for listening",
    "thank you for listening",
    "subscribe",
    "like and subscribe",
    "please subscribe",
    "music",
    "instrumental",
    "applause",
    "laughter",
    "silence",
    "subtitles by",
    "amara org",
    "mbc",
    "bye",
    "bye bye",
    "thank you",
    "you",
}
_HALLUCINATION_CONTAINS = (
    "thanks for watching",
    "thank you for watching",
    "thanks for listening",
    "thank you for listening",
    "subtitles by",
    "subscribe to my channel",
    "like and subscribe",
)


def _get_torch() -> Any:
    """Lazily import PyTorch on first ASR invocation."""
    global torch
    if torch is _UNSET:
        try:
            import torch as _torch
            torch = _torch
        except Exception:
            torch = None
    return torch


def _get_transformers_pipeline() -> Any:
    """Lazily import Hugging Face transformers.pipeline on first fallback ASR invocation."""
    global pipeline, transformers_logging
    if pipeline is _UNSET:
        try:
            from transformers import logging as _transformers_logging
            from transformers import pipeline as _pipeline
            pipeline = _pipeline
            transformers_logging = _transformers_logging
            try:
                transformers_logging.set_verbosity_error()
            except Exception:
                pass
        except Exception:
            pipeline = None
            transformers_logging = None
    return pipeline


def _get_whisper_classes() -> Tuple[Any, Any]:
    """Lazily import AutoProcessor and WhisperForConditionalGeneration."""
    global AutoProcessor, WhisperForConditionalGeneration, transformers_logging
    if AutoProcessor is _UNSET or WhisperForConditionalGeneration is _UNSET:
        try:
            from transformers import AutoProcessor as _AP
            from transformers import WhisperForConditionalGeneration as _WFCG
            from transformers import logging as _tl
            AutoProcessor = _AP
            WhisperForConditionalGeneration = _WFCG
            transformers_logging = _tl
            try:
                _tl.set_verbosity_error()
            except Exception:
                pass
        except Exception:
            AutoProcessor = None
            WhisperForConditionalGeneration = None
    return AutoProcessor, WhisperForConditionalGeneration


def _get_qwen_model_cls() -> Any:
    """Lazily import Qwen3ASRModel (and its nagisa tokenizer) only when a Qwen model is requested."""
    global Qwen3ASRModel
    if Qwen3ASRModel is _UNSET:
        try:
            from qwen_asr import Qwen3ASRModel as _Qwen3ASRModel
            Qwen3ASRModel = _Qwen3ASRModel
        except Exception:
            Qwen3ASRModel = None
    return Qwen3ASRModel


# Load HF_TOKEN from credentials if available
try:
    from modules.utils import load_credentials
    _creds = load_credentials()
    if "HF_TOKEN" in _creds and _creds["HF_TOKEN"]:
        os.environ["HF_TOKEN"] = _creds["HF_TOKEN"]
except Exception:
    pass


class _StderrFilter:
    """Filter specific noisy stderr patterns emitted by HF transformers."""

    def __init__(self, orig):
        self._orig = orig
        self._patterns = [
            "Using custom `forced_decoder_ids`",
            "Transcription using a multilingual Whisper will default to language detection",
            "The attention mask is not set and cannot be inferred from input",
        ]

    def write(self, s):
        try:
            for part in s.splitlines(keepends=True):
                if any(p in part for p in self._patterns):
                    continue
                self._orig.write(part)
        except Exception:
            self._orig.write(s)

    def flush(self):
        try:
            self._orig.flush()
        except Exception:
            pass

    def fileno(self):
        try:
            return self._orig.fileno()
        except Exception:
            return 1


def _detect_device(requested: Optional[int] = None) -> int:
    """Auto-detect CUDA device 0 when available, otherwise fall back to CPU (-1)."""
    torch_mod = _get_torch()
    if torch_mod is None:
        info("torch not available -> using CPU.")
        return -1
    try:
        if getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
            try:
                if torch_mod.cuda.device_count() > 0:
                    info("Auto-detected CUDA available -> using cuda:0")
                    return 0
            except Exception:
                dbg("torch.cuda APIs failed during device detection; falling back to CPU.")
                return -1
        info("CUDA not available -> using CPU.")
        return -1
    except Exception as e:
        dbg(f"_detect_device error: {e}")
        return -1


def _release_gpu_memory() -> None:
    """
    Reclaim Python references and CUDA caching-allocator blocks between models.

    Why:
    Sequential multi-model runs (e.g. large-v3-turbo -> medium -> small) on 8 GB GPUs
    otherwise accumulate cached VRAM across iterations and spill into slow Windows WDDM
    shared system memory.
    """
    gc.collect()
    torch_mod = torch if torch is not _UNSET else None
    if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
                if hasattr(torch_mod.cuda, "ipc_collect"):
                    torch_mod.cuda.ipc_collect()
        except Exception as e:
            dbg(f"_release_gpu_memory warning: {e}")


def is_qwen_model(model_name: str) -> bool:
    """Check if a model identifier corresponds to Alibaba's Qwen ASR architecture."""
    return "qwen" in (model_name or "").lower()


def is_whisper_model(model_name: str) -> bool:
    """Check if a model identifier belongs to the Whisper / Distil-Whisper family."""
    low = (model_name or "").lower()
    return "whisper" in low and not is_qwen_model(low)


def is_hallucination_text(text: str) -> bool:
    """
    Detect classic Whisper silence/outro hallucinations (e.g. 'Thanks for watching!', 'Music').
    """
    norm = re.sub(r"[^a-z0-9\s]", "", (text or "").lower()).strip()
    norm = re.sub(r"\s+", " ", norm)
    if not norm:
        return True
    if norm in _HALLUCINATION_EXACT:
        return True
    for phrase in _HALLUCINATION_CONTAINS:
        if phrase in norm and len(norm) <= len(phrase) + 14:
            return True
    return False


def _load_audio_mono_16k(audio_path: str) -> Tuple[np.ndarray, int]:
    """
    Load an audio file as float32 mono at 16 kHz using librosa (with soundfile fallback).
    """
    sr_target = 16000
    try:
        import librosa
        y, sr = librosa.load(audio_path, sr=sr_target, mono=True)
        return np.asarray(y, dtype=np.float32), int(sr)
    except Exception as e:
        dbg(f"librosa.load failed for {audio_path} ({e}); trying soundfile fallback")
        import soundfile as sf
        from scipy.signal import resample_poly
        data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != sr_target:
            gcd = int(np.gcd(sr, sr_target))
            data = resample_poly(data, sr_target // gcd, sr // gcd).astype(np.float32)
        return np.asarray(data, dtype=np.float32), sr_target


def _split_audio_at_energy_valleys(
    y: np.ndarray,
    sr: int,
    min_win: float = 16.0,
    target_win: float = 24.0,
    max_win: float = 28.5,
) -> List[Tuple[float, float]]:
    """
    Partition long audio into <=28.5s windows split at local RMS energy valleys.

    Why:
    Blind 30s cuts slice mid-word and lose syllables across boundaries. Choosing the
    quietest frame inside [min_win, max_win] aligns window edges with natural musical pauses.
    """
    dur = len(y) / float(sr)
    if dur <= max_win:
        return [(0.0, dur)]

    hop = 320  # 20ms at 16kHz
    hop_s = hop / float(sr)
    try:
        import librosa
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    except Exception:
        n_frames = max(1, len(y) // hop)
        trimmed = y[: n_frames * hop].reshape(n_frames, hop)
        rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)

    kernel_len = min(15, max(1, len(rms)))
    rms_smooth = np.convolve(rms, np.ones(kernel_len) / float(kernel_len), mode="same")

    windows: List[Tuple[float, float]] = []
    cur = 0.0
    while cur < dur - 0.35:
        if dur - cur <= max_win:
            windows.append((cur, dur))
            break
        lo_f = max(0, int((cur + min_win) / hop_s))
        hi_f = min(len(rms_smooth) - 1, int(min(dur, cur + max_win) / hop_s))
        if hi_f > lo_f:
            min_idx = int(np.argmin(rms_smooth[lo_f : hi_f + 1]))
            split_s = (lo_f + min_idx) * hop_s
        else:
            split_s = min(dur, cur + target_win)
        windows.append((cur, split_s))
        cur = split_s
    return windows


def _dtw_monotonic(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute standard monotonic Dynamic Time Warping path on a (N_tokens, N_frames) cost matrix.
    """
    n_rows, n_cols = cost.shape
    dp = np.full((n_rows + 1, n_cols + 1), np.inf, dtype=np.float64)
    trace = np.zeros((n_rows + 1, n_cols + 1), dtype=np.int8)
    dp[0, 0] = 0.0

    for i in range(1, n_rows + 1):
        row_cost = cost[i - 1]
        prev_dp = dp[i - 1]
        cur_dp = dp[i]
        cur_tr = trace[i]
        for j in range(1, n_cols + 1):
            c_diag = prev_dp[j - 1]
            c_up = prev_dp[j]
            c_left = cur_dp[j - 1]
            if c_diag <= c_up and c_diag <= c_left:
                cur_dp[j] = row_cost[j - 1] + c_diag
                cur_tr[j] = 0
            elif c_up <= c_left:
                cur_dp[j] = row_cost[j - 1] + c_up
                cur_tr[j] = 1
            else:
                cur_dp[j] = row_cost[j - 1] + c_left
                cur_tr[j] = 2

    i, j = n_rows, n_cols
    text_idxs: List[int] = []
    time_idxs: List[int] = []
    while i > 0 and j > 0:
        text_idxs.append(i - 1)
        time_idxs.append(j - 1)
        mv = trace[i, j]
        if mv == 0:
            i -= 1
            j -= 1
        elif mv == 1:
            i -= 1
        else:
            j -= 1
    text_idxs.reverse()
    time_idxs.reverse()
    return np.asarray(text_idxs, dtype=np.int32), np.asarray(time_idxs, dtype=np.int32)


def _refine_word_boundaries(words: List[Dict[str, Any]], seg_dur_s: float) -> List[Dict[str, Any]]:
    """
    Correct stretched DTW word spans across silent gaps and strip trailing window-end clumps.

    Why:
    Monotonic DTW must assign silent inter-phrase frames to an adjacent word. When a single
    word spans >1.8s and the next word begins right at its end, the silence preceded the word,
    so pulling its start forward to the real speech onset prevents multi-second early drift.
    """
    if not words:
        return []

    # 1. Strip degenerate trailing hallucination clumps squeezed into <=0.05s at window end
    cleaned = [dict(w) for w in words]
    while (
        len(cleaned) >= 3
        and (cleaned[-1]["start"] - cleaned[-3]["start"]) <= 0.05
        and cleaned[-1]["start"] >= max(0.0, seg_dur_s - 0.6)
    ):
        clump_t = cleaned[-1]["start"]
        while cleaned and abs(cleaned[-1]["start"] - clump_t) <= 0.05:
            cleaned.pop()

    if not cleaned:
        return []

    # 2. Compute robust median normal word duration to bound anomalous silence stretches
    durs = [w["end"] - w["start"] for w in cleaned if 0.04 <= (w["end"] - w["start"]) <= 1.5]
    typical_word_dur = float(np.median(durs)) if durs else 0.38
    typical_word_dur = max(0.22, min(0.55, typical_word_dur))
    max_normal_dur = max(1.6, typical_word_dur * 3.5)

    n = len(cleaned)
    for i, w in enumerate(cleaned):
        dur = w["end"] - w["start"]
        if dur <= max_normal_dur:
            continue
        # If the following word begins immediately at this word's end, silence was BEFORE this word
        next_starts_immediately = (i + 1 < n) and (cleaned[i + 1]["start"] - w["end"] <= 0.18)
        prev_ends_immediately = (i > 0) and (w["start"] - cleaned[i - 1]["end"] <= 0.18)
        if next_starts_immediately and not prev_ends_immediately:
            w["start"] = max(w["start"], w["end"] - max(typical_word_dur * 1.35, 0.45))
        elif next_starts_immediately:
            # Long silence stretched across the word right before the next phrase
            w["start"] = max(w["start"], w["end"] - max(typical_word_dur * 1.5, 0.55))
        else:
            # Silence trails after the end of a phrase
            w["end"] = min(w["end"], w["start"] + max_normal_dur)

    # 3. Guarantee non-decreasing starts and valid end >= start
    prev_s = 0.0
    for w in cleaned:
        w["start"] = max(prev_s, float(w["start"]))
        w["end"] = max(w["start"], float(w["end"]))
        prev_s = w["start"]
    return cleaned


def _extract_words_teacher_forced_dtw(
    model: Any,
    processor: Any,
    input_features: Any,
    seq_ids: List[int],
    seg_dur_s: float,
) -> List[Dict[str, Any]]:
    """
    Run a single teacher-forced decoder pass over `alignment_heads` cross-attention weights
    and apply median-filtered monotonic DTW to obtain 20ms word-level timestamps.
    """
    torch_mod = _get_torch()
    from scipy.signal import medfilt

    alignment_heads = getattr(model.generation_config, "alignment_heads", None)
    if not alignment_heads:
        n_layers = int(getattr(model.config, "decoder_layers", 12))
        n_heads = int(getattr(model.config, "decoder_attention_heads", 8))
        alignment_heads = [[l, h] for l in range(n_layers // 2, n_layers) for h in range(n_heads)]

    layer_to_heads: Dict[int, List[int]] = {}
    for layer_idx, head_idx in alignment_heads:
        layer_to_heads.setdefault(int(layer_idx), []).append(int(head_idx))

    tokenizer = processor.tokenizer
    ts_begin = tokenizer.convert_tokens_to_ids("<|0.00|>")
    eos_id = tokenizer.eos_token_id
    special_ids = set(tokenizer.all_special_ids)

    prompt_ids: List[int] = []
    content_ids: List[int] = []
    in_content = False
    for tid in seq_ids:
        if tid == eos_id:
            break
        if ts_begin is not None and tid >= ts_begin:
            in_content = True
            continue
        if tid in special_ids:
            if not in_content:
                prompt_ids.append(tid)
            continue
        in_content = True
        content_ids.append(tid)

    if not content_ids:
        return []

    full_txt = tokenizer.decode(content_ids, skip_special_tokens=True).strip()
    if is_hallucination_text(full_txt):
        return []

    if not prompt_ids:
        sot_id = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        prompt_ids = [sot_id if sot_id is not None else eos_id]

    clean_ids = prompt_ids + content_ids + [eos_id]
    decoder_input_ids = torch_mod.tensor(
        [clean_ids[:-1]],
        dtype=torch_mod.long,
        device=input_features.device,
    )
    n_frames = max(1, min(1500, int(round(seg_dur_s / 0.02))))

    start_step = max(0, len(prompt_ids) - 1)
    has_lead_row = start_step >= 1
    row_start = start_step - 1 if has_lead_row else start_step
    row_end = start_step + len(content_ids) + 1

    with torch_mod.no_grad():
        encoder_outputs = model.model.encoder(input_features)
        enc_hidden = encoder_outputs.last_hidden_state
        dec_out = model.model.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=enc_hidden,
            output_attentions=True,
            use_cache=False,
            return_dict=True,
        )
        cross_attns = dec_out.cross_attentions
        seq_len_ca = int(cross_attns[0].shape[2])
        row_end = min(row_end, seq_len_ca)
        head_mats = []
        for l_idx, h_list in sorted(layer_to_heads.items()):
            if l_idx >= len(cross_attns):
                continue
            layer_ca = cross_attns[l_idx][0]
            for h_idx in h_list:
                if h_idx < layer_ca.shape[0]:
                    head_mats.append(
                        layer_ca[h_idx, row_start:row_end, :n_frames].float().cpu().numpy()
                    )
        del dec_out, cross_attns, encoder_outputs, enc_hidden

    if not head_mats:
        return []

    weights = np.stack(head_mats, axis=0)
    std = weights.std(axis=-1, keepdims=True)
    mean = weights.mean(axis=-1, keepdims=True)
    weights = (weights - mean) / np.where(std > 1e-6, std, 1.0)
    if n_frames >= 7:
        weights = medfilt(weights, kernel_size=(1, 1, 7))
    matrix = weights.mean(axis=0)
    text_idxs, time_idxs = _dtw_monotonic(-matrix)

    offset = 1 if has_lead_row else 0
    n_content = len(content_ids)
    tok_starts = np.zeros(n_content, dtype=np.float64)
    tok_ends = np.zeros(n_content, dtype=np.float64)
    for ci in range(n_content):
        row = ci + offset
        mask = text_idxs == row
        if np.any(mask):
            frames = time_idxs[mask]
            tok_starts[ci] = frames[0] * 0.02
            tok_ends[ci] = (frames[-1] + 1) * 0.02
        elif ci > 0:
            tok_starts[ci] = tok_ends[ci - 1]
            tok_ends[ci] = tok_ends[ci - 1]

    # Merge subword tokens into clean words while preserving exact start/end boundaries
    words: List[Dict[str, Any]] = []
    cur_ids: List[int] = []
    cur_s: Optional[float] = None
    cur_e: float = 0.0
    for ci, tid in enumerate(content_ids):
        piece = tokenizer.decode([tid], skip_special_tokens=True)
        if not piece:
            continue
        if cur_ids and piece.startswith(" "):
            wtxt = tokenizer.decode(cur_ids, skip_special_tokens=True).strip()
            if wtxt:
                words.append({"word": wtxt, "start": float(cur_s), "end": float(max(cur_e, cur_s))})
            cur_ids = []
            cur_s = None
        if cur_s is None:
            cur_s = float(tok_starts[ci])
        cur_ids.append(tid)
        cur_e = float(tok_ends[ci])
    if cur_ids:
        wtxt = tokenizer.decode(cur_ids, skip_special_tokens=True).strip()
        if wtxt:
            words.append({"word": wtxt, "start": float(cur_s), "end": float(max(cur_e, cur_s))})

    return _refine_word_boundaries(words, seg_dur_s)


def _group_words_into_phrases(
    words: List[Dict[str, Any]],
    pause_threshold_s: float = 0.55,
    max_words: int = 10,
    max_span_s: float = 5.5,
) -> List[Dict[str, Any]]:
    """
    Group word-level DTW tokens into short, natural phrase segments embedding every word timestamp.

    Why:
    Produces crisp, human-inspectable chunks for the `/editor` RAW inspector while keeping
    full per-word timestamps in `chunk['tokens']` for precision lyric alignment.
    """
    if not words:
        return []

    phrases: List[Dict[str, Any]] = []
    cur: List[Dict[str, Any]] = []

    def _flush() -> None:
        nonlocal cur
        if not cur:
            return
        text = " ".join(w["word"] for w in cur).strip()
        if text and not is_hallucination_text(text):
            phrases.append({
                "timestamp": [round(float(cur[0]["start"]), 2), round(float(cur[-1]["end"]), 2)],
                "text": text,
                "tokens": [
                    {
                        "word": w["word"],
                        "start": round(float(w["start"]), 2),
                        "end": round(float(w["end"]), 2),
                    }
                    for w in cur
                ],
            })
        cur = []

    for w in words:
        if cur:
            gap = float(w["start"]) - float(cur[-1]["end"])
            prev_punct = cur[-1]["word"].endswith((".", "?", "!"))
            span = float(w["end"]) - float(cur[0]["start"])
            if gap >= pause_threshold_s or prev_punct or len(cur) >= max_words or span >= max_span_s:
                _flush()
        cur.append(w)
    _flush()
    return phrases


def _load_whisper_model_and_processor(model_name: str, device: int) -> Tuple[Any, Any]:
    """
    Load Whisper processor and model, preferring instant local cache before querying HF Hub.
    """
    proc_cls, model_cls = _get_whisper_classes()
    torch_mod = _get_torch()
    if proc_cls is None or model_cls is None or torch_mod is None:
        raise RuntimeError("transformers Whisper classes or PyTorch unavailable")

    dtype = torch_mod.float16 if device >= 0 else torch_mod.float32
    device_str = f"cuda:{device}" if device >= 0 else "cpu"

    orig_stderr = sys.stderr
    try:
        sys.stderr = _StderrFilter(orig_stderr)
        try:
            processor = proc_cls.from_pretrained(model_name, local_files_only=True)
            model = model_cls.from_pretrained(
                model_name,
                dtype=dtype,
                attn_implementation="eager",
                local_files_only=True,
            )
        except Exception:
            processor = proc_cls.from_pretrained(model_name)
            model = model_cls.from_pretrained(
                model_name,
                dtype=dtype,
                attn_implementation="eager",
            )
        model = model.to(device_str)
        model.eval()
        return processor, model
    finally:
        sys.stderr = orig_stderr


def _transcribe_whisper_granular(
    model_name: str,
    audio_path: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Transcribe `audio_path` using energy-valley windows and teacher-forced Whisper DTW
    to produce granular phrase segments with 20ms word-level timestamps.
    """
    torch_mod = _get_torch()
    if torch_mod is None:
        return None, "torch is not installed"

    actual_device = _detect_device(None)
    dtype = torch_mod.float16 if actual_device >= 0 else torch_mod.float32
    device_str = f"cuda:{actual_device}" if actual_device >= 0 else "cpu"

    processor = None
    model = None
    try:
        y, sr = _load_audio_mono_16k(audio_path)
        if len(y) < int(0.3 * sr):
            return None, "Audio clip too short for transcription"

        windows = _split_audio_at_energy_valleys(y, sr)
        processor, model = _load_whisper_model_and_processor(model_name, actual_device)

        all_words: List[Dict[str, Any]] = []
        orig_stderr = sys.stderr
        try:
            sys.stderr = _StderrFilter(orig_stderr)
            for w_start, w_end in windows:
                seg_audio = y[int(w_start * sr) : int(w_end * sr)]
                seg_dur = len(seg_audio) / float(sr)
                if seg_dur < 0.3:
                    continue

                inputs = processor(seg_audio, sampling_rate=sr, return_tensors="pt")
                input_features = inputs.input_features.to(device_str, dtype=dtype)

                with torch_mod.no_grad():
                    seq = model.generate(
                        input_features,
                        return_timestamps=True,
                        num_beams=1,
                        max_new_tokens=220,
                        condition_on_prev_tokens=False,
                    )

                seq_ids = seq[0].tolist()
                win_words = _extract_words_teacher_forced_dtw(
                    model, processor, input_features, seq_ids, seg_dur
                )
                for w in win_words:
                    all_words.append({
                        "word": w["word"],
                        "start": round(w_start + w["start"], 2),
                        "end": round(w_start + w["end"], 2),
                    })
                del input_features, seq
        finally:
            sys.stderr = orig_stderr

        phrases = _group_words_into_phrases(all_words)
        full_text = " ".join(p["text"] for p in phrases).strip()
        dbg(
            f"Granular Whisper DTW [{model_name}]: {len(all_words)} words -> "
            f"{len(phrases)} phrases across {len(windows)} windows."
        )
        return {
            "model": model_name,
            "result": {
                "text": full_text,
                "chunks": phrases,
                "words": all_words,
            },
        }, None
    except Exception as e:
        warn(f"Granular Whisper DTW failed for '{model_name}': {e}")
        return None, f"Granular Whisper DTW error for '{model_name}': {e}"
    finally:
        del model
        del processor
        _release_gpu_memory()


def _safe_pipeline_init(model_name: str, device: int, **kwargs):
    """Initialize a generic HF transformers ASR pipeline safely for non-Whisper models."""
    pipeline_fn = _get_transformers_pipeline()
    if pipeline_fn is None:
        return None, "transformers.pipeline unavailable"

    torch_mod = _get_torch()
    init_kwargs = dict(kwargs)
    if device >= 0 and torch_mod is not None:
        init_kwargs.setdefault("dtype", torch_mod.float16)
        init_kwargs.setdefault("batch_size", 4)
    else:
        if torch_mod is not None:
            init_kwargs.setdefault("dtype", torch_mod.float32)
        init_kwargs.setdefault("batch_size", 1)

    init_kwargs.setdefault("chunk_length_s", 30)
    init_kwargs.setdefault("ignore_warning", True)

    orig_stderr = sys.stderr
    try:
        sys.stderr = _StderrFilter(orig_stderr)
        p = pipeline_fn("automatic-speech-recognition", model=model_name, device=device, **init_kwargs)
        return p, None
    except Exception as e:
        dbg(f"pipeline init error for {model_name} on device {device}: {e}")
        return None, str(e)
    finally:
        sys.stderr = orig_stderr


def _safe_pipeline_call(pipeline_obj, audio_path: str, **kwargs):
    """Invoke a generic HF pipeline safely while filtering noisy stderr."""
    if pipeline_obj is None:
        return None, "Pipeline object is None"

    call_kwargs = dict(kwargs)
    if getattr(pipeline_obj, "type", "") == "seq2seq_whisper":
        gen_kwargs = dict(call_kwargs.get("generate_kwargs") or {})
        gen_kwargs.setdefault("num_beams", 1)
        gen_kwargs.setdefault("max_new_tokens", 192)
        gen_kwargs.setdefault("condition_on_prev_tokens", False)
        call_kwargs["generate_kwargs"] = gen_kwargs

    orig_stderr = sys.stderr
    try:
        sys.stderr = _StderrFilter(orig_stderr)
        out = pipeline_obj(audio_path, return_timestamps=True, **call_kwargs)
        return out, None
    except Exception as e:
        dbg(f"pipeline call error: {e}")
        return None, str(e)
    finally:
        sys.stderr = orig_stderr


def transcribe_with_qwen(model_name: str, audio_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Run speech recognition using native Qwen3ASRModel with ForcedAligner word timestamps.
    """
    qwen_cls = _get_qwen_model_cls()
    if qwen_cls is None:
        return None, "qwen-asr package is not installed."

    torch_mod = _get_torch()
    if torch_mod is None:
        return None, "torch package is not installed."

    model = None
    try:
        device_str = "cuda:0" if (getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available()) else "cpu"
        dtype = torch_mod.float16 if device_str.startswith("cuda") else torch_mod.float32

        info(f"Loading Qwen ASR model '{model_name}' on {device_str}...")
        aligner_id = "Qwen/Qwen3-ForcedAligner-0.6B"
        aligner_kwargs = dict(dtype=dtype, device_map=device_str)

        try:
            model = qwen_cls.from_pretrained(
                model_name,
                device_map=device_str,
                dtype=dtype,
                max_new_tokens=512,
                forced_aligner=aligner_id,
                forced_aligner_kwargs=aligner_kwargs,
            )
            has_aligner = True
        except Exception as align_err:
            dbg(f"ForcedAligner failed to load ({align_err}); falling back to base model.")
            model = qwen_cls.from_pretrained(
                model_name,
                device_map=device_str,
                dtype=dtype,
                max_new_tokens=512,
            )
            has_aligner = False

        info(f"Transcribing '{os.path.basename(audio_path)}' with Qwen ASR (aligner={has_aligner})...")
        res = model.transcribe(audio=audio_path, return_time_stamps=has_aligner)

        words: List[Dict[str, Any]] = []
        chunks: List[Dict[str, Any]] = []
        raw_text = ""

        if isinstance(res, list) and len(res) > 0:
            item = res[0]
            raw_text = getattr(item, "text", "")
            time_stamps = getattr(item, "time_stamps", None)
            if time_stamps:
                stamps_flat = (
                    time_stamps[0]
                    if (isinstance(time_stamps, list) and len(time_stamps) > 0 and isinstance(time_stamps[0], list))
                    else time_stamps
                )
                for stamp in stamps_flat:
                    s_start = float(getattr(stamp, "start_time", 0.0))
                    s_end = float(getattr(stamp, "end_time", s_start))
                    s_text = str(getattr(stamp, "text", "")).strip()
                    if s_text:
                        words.append({"word": s_text, "start": round(s_start, 2), "end": round(max(s_end, s_start), 2)})
            if words:
                chunks = _group_words_into_phrases(words)
        elif isinstance(res, dict):
            raw_text = res.get("text", "")
            if "chunks" in res:
                chunks = res["chunks"]
        else:
            raw_text = str(res)

        if not chunks and raw_text:
            chunks = [{"timestamp": [0.0, 9999.0], "text": raw_text}]

        return {"model": model_name, "result": {"chunks": chunks, "text": raw_text, "words": words}}, None
    except Exception as e:
        err_msg = f"Qwen ASR error: {e}"
        dbg(err_msg)
        return None, err_msg
    finally:
        del model
        _release_gpu_memory()


def transcribe_with_hf(model_name: str, audio_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Run speech recognition on Hugging Face models: uses the granular Cross-Attention DTW
    word-level engine for Whisper/Distil-Whisper, falling back to standard HF pipeline
    for non-Whisper architectures.
    """
    if is_whisper_model(model_name):
        res, err = _transcribe_whisper_granular(model_name, audio_path)
        if res is not None:
            return res, None
        warn(f"Falling back to standard HF pipeline for '{model_name}' after DTW error: {err}")

    actual_device = _detect_device(None)
    p = None
    try:
        p, init_err = _safe_pipeline_init(model_name, device=actual_device)
        if p is None:
            return None, f"Pipeline initialization failed for model '{model_name}': {init_err or 'unknown error'}"

        out, call_err = _safe_pipeline_call(p, audio_path)
        if out is None:
            return None, f"Pipeline execution failed for model '{model_name}': {call_err or 'no output'}"

        return {"model": model_name, "result": out}, None
    except Exception as e:
        return None, f"Pipeline error for '{model_name}': {e}"
    finally:
        del p
        _release_gpu_memory()


def transcribe_with_model(model_name: str, audio_path: str) -> Optional[Dict[str, Any]]:
    """
    Transcribe `audio_path` with `model_name`. Returns {'model':..., 'result':...} or None.
    """
    if is_qwen_model(model_name):
        res, _ = transcribe_with_qwen(model_name, audio_path)
        return res
    res, _ = transcribe_with_hf(model_name, audio_path)
    return res


def transcribe_iter_models(
    audio_path: str,
    run_folder: Optional[str] = None,
    models: Optional[List[str]] = None,
    status_hook: Optional[Callable[[str, str, str], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Try each configured model in order and collect successful transcription results.
    Dispatches real-time model status events to status_hook if provided.
    """
    results = []
    models_to_run = models if models else TRANSCRIBE_MODELS
    for m in models_to_run:
        info(f"Transcribing with model: {m}")
        if status_hook:
            status_hook(m, "start", "")

        if is_qwen_model(m):
            res, err = transcribe_with_qwen(m, audio_path)
        else:
            res, err = transcribe_with_hf(m, audio_path)

        if res:
            results.append(res)
            result_obj = res.get("result", {})
            chunk_count = len(result_obj.get("chunks", []))
            word_count = len(result_obj.get("words", []))
            detail = (
                f"({word_count} words / {chunk_count} phrases)"
                if word_count
                else f"({chunk_count} segments)"
            )
            if status_hook:
                status_hook(m, "success", detail)
            dbg(f"Model {m} succeeded {detail}.")
        else:
            if status_hook:
                status_hook(m, "failed", err or "ASR inference failed")
            dbg(f"Model {m} failed: {err}")
    return results
