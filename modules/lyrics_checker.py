"""
modules/lyrics_checker.py
Word-level anchor alignment and acoustic-aware timestamp estimation engine.

Why:
Maps granular word-level ASR tokens onto authoritative reference lyrics without
ever stealing timestamps from mismatched words, collapsing distinct lines onto
identical timestamps, or letting single stopword false-matches pull verses off-beat.
"""

import csv
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

RE_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+", flags=re.UNICODE)

# Genius and scraped lyric pages often contain Cyrillic/Greek lookalike homoglyphs
# (e.g. Cyrillic 'е' U+0435 in "gеt" / "latе") that break ASCII regex tokenization.
_HOMOGLYPH_TABLE = str.maketrans({
    "\u0430": "a", "\u0410": "A",  # Cyrillic a
    "\u0435": "e", "\u0415": "E",  # Cyrillic e
    "\u043e": "o", "\u041e": "O",  # Cyrillic o
    "\u0440": "p", "\u0420": "P",  # Cyrillic p
    "\u0441": "c", "\u0421": "C",  # Cyrillic c
    "\u0443": "y", "\u0423": "Y",  # Cyrillic y
    "\u0445": "x", "\u0425": "X",  # Cyrillic x
    "\u0456": "i", "\u0406": "I",  # Cyrillic i
    "\u0455": "s", "\u0405": "S",  # Cyrillic s
    "\u043a": "k", "\u041a": "K",  # Cyrillic k
    "\u043c": "m", "\u041c": "M",  # Cyrillic m
    "\u0442": "t", "\u0422": "T",  # Cyrillic t
    "\u043d": "h", "\u041d": "H",  # Cyrillic h
    "\u0432": "b", "\u0412": "B",  # Cyrillic b
    "\u2019": "'", "\u2018": "'", "\u0060": "'", "\u02bc": "'",
    "\u201c": '"', "\u201d": '"',
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
})

# High-frequency function words that should not unilaterally anchor a long lyric line.
_STOPWORDS = {
    "a", "an", "the", "i", "me", "my", "you", "your", "we", "us", "he", "she", "it",
    "to", "of", "in", "on", "at", "by", "for", "and", "or", "but", "so", "is", "am",
    "are", "was", "be", "do", "no", "oh", "ooh", "yeah", "uh", "ah", "la", "na",
}

_SECTION_HEADER_RE = re.compile(
    r"^\s*\[(?:verse|chorus|pre-?chorus|post-?chorus|bridge|intro|outro|hook|refrain|drop|interlude|break|instrumental|spoken|solo)[^\]]*\]\s*$",
    re.IGNORECASE,
)
_NETEASE_CREDIT_RE = re.compile(
    r"^\s*(?:作词|作曲|编曲|制作人|混音|母带|和声|录音|词|曲)\s*[:：]",
)


def sanitize_lyric_text(text: str) -> str:
    """
    Normalize lookalike homoglyphs, curly quotes, and zero-width characters in lyric text.
    """
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text).translate(_HOMOGLYPH_TABLE)
    return cleaned


def normalize(s: str) -> str:
    """Normalize whitespace and lowercase a string for comparisons."""
    return re.sub(r"\s+", " ", sanitize_lyric_text(s).strip().lower())


def words_from_text(s: str) -> List[str]:
    """Extract normalized word tokens from text using the shared RE_WORD regex."""
    return [m.group(0) for m in RE_WORD.finditer(sanitize_lyric_text(s or ""))]


def _word_key(w: str) -> str:
    """Lowercase alphanumeric key stripping apostrophes so contractions match cleanly."""
    return re.sub(r"['’]+", "", sanitize_lyric_text(w).lower()).strip()


def _phonetic_skeleton(w: str) -> str:
    """
    Lightweight English/Romance phonetic skeleton for singing ASR tolerance
    (e.g. 'knew'/'new', 'piece'/'peace', 'wait'/'weight', 'carve'/'calm' rejected).
    """
    k = _word_key(w)
    if len(k) < 3:
        return k
    k = re.sub(r"^kn", "n", k)
    k = re.sub(r"^wr", "r", k)
    k = re.sub(r"ph", "f", k)
    k = re.sub(r"gh(?=[aeiou]|$)", "", k)
    k = re.sub(r"ck", "k", k)
    k = re.sub(r"c(?=[eiy])", "s", k)
    k = re.sub(r"c", "k", k)
    k = re.sub(r"qu", "kw", k)
    k = re.sub(r"z", "s", k)
    # Collapse consecutive duplicate letters and drop interior vowels
    k = re.sub(r"(.)\1+", r"\1", k)
    if len(k) <= 2:
        return k
    head = k[0]
    body = re.sub(r"[aeiouy]", "", k[1:])
    return head + body


def similarity(a: str, b: str) -> float:
    """Compute similarity ratio between two strings using SequenceMatcher."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _word_match_score(a_raw: str, b_raw: str) -> float:
    """
    Return a positive match quality score when lyric word `a_raw` genuinely matches
    ASR token `b_raw`, or a negative mismatch penalty (-2.2) otherwise.
    """
    a = _word_key(a_raw)
    b = _word_key(b_raw)
    if not a or not b:
        return -2.2

    is_stop = a in _STOPWORDS
    if a == b:
        return 2.2 if is_stop else 3.2

    # Singular/plural or minor suffix inflection (e.g. ghost/ghosts, piece/pieces)
    if len(a) >= 4 and len(b) >= 4 and (a.rstrip("s") == b.rstrip("s") or a.rstrip("ed") == b.rstrip("ed")):
        return 2.6

    sim = similarity(a, b)
    if sim >= 0.80 and min(len(a), len(b)) >= 3:
        return 2.2

    # Phonetic skeleton match for real homophones / sung vowel drift (never for tiny 1-2 char words)
    if min(len(a), len(b)) >= 4:
        sk_a = _phonetic_skeleton(a)
        sk_b = _phonetic_skeleton(b)
        if len(sk_a) >= 2 and sk_a == sk_b and sim >= 0.55:
            return 1.6

    return -2.2


def read_segments_flex(path: Path) -> List[Dict]:
    """Read a flexible segment file (JSON object/list or JSONL) and normalize to segments."""
    txt = path.read_text(encoding="utf-8", errors="replace")
    obj = None
    try:
        obj = json.loads(txt)
    except Exception:
        obj = None
    segments = []
    if isinstance(obj, dict) and "chunks" in obj and isinstance(obj["chunks"], list):
        for ch in obj["chunks"]:
            seg = normalize_chunk_entry(ch, default_audio=path.stem)
            if seg:
                segments.append(seg)
        return segments
    if isinstance(obj, list):
        for e in obj:
            seg = normalize_chunk_entry(e, default_audio=path.stem)
            if seg:
                segments.append(seg)
        if segments:
            return segments
    for line in txt.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            j = json.loads(s)
        except Exception:
            continue
        seg = normalize_chunk_entry(j, default_audio=path.stem)
        if seg:
            segments.append(seg)
    return segments


def normalize_chunk_entry(ch: Any, default_audio: Optional[str] = None) -> Optional[Dict]:
    """Normalize various chunk formats into a canonical segment dict or return None."""
    if not isinstance(ch, dict):
        return None
    audio = ch.get("audio_path")
    start = None
    end = None
    tokens = ch.get("tokens") or ch.get("words")

    if "timestamp" in ch:
        t = ch["timestamp"]
        if isinstance(t, (list, tuple)) and len(t) >= 2:
            try:
                start = float(t[0]) if t[0] is not None else None
                end = float(t[1]) if t[1] is not None else start
            except Exception:
                start = None
                end = None
    if "start" in ch or "end" in ch:
        try:
            if "start" in ch and ch["start"] is not None:
                start = float(ch["start"])
            if "end" in ch and ch["end"] is not None:
                end = float(ch["end"])
        except Exception:
            pass
    if (start is None or end is None) and tokens and isinstance(tokens, (list, tuple)):
        try:
            first, last = tokens[0], tokens[-1]
            s0 = first.get("start") if isinstance(first, dict) else None
            eN = last.get("end") if isinstance(last, dict) else None
            if start is None and s0 is not None:
                start = float(s0)
            if end is None and eN is not None:
                end = float(eN)
        except Exception:
            pass
    if start is None:
        return None
    if end is None:
        end = start
    if end < start:
        start, end = end, start
    text = ch.get("text", "")
    if isinstance(text, (list, tuple)):
        text = " ".join(map(str, text))
    text = sanitize_lyric_text(str(text)).strip()
    if not audio:
        audio = f"songs/{(default_audio or 'unknown')}.flac"
    return {"audio_path": audio, "start": start, "end": end, "text": text, "tokens": tokens}


def build_token_list(segments: List[Dict]) -> List[Dict]:
    """
    Build a flat chronological list of word tokens {'text','start','end','seg_idx','exact_ts'}
    preferring true per-word DTW timestamps in `seg['tokens']` when available.
    """
    toks: List[Dict] = []
    for s_idx, seg in enumerate(segments):
        seg_tokens = seg.get("tokens")
        if seg_tokens and isinstance(seg_tokens, list):
            for t in seg_tokens:
                if not isinstance(t, dict):
                    continue
                raw_w = str(t.get("word") or t.get("text") or "").strip()
                sub_words = words_from_text(raw_w)
                if not sub_words:
                    continue
                s = t.get("start")
                e = t.get("end")
                if s is None and isinstance(t.get("timestamp"), (list, tuple)) and len(t["timestamp"]) >= 2:
                    s, e = t["timestamp"][0], t["timestamp"][1]
                try:
                    s_f = float(s) if s is not None else float(seg["start"])
                    e_f = float(e) if e is not None else s_f
                except Exception:
                    s_f, e_f = float(seg["start"]), float(seg["end"])
                if e_f < s_f:
                    e_f = s_f
                n_sub = len(sub_words)
                sub_dur = (e_f - s_f) / n_sub if n_sub > 1 and e_f > s_f else 0.0
                for k, w in enumerate(sub_words):
                    ws = s_f + k * sub_dur
                    we = s_f + (k + 1) * sub_dur if sub_dur > 0 else e_f
                    toks.append({
                        "text": w,
                        "start": float(ws),
                        "end": float(we),
                        "seg_idx": s_idx,
                        "exact_ts": True,
                    })
        else:
            words = words_from_text(seg.get("text", ""))
            n = len(words)
            if n == 0:
                continue
            seg_s, seg_e = float(seg["start"]), float(seg["end"])
            dur = max(0.0, seg_e - seg_s)
            for i, w in enumerate(words):
                ws = seg_s + (i * dur / n) if dur > 0 else seg_s
                we = seg_s + ((i + 1) * dur / n) if dur > 0 else seg_e
                toks.append({
                    "text": w,
                    "start": float(ws),
                    "end": float(we),
                    "seg_idx": s_idx,
                    "exact_ts": False,
                })
    return toks


def align_words(lyric_words: List[str], token_words: List[str]) -> List[Optional[int]]:
    """
    Globally align reference lyric words to chronological ASR tokens via DP.

    Why:
    Uses a strict mismatch penalty (-2.2) heavier than skipping an ASR hallucination (-0.7)
    or a missed sung word (-1.1), and ONLY emits a token index when the pair actually has a
    positive lexical/phonetic match score — never stealing timestamps from mismatched words.
    """
    la = len(lyric_words)
    lb = len(token_words)
    if la == 0 or lb == 0:
        return [None] * la

    gap_lyric = -1.1  # lyric word missed by ASR
    gap_asr = -0.7    # extra / hallucinated ASR token skipped

    dp = np.zeros((la + 1, lb + 1), dtype=np.float32)
    bt = np.zeros((la + 1, lb + 1), dtype=np.int8)  # 0=diag, 1=up(skip lyric), 2=left(skip asr)
    for i in range(1, la + 1):
        dp[i, 0] = i * gap_lyric
        bt[i, 0] = 1
    for j in range(1, lb + 1):
        # Semi-global free leading ASR skip so intro noise doesn't bias alignment
        dp[0, j] = j * (gap_asr * 0.25)
        bt[0, j] = 2

    # Precompute word keys & skeletons once for fast O(la * lb) scoring
    a_keys = [_word_key(w) for w in lyric_words]
    b_keys = [_word_key(w) for w in token_words]
    a_stops = [k in _STOPWORDS for k in a_keys]
    a_skels = [_phonetic_skeleton(k) for k in a_keys]
    b_skels = [_phonetic_skeleton(k) for k in b_keys]

    pair_scores = np.full((la, lb), -2.2, dtype=np.float32)
    for i in range(la):
        ak = a_keys[i]
        if not ak:
            continue
        ak_stop = a_stops[i]
        ak_skel = a_skels[i]
        ak_r = ak.rstrip("s")
        for j in range(lb):
            bk = b_keys[j]
            if not bk:
                continue
            if ak == bk:
                pair_scores[i, j] = 2.2 if ak_stop else 3.2
            elif len(ak) >= 4 and len(bk) >= 4 and ak_r == bk.rstrip("s"):
                pair_scores[i, j] = 2.6
            elif abs(len(ak) - len(bk)) <= 3 and min(len(ak), len(bk)) >= 3:
                if ak_skel == b_skels[j] and len(ak_skel) >= 2 and min(len(ak), len(bk)) >= 4:
                    sim = SequenceMatcher(None, ak, bk).ratio()
                    if sim >= 0.80:
                        pair_scores[i, j] = 2.2
                    elif sim >= 0.55:
                        pair_scores[i, j] = 1.6
                elif ak[0] == bk[0] or ak[-1] == bk[-1]:
                    sim = SequenceMatcher(None, ak, bk).ratio()
                    if sim >= 0.80:
                        pair_scores[i, j] = 2.2

    for i in range(1, la + 1):
        p_row = pair_scores[i - 1]
        prev_row = dp[i - 1]
        cur_row = dp[i]
        cur_bt = bt[i]
        for j in range(1, lb + 1):
            sc_diag = prev_row[j - 1] + p_row[j - 1]
            sc_up = prev_row[j] + gap_lyric
            sc_left = cur_row[j - 1] + gap_asr
            if sc_diag >= sc_up and sc_diag >= sc_left:
                cur_row[j] = sc_diag
                cur_bt[j] = 0
            elif sc_up >= sc_left:
                cur_row[j] = sc_up
                cur_bt[j] = 1
            else:
                cur_row[j] = sc_left
                cur_bt[j] = 2

    # Allow free trailing ASR skip (outro noise) by picking best end column
    best_j = int(np.argmax(dp[la, :]))
    if dp[la, lb] >= dp[la, best_j] - 0.5:
        best_j = lb

    mapping: List[Optional[int]] = [None] * la
    i, j = la, best_j
    while i > 0 and j > 0:
        mv = bt[i, j]
        if mv == 0:
            # CRITICAL: only record genuine positive matches, NEVER mismatches!
            if pair_scores[i - 1, j - 1] > 0.0:
                mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif mv == 1:
            i -= 1
        else:
            j -= 1
    return mapping


def assign_segments_to_lines(
    segments: List[Dict],
    lyrics_lines: List[str],
    non_empty_idxs: List[int],
    max_window: int = 3,
    threshold: float = 0.5,
):
    """Assign ASR segments to lyric lines using the strict word alignment engine."""
    tokens = build_token_list(segments)
    token_words = [t["text"] for t in tokens]
    lyric_words: List[str] = []
    word_line_idx: List[int] = []
    for li, line in enumerate(lyrics_lines):
        for w in words_from_text(line):
            lyric_words.append(w)
            word_line_idx.append(li)

    if not lyric_words or not token_words:
        return {i: [] for i in range(len(lyrics_lines))}, [None] * len(segments)

    mapping = align_words(lyric_words, token_words)
    token_to_seg = [t.get("seg_idx") for t in tokens]

    seg_to_lines: List[Any] = [None] * len(segments)
    line_assignments: Dict[int, List[int]] = {i: [] for i in range(len(lyrics_lines))}

    line_to_token_idxs: Dict[int, List[int]] = {i: [] for i in range(len(lyrics_lines))}
    for widx, t_idx in enumerate(mapping):
        if t_idx is not None and 0 <= t_idx < len(tokens):
            line_to_token_idxs[word_line_idx[widx]].append(t_idx)

    for s_idx in range(len(segments)):
        matched_lines = []
        matched_count = 0
        for li, token_idxs in line_to_token_idxs.items():
            matched = [ti for ti in token_idxs if token_to_seg[ti] == s_idx]
            if matched:
                matched_lines.append(li)
                matched_count += len(matched)
        if matched_lines:
            a, b = min(matched_lines), max(matched_lines)
            seg_to_lines[s_idx] = (a, b, float(matched_count))
            for li in range(a, b + 1):
                if s_idx not in line_assignments[li]:
                    line_assignments[li].append(s_idx)

    return line_assignments, seg_to_lines


def compute_line_timestamps(
    line_assignments: Dict[int, List[int]],
    segments: List[Dict],
    lyrics_lines: List[str],
) -> Dict[int, Dict]:
    """
    Estimate precise per-line {'start', 'end', 'n_segments', 'confidence'} from
    word-level DTW token alignments using cluster-consistent anchor estimation,
    leading-word back-projection, and monotonic outlier scrubbing.
    """
    n_lines = len(lyrics_lines)
    line_timestamps: Dict[int, Dict] = {
        li: {"start": None, "end": None, "n_segments": len(line_assignments.get(li, [])), "confidence": 0.0}
        for li in range(n_lines)
    }

    tokens = build_token_list(segments)
    token_words = [t["text"] for t in tokens]
    lyric_words: List[str] = []
    word_meta: List[Tuple[int, int, int, bool]] = []  # (line_idx, pos_in_line, n_words_in_line, is_content)
    for li, line in enumerate(lyrics_lines):
        wlist = words_from_text(line)
        nw = len(wlist)
        for pos, w in enumerate(wlist):
            lyric_words.append(w)
            word_meta.append((li, pos, nw, _word_key(w) not in _STOPWORDS))

    if not lyric_words or not token_words:
        return line_timestamps

    mapping = align_words(lyric_words, token_words)

    per_line_matches: Dict[int, List[Dict[str, Any]]] = {li: [] for li in range(n_lines)}
    for widx, t_idx in enumerate(mapping):
        if t_idx is None or not (0 <= t_idx < len(tokens)):
            continue
        li, pos, nw, is_content = word_meta[widx]
        tok = tokens[t_idx]
        score = _word_match_score(lyric_words[widx], tok["text"])
        if score <= 0:
            continue
        per_line_matches[li].append({
            "pos": pos,
            "nw": nw,
            "start": float(tok["start"]),
            "end": float(tok["end"]),
            "is_content": is_content,
            "weight": (2.0 if is_content else 0.7) * (score / 3.0),
            "exact_ts": bool(tok.get("exact_ts", False)),
        })

    # Pass 1: Cluster-consistent per-line start/end estimation
    for li in range(n_lines):
        matches = per_line_matches[li]
        if not matches:
            continue
        nw = matches[0]["nw"]
        content_matches = [m for m in matches if m["is_content"]]

        # Reject weak single-stopword noise on multi-word lines
        if nw >= 4 and len(matches) == 1 and not content_matches:
            continue

        # Estimate local singing word duration from matched intra-line pairs
        rates = []
        for a_i in range(len(matches)):
            for b_i in range(a_i + 1, len(matches)):
                dp_pos = matches[b_i]["pos"] - matches[a_i]["pos"]
                dt = matches[b_i]["start"] - matches[a_i]["start"]
                if dp_pos > 0 and 0.08 * dp_pos <= dt <= 1.2 * dp_pos:
                    rates.append(dt / dp_pos)
        word_dur = float(np.median(rates)) if rates else 0.30
        word_dur = max(0.18, min(0.55, word_dur))

        # Back-project each matched word to an estimated line-start candidate
        candidates = []
        for m in matches:
            proj_start = max(0.0, m["start"] - m["pos"] * word_dur)
            candidates.append((proj_start, m))

        # Pick the tightest weighted cluster within +-2.2s to discard stray matches
        best_cluster: List[Dict[str, Any]] = []
        best_weight = -1.0
        for ref_start, _ in candidates:
            cluster = [m for ps, m in candidates if abs(ps - ref_start) <= 2.2]
            c_weight = sum(m["weight"] for m in cluster)
            if c_weight > best_weight:
                best_weight = c_weight
                best_cluster = cluster

        if not best_cluster:
            continue

        # Require meaningful support when a long line has only one tiny low-weight match
        if nw >= 6 and len(best_cluster) == 1 and not best_cluster[0]["is_content"]:
            continue

        best_cluster.sort(key=lambda m: m["pos"])
        first_m = best_cluster[0]
        last_m = best_cluster[-1]

        if first_m["pos"] == 0:
            est_start = first_m["start"]
        else:
            est_start = max(0.0, first_m["start"] - first_m["pos"] * word_dur)

        trailing_words = max(0, nw - 1 - last_m["pos"])
        est_end = max(est_start + 0.2, last_m["end"] + trailing_words * word_dur)

        coverage = len(best_cluster) / float(max(1, nw))
        conf = round(best_weight * (0.5 + coverage), 3)
        line_timestamps[li] = {
            "start": round(est_start, 3),
            "end": round(est_end, 3),
            "n_segments": len(line_assignments.get(li, [])),
            "confidence": conf,
        }

    # Pass 2: Global monotonic anchor validation (demote weak anchors that violate ordering)
    anchored = [li for li in range(n_lines) if line_timestamps[li]["start"] is not None]
    if len(anchored) >= 2:
        # Weighted Longest Non-Decreasing Subsequence over anchored lines
        m_len = len(anchored)
        dp_lis = [line_timestamps[anchored[i]]["confidence"] + 0.5 for i in range(m_len)]
        prev_lis = [-1] * m_len
        for i in range(m_len):
            si = line_timestamps[anchored[i]]["start"]
            for j in range(i):
                sj = line_timestamps[anchored[j]]["start"]
                if sj <= si + 0.05:
                    cand = dp_lis[j] + line_timestamps[anchored[i]]["confidence"] + 0.5
                    if cand > dp_lis[i]:
                        dp_lis[i] = cand
                        prev_lis[i] = j
        end_idx = int(np.argmax(dp_lis))
        keep = set()
        while end_idx != -1:
            keep.add(anchored[end_idx])
            end_idx = prev_lis[end_idx]

        for li in anchored:
            if li not in keep:
                line_timestamps[li] = {
                    "start": None,
                    "end": None,
                    "n_segments": line_timestamps[li]["n_segments"],
                    "confidence": 0.0,
                }

    # Clamp each anchor's end so it never overlaps the next anchor's start
    kept_anchored = [li for li in range(n_lines) if line_timestamps[li]["start"] is not None]
    for idx_k in range(len(kept_anchored) - 1):
        a = kept_anchored[idx_k]
        b = kept_anchored[idx_k + 1]
        if line_timestamps[a]["end"] > line_timestamps[b]["start"]:
            line_timestamps[a]["end"] = max(
                line_timestamps[a]["start"] + 0.15,
                line_timestamps[b]["start"] - 0.05,
            )

    return line_timestamps


def _compute_vocal_envelope(audio_path: Optional[str]) -> Tuple[Optional[np.ndarray], float, Optional[float]]:
    """
    Extract a lightweight vocal-band (250-3500 Hz) RMS envelope at 20ms frame resolution
    for snapping unanchored interpolated lines to real vocal entries after instrumental breaks.
    """
    if not audio_path:
        return None, 0.02, None
    try:
        import librosa
        from scipy.signal import butter, sosfiltfilt

        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        dur = len(y) / float(sr)
        if dur < 1.0:
            return None, 0.02, dur
        sos = butter(4, [250.0, 3500.0], btype="bandpass", fs=sr, output="sos")
        y_vocal = sosfiltfilt(sos, y).astype(np.float32)
        hop = 320  # 20ms
        rms = librosa.feature.rms(y=y_vocal, frame_length=1024, hop_length=hop)[0]
        rms_smooth = np.convolve(rms, np.ones(10) / 10.0, mode="same")
        return rms_smooth, hop / float(sr), dur
    except Exception:
        return None, 0.02, None


def _snap_to_vocal_onset(
    est_start: float,
    window_end: float,
    vocal_env: Optional[np.ndarray],
    hop_s: float,
) -> float:
    """
    If `est_start` falls inside an instrumental/silent dip before `window_end`, advance
    cleanly to the first strong vocal energy onset inside `[est_start, window_end]`.
    """
    if vocal_env is None or window_end <= est_start + 1.0:
        return est_start
    f0 = max(0, int(est_start / hop_s))
    f1 = min(len(vocal_env) - 1, int(window_end / hop_s))
    if f1 <= f0 + 10:
        return est_start
    seg = vocal_env[f0:f1]
    peak = float(np.percentile(seg, 90))
    if peak <= 1e-6:
        return est_start
    thresh = peak * 0.28
    # If already singing at est_start, keep est_start untouched
    if float(np.mean(seg[: min(10, len(seg))])) >= thresh:
        return est_start
    above = np.where(seg >= thresh)[0]
    if len(above) > 0:
        onset_f = f0 + int(above[0])
        return max(est_start, onset_f * hop_s - 0.10)
    return est_start


def _line_weight(line: str) -> float:
    """Proportional duration weight for a lyric line based on word & syllable length."""
    words = words_from_text(line)
    if not words:
        return 0.0
    char_weight = sum(max(2, len(w)) for w in words) / 5.0
    return max(1.0, 0.6 * len(words) + 0.4 * char_weight)


def interpolate_missing_timestamps(
    line_timestamps: Dict[int, Dict],
    lyrics_lines: List[str],
    audio_path: Optional[str] = None,
    audio_duration: Optional[float] = None,
) -> Dict[int, Dict]:
    """
    Estimate timestamps for unanchored interior non-empty lines using word/syllable
    proportional spacing and vocal-band energy onset snapping across long breaks.
    """
    n = len(lyrics_lines)
    vocal_env, hop_s, env_dur = _compute_vocal_envelope(audio_path)
    if audio_duration is None and env_dur is not None:
        audio_duration = env_dur

    non_empty = [i for i in range(n) if words_from_text(lyrics_lines[i])]
    if not non_empty:
        return line_timestamps

    # Process each interior gap between anchored non-empty lines
    anchored = [i for i in non_empty if line_timestamps[i]["start"] is not None]
    for a_pos in range(len(anchored) - 1):
        prev_idx = anchored[a_pos]
        next_idx = anchored[a_pos + 1]
        missing = [k for k in non_empty if prev_idx < k < next_idx and line_timestamps[k]["start"] is None]
        if not missing:
            continue

        span_start = line_timestamps[prev_idx]["end"]
        if span_start is None or span_start < line_timestamps[prev_idx]["start"]:
            span_start = line_timestamps[prev_idx]["start"] + 0.5
        span_end = line_timestamps[next_idx]["start"]

        if span_end <= span_start + 0.08 * len(missing):
            span_start = line_timestamps[prev_idx]["start"] + 0.12
        avail = max(0.08 * len(missing), span_end - span_start)

        weights = [_line_weight(lyrics_lines[k]) for k in missing]
        total_w = sum(weights) or float(len(missing))
        # Natural singing estimate for these missing lines
        est_needed = sum(max(1.2, len(words_from_text(lyrics_lines[k])) * 0.38) for k in missing)

        # If gap is much longer than singing duration (e.g. instrumental drop), snap first
        # unanchored line forward to vocal energy onset or right-align near next anchor
        effective_start = span_start
        if avail > est_needed + 4.0:
            snapped = _snap_to_vocal_onset(span_start + 0.5, span_end - min(est_needed, avail * 0.7), vocal_env, hop_s)
            effective_start = min(snapped, max(span_start, span_end - est_needed))
            avail = max(0.08 * len(missing), span_end - effective_start)

        cur = effective_start
        for k, w in zip(missing, weights):
            dur_k = avail * (w / total_w)
            line_timestamps[k]["start"] = round(cur, 3)
            line_timestamps[k]["end"] = round(cur + max(0.15, dur_k - 0.05), 3)
            cur += dur_k

    # Also handle leading and trailing unanchored non-empty lines smoothly (never gluing them!)
    if anchored:
        first_a = anchored[0]
        leading = [k for k in non_empty if k < first_a and line_timestamps[k]["start"] is None]
        if leading:
            first_start = float(line_timestamps[first_a]["start"])
            est_durs = [max(1.4, len(words_from_text(lyrics_lines[k])) * 0.38) for k in leading]
            total_est = sum(est_durs)
            scale = min(1.0, max(0.15, (first_start - 0.25) / total_est)) if total_est > 0 and first_start > 0.5 else 0.25
            start_cursor = max(0.0, first_start - total_est * scale)
            if vocal_env is not None and start_cursor > 0.5:
                start_cursor = min(
                    _snap_to_vocal_onset(max(0.0, start_cursor - 2.0), first_start - 0.3, vocal_env, hop_s),
                    max(0.0, first_start - 0.25 * len(leading)),
                )
            usable = max(0.08 * len(leading), first_start - start_cursor)
            weights = [_line_weight(lyrics_lines[k]) for k in leading]
            tw = sum(weights) or float(len(leading))
            cur = start_cursor
            for k, w in zip(leading, weights):
                dk = usable * (w / tw)
                line_timestamps[k]["start"] = round(cur, 3)
                line_timestamps[k]["end"] = round(cur + max(0.15, dk - 0.05), 3)
                cur += dk

        last_a = anchored[-1]
        trailing = [k for k in non_empty if k > last_a and line_timestamps[k]["start"] is None]
        if trailing:
            cur = float(line_timestamps[last_a]["end"] or (line_timestamps[last_a]["start"] + 1.5))
            est_durs = [max(1.4, len(words_from_text(lyrics_lines[k])) * 0.38) for k in trailing]
            max_end = (float(audio_duration) - 0.4) if (audio_duration and audio_duration > cur + 1.0) else (cur + sum(est_durs))
            avail_tail = max(0.15 * len(trailing), max_end - cur)
            scale = min(1.0, avail_tail / max(0.1, sum(est_durs)))
            for k, dk in zip(trailing, est_durs):
                step = max(0.15, dk * scale)
                line_timestamps[k]["start"] = round(cur, 3)
                line_timestamps[k]["end"] = round(cur + step - 0.05, 3)
                cur += step

    return line_timestamps


def fill_null_timestamps_with_neighbors(line_timestamps: Dict[int, Dict]) -> Dict[int, Dict]:
    """
    Guarantee every non-empty line has a strictly non-decreasing unique timestamp
    so downstream LRC writing never collapses distinct lyric lines onto one timestamp.
    """
    n = len(line_timestamps)
    non_null = [i for i in range(n) if line_timestamps[i]["start"] is not None]
    if not non_null:
        return line_timestamps

    # Fill any remaining nulls (e.g. blank lines) cleanly without collapsing adjacent lyric lines
    first, last = non_null[0], non_null[-1]
    for i in range(0, first):
        line_timestamps[i]["start"] = max(0.0, round(line_timestamps[first]["start"] - 0.1 * (first - i), 3))
        line_timestamps[i]["end"] = line_timestamps[i]["start"]
    for i in range(last + 1, n):
        line_timestamps[i]["start"] = round(line_timestamps[last]["start"] + 0.1 * (i - last), 3)
        line_timestamps[i]["end"] = line_timestamps[i]["start"]

    for i in range(first, last + 1):
        if line_timestamps[i]["start"] is None:
            prev_s = line_timestamps[i - 1]["start"] if i > 0 and line_timestamps[i - 1]["start"] is not None else 0.0
            line_timestamps[i]["start"] = round(prev_s + 0.05, 3)
            line_timestamps[i]["end"] = line_timestamps[i]["start"]

    # Enforce strict monotonic separation (>= 0.08s) across all lines
    prev_t = -1.0
    for i in range(n):
        s = line_timestamps[i]["start"]
        if s is None:
            continue
        if prev_t >= 0.0 and s < prev_t + 0.08:
            s = round(prev_t + 0.08, 3)
            line_timestamps[i]["start"] = s
            if line_timestamps[i]["end"] is None or line_timestamps[i]["end"] < s:
                line_timestamps[i]["end"] = s
        prev_t = s

    return line_timestamps


def group_lines_by_start_and_emit(
    lines: List[str],
    line_ts: Dict[int, Dict],
    segments_info: Dict[int, List[int]],
    audio_path: Optional[str],
    out_jsonl: Path,
    out_log: Path,
):
    """
    Emit one clean chronological JSONL entry per non-empty lyric line (never smashing
    distinct lines together) plus a CSV alignment diagnostic log.
    """
    out_entries = []
    logs = []
    for idx, raw_line in enumerate(lines):
        clean_text = sanitize_lyric_text(raw_line).strip()
        if not clean_text:
            continue
        start_i = line_ts[idx]["start"]
        if start_i is None:
            continue
        entry = {
            "audio_path": audio_path,
            "line_start_index": idx,
            "line_end_index": idx,
            "start": round(float(start_i), 3),
            "text": clean_text,
            "n_lines": 1,
            "confidence": line_ts[idx].get("confidence", 0.0),
        }
        out_entries.append(entry)
        assigned_segs = sorted(set(segments_info.get(idx, [])))
        logs.append({
            "line_start": idx,
            "line_end": idx,
            "start": entry["start"],
            "n_lines": 1,
            "assigned_segments": ",".join(map(str, assigned_segs)),
            "text_preview": clean_text[:200] + ("..." if len(clean_text) > 200 else ""),
        })

    with out_jsonl.open("w", encoding="utf-8") as jf:
        for e in out_entries:
            jf.write(json.dumps(e, ensure_ascii=False) + "\n")

    with out_log.open("w", encoding="utf-8", newline="") as lf:
        writer = csv.DictWriter(
            lf,
            fieldnames=["line_start", "line_end", "start", "n_lines", "assigned_segments", "text_preview"],
        )
        writer.writeheader()
        for r in logs:
            writer.writerow(r)

    return out_entries, logs


def load_lyrics_lines(path: Path) -> Tuple[List[str], List[int]]:
    """
    Load reference lyric lines, sanitizing Genius homoglyphs and removing section headers
    (`[Chorus]`, `[Verse 1]`) and NetEase metadata credits (`作词 : ...`, `作曲 : ...`).
    """
    raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines: List[str] = []
    for ln in raw:
        cleaned = sanitize_lyric_text(ln).strip()
        if not cleaned:
            continue
        if _SECTION_HEADER_RE.match(cleaned) or _NETEASE_CREDIT_RE.match(cleaned):
            continue
        # Strip stray Genius "You might also like" / "Embed" scraping suffixes
        cleaned = re.sub(r"\d*Embed$", "", cleaned).strip()
        if cleaned.lower() in ("you might also like", "see live", "get tickets as low as"):
            continue
        if cleaned:
            lines.append(cleaned)
    non_empty_idxs = [i for i, ln in enumerate(lines) if len(words_from_text(ln)) >= 1]
    return lines, non_empty_idxs
