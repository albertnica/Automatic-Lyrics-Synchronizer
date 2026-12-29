"""
modules/decision_logic.py
Alignment-aware scoring and multi-model selection engine.

Why:
Scores each evaluated ASR model not only on bag-of-words overlap, but on true
sequential word-order DP alignment and anchored lyric-line coverage, while
penalizing Whisper hallucination/repetition loops.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from config import TRANSCRIBE_MODELS
from modules import lyrics_checker

RE_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+", flags=re.UNICODE)
_RE_NORM_SCORE = re.compile(r"^Normalized score:\s*([-+]?\d+(?:\.\d+)?)%", re.MULTILINE)
_RE_FINAL_SCORE = re.compile(r"^Final score:\s*([-+]?\d+(?:\.\d+)?)", re.MULTILINE)
_RE_DP_MATCHES = re.compile(r"^Ordered DP Matches:\s*(\d+)\s*/\s*(\d+)", re.MULTILINE)
_RE_ANCHORED_LINES = re.compile(r"^Anchored Lines:\s*(\d+)\s*/\s*(\d+)", re.MULTILINE)
_RE_JSONL_EXCESS = re.compile(r"^JSONL unmatched \(excess\):\s*(\d+)", re.MULTILINE)
_RE_REP_MULT = re.compile(r"^Repetition multiplier:\s*(\d+)", re.MULTILINE)


def compute_normalized_confidence(
    ordered_matches: int,
    total_txt_words: int,
    total_asr_words: int,
    anchored_lines: int,
    total_lines: int,
    mult: int = 1,
) -> Dict[str, float]:
    """
    Compute a length-invariant 0.0-100.0% synchronization confidence score.

    Why:
    Raw word-count scores scale with song length (a 60-word track maxes out near 120 while
    a 400-word track can score 500 even at mediocre alignment). Combining sequential word F1
    (65% weight) with anchored lyric-line coverage (35% weight) and dividing by the
    repetition-loop multiplier puts every song on an intuitive 0-100% scale.
    """
    recall = (ordered_matches / float(total_txt_words)) if total_txt_words > 0 else 0.0
    precision = (ordered_matches / float(total_asr_words)) if total_asr_words > 0 else 0.0
    denom = total_txt_words + total_asr_words
    f1 = (2.0 * ordered_matches / float(denom)) if denom > 0 else 0.0
    line_cov = (anchored_lines / float(total_lines)) if total_lines > 0 else recall

    penalty_div = float(max(1, mult))
    norm_score = 100.0 * ((0.65 * f1) + (0.35 * line_cov)) / penalty_div
    norm_score = round(max(0.0, min(100.0, norm_score)), 1)
    return {
        "score": norm_score,
        "f1": round(f1 * 100.0, 1),
        "recall": round(recall * 100.0, 1),
        "precision": round(precision * 100.0, 1),
        "line_coverage": round(line_cov * 100.0, 1),
    }


def parse_normalized_score_from_debug_log(content: str) -> Optional[float]:
    """
    Extract (or retroactively normalize) a 0-100% score from a `*_debug.log` file.
    """
    if not content:
        return None
    m_norm = _RE_NORM_SCORE.search(content)
    if m_norm:
        try:
            return round(max(0.0, min(100.0, float(m_norm.group(1)))), 1)
        except ValueError:
            pass

    m_dp = _RE_DP_MATCHES.search(content)
    m_anc = _RE_ANCHORED_LINES.search(content)
    m_exc = _RE_JSONL_EXCESS.search(content)
    if m_dp and m_anc and m_exc:
        try:
            ordered_matches = int(m_dp.group(1))
            total_txt_words = int(m_dp.group(2))
            anchored_lines = int(m_anc.group(1))
            total_lines = int(m_anc.group(2))
            jsonl_excess = int(m_exc.group(1))
            m_mult = _RE_REP_MULT.search(content)
            mult = int(m_mult.group(1)) if m_mult else 1
            total_asr_words = ordered_matches + jsonl_excess
            return compute_normalized_confidence(
                ordered_matches,
                total_txt_words,
                total_asr_words,
                anchored_lines,
                total_lines,
                mult=mult,
            )["score"]
        except ValueError:
            pass

    m_final = _RE_FINAL_SCORE.search(content)
    if m_final:
        try:
            return float(m_final.group(1))
        except ValueError:
            return None
    return None


def extract_words(text: str) -> List[str]:
    """Extract normalized lowercase word tokens from text."""
    return [m.group(0).lower() for m in RE_WORD.finditer(lyrics_checker.sanitize_lyric_text(text or ""))]


def read_txt_words(txt_path: Optional[str]) -> tuple:
    """Read reference TXT lyrics (homoglyph-sanitized, headers stripped) and return (words, lines)."""
    if not txt_path or not os.path.isfile(txt_path):
        return [], []
    try:
        lines, _ = lyrics_checker.load_lyrics_lines(Path(txt_path))
        words: List[str] = []
        for ln in lines:
            words.extend(extract_words(ln))
        return words, [ln + "\n" for ln in lines]
    except Exception:
        return [], []


def read_jsonl_words(jsonl_path: str) -> tuple:
    """Read a raw ASR JSONL file and return (words, objects)."""
    words: List[str] = []
    objects: List[dict] = []
    try:
        with open(jsonl_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    objects.append(obj)
                    text = obj.get("text", "") or obj.get("words", "") or ""
                    words.extend(extract_words(text))
                except Exception:
                    continue
    except Exception:
        pass
    return words, objects


def count_lines_with_many_repetitions(jsonl_objects: List[dict]) -> tuple:
    """Detect degenerate Whisper repetition loops and return (multiplier, details)."""
    try:
        mult = 1
        lines_with_reps: Dict[str, int] = {}

        for obj in jsonl_objects:
            text = (obj.get("text") or "").strip()
            if not text:
                continue
            words = extract_words(text)
            if not words:
                continue

            word_count: Dict[str, int] = {}
            for w in words:
                word_count[w] = word_count.get(w, 0) + 1

            max_reps = max(word_count.values()) if word_count else 0
            # Flag extreme single-segment looping
            if max_reps > 30 or (len(words) >= 12 and len(word_count) <= 2):
                mult += 1
                preview = text[:100] + "..." if len(text) > 100 else text
                lines_with_reps[preview] = max_reps

        return mult, lines_with_reps
    except Exception:
        return 1, {}


def compute_repeat_occurrences(jsonl_words: List[str]) -> int:
    """Count total extra repeat occurrences across JSONL words."""
    cnt: Dict[str, int] = {}
    for w in jsonl_words:
        cnt[w] = cnt.get(w, 0) + 1
    return sum((c - 1) for c in cnt.values() if c > 1)


def write_debug_log(
    log_path: str,
    txt_lines: List[str],
    jsonl_objects: List[dict],
    txt_words: List[str],
    jsonl_words: List[str],
    ordered_matches: int,
    txt_only: int,
    jsonl_only: int,
    anchored_lines: int,
    total_lines: int,
    mult: int,
    rep_details: dict,
    score: float,
    repeat_occurrences: int,
    norm_metrics: Optional[Dict[str, float]] = None,
) -> None:
    """Write a detailed debug log summarizing sequential alignment and normalized 0-100% scoring."""
    try:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("DEBUG LOG - DECISION LOGIC (NORMALIZED 0-100%)\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"REFERENCE TXT ({len(txt_lines)} lines):\n")
            f.write("-" * 80 + "\n")
            for i, line in enumerate(txt_lines, 1):
                f.write(f"{i:3d}: {line}")
            f.write("\n")

            f.write(f"JSONL FROM TRANSCRIBER ({len(jsonl_objects)} objects):\n")
            f.write("-" * 80 + "\n")
            for i, obj in enumerate(jsonl_objects, 1):
                timestamp = obj.get("timestamp", obj.get("start", "?"))
                text = obj.get("text", "")
                n_tok = len(obj.get("tokens") or [])
                tok_suffix = f" ({n_tok}w)" if n_tok else ""
                preview = text[:200] + "..." if len(text) > 200 else text
                f.write(f"{i:3d}: [{timestamp}]{tok_suffix} {preview}\n")
            f.write("\n")

            num_rep = len(rep_details)
            f.write(f"DEGENERATE REPETITION SEGMENTS ({num_rep}):\n")
            f.write("-" * 80 + "\n")
            if rep_details:
                for txt, max_count in sorted(rep_details.items(), key=lambda x: x[1], reverse=True):
                    f.write(f"  [max_word={max_count}x] {txt}\n")
            else:
                f.write("  None\n")
            f.write("\n")

            anchor_pct = (100.0 * anchored_lines / total_lines) if total_lines else 0.0
            nm = norm_metrics or {}
            f.write("=" * 80 + "\n")
            f.write("FINAL RESULTS:\n")
            f.write("=" * 80 + "\n")
            f.write(f"Ordered DP Matches: {ordered_matches} / {len(txt_words)}\n")
            f.write(f"Anchored Lines: {anchored_lines} / {total_lines} ({anchor_pct:.1f}%)\n")
            f.write(f"TXT unmatched: {txt_only}\n")
            f.write(f"JSONL unmatched (excess): {jsonl_only}\n")
            f.write(f"Repetition multiplier: {mult}\n")
            f.write(
                f"Word F1: {nm.get('f1', 0.0):.1f}% "
                f"(Recall={nm.get('recall', 0.0):.1f}%, Precision={nm.get('precision', 0.0):.1f}%)\n"
            )
            f.write(
                f"Formula: 100 * (0.65 * F1 + 0.35 * LineCoverage) / {max(1, mult)}\n"
            )
            f.write(f"Normalized score: {score:.1f}%\n")
            f.write(f"Final score: {score:.1f}\n")
            f.write(f"Repeat occurrences (total extra repeats in JSONL): {repeat_occurrences}\n")
    except Exception:
        pass


def compute_model_score(
    txt_words: List[str],
    jsonl_words: List[str],
    txt_lines: List[str],
    jsonl_objects: List[dict],
    log_path: str,
    anchored_lines: Optional[int] = None,
) -> Dict:
    """
    Compute alignment-aware normalized 0-100% scoring metrics comparing reference TXT to ASR JSONL.
    """
    total_lines = len([ln for ln in txt_lines if extract_words(ln)])

    if txt_words and jsonl_words:
        mapping = lyrics_checker.align_words(txt_words, jsonl_words)
        ordered_matches = sum(1 for m in mapping if m is not None)
    else:
        mapping = []
        ordered_matches = 0

    txt_only = max(0, len(txt_words) - ordered_matches)
    jsonl_only = max(0, len(jsonl_words) - ordered_matches)

    if anchored_lines is None:
        anchored_lines = 0
        if mapping:
            cursor = 0
            for ln in txt_lines:
                w_ln = extract_words(ln)
                if not w_ln:
                    continue
                if any(mapping[k] is not None for k in range(cursor, min(len(mapping), cursor + len(w_ln)))):
                    anchored_lines += 1
                cursor += len(w_ln)

    mult, rep_details = count_lines_with_many_repetitions(jsonl_objects)
    norm_metrics = compute_normalized_confidence(
        ordered_matches=ordered_matches,
        total_txt_words=len(txt_words),
        total_asr_words=len(jsonl_words),
        anchored_lines=anchored_lines,
        total_lines=total_lines,
        mult=mult,
    )
    score = norm_metrics["score"]
    repeat_occurrences = compute_repeat_occurrences(jsonl_words)

    try:
        write_debug_log(
            log_path,
            txt_lines,
            jsonl_objects,
            txt_words,
            jsonl_words,
            ordered_matches,
            txt_only,
            jsonl_only,
            anchored_lines,
            total_lines,
            mult,
            rep_details,
            score,
            repeat_occurrences,
            norm_metrics=norm_metrics,
        )
    except Exception:
        pass

    return {
        "coincidentes": ordered_matches,
        "anchored_lines": anchored_lines,
        "total_lines": total_lines,
        "txt_only": txt_only,
        "jsonl_only": jsonl_only,
        "lineas_repetidas_mas_threshold": len(rep_details),
        "mult": mult,
        "score": score,
        "f1": norm_metrics["f1"],
        "line_coverage": norm_metrics["line_coverage"],
        "repeat_occurrences": repeat_occurrences,
    }


def compute_scores(model_evals: List[Dict], lyrics_txt_path: Optional[str]) -> List[Dict]:
    """Compute metrics for multiple model evaluations given an optional TXT reference."""
    txt_words, txt_lines = read_txt_words(lyrics_txt_path)

    enriched = []
    for ev in model_evals:
        model_name = ev.get("model")
        raw_jsonl_path = ev.get("raw_jsonl")
        aligned_jsonl_path = ev.get("aligned_jsonl")

        result = {
            "model": model_name,
            "raw_jsonl": raw_jsonl_path,
            "aligned_jsonl": aligned_jsonl_path,
            "entries_count": ev.get("entries_count", 0),
            "coincidentes": 0,
            "anchored_lines": ev.get("anchored_lines", 0),
            "total_lines": 0,
            "txt_only": 0,
            "jsonl_only": 0,
            "lineas_repetidas_mas_threshold": 0,
            "mult": 1,
            "score": 0.0,
            "repeat_occurrences": 0,
        }

        if raw_jsonl_path and os.path.exists(raw_jsonl_path):
            jsonl_words, jsonl_objects = read_jsonl_words(raw_jsonl_path)
            jsonl_dir = os.path.dirname(raw_jsonl_path)
            jsonl_base = os.path.basename(raw_jsonl_path)
            log_path = os.path.join(jsonl_dir, jsonl_base.replace(".jsonl", "_debug.log"))

            metrics = compute_model_score(
                txt_words,
                jsonl_words,
                txt_lines,
                jsonl_objects,
                log_path,
                anchored_lines=ev.get("anchored_lines"),
            )
            result.update(metrics)

        enriched.append(result)

    return enriched


def choose_best_model(enriched: List[Dict], fallback_to_transcription: bool = False) -> Optional[Dict]:
    """Select the best model from enriched metrics; tie-break by configured priority."""
    if not enriched:
        return None

    if fallback_to_transcription:
        min_rep = min((e.get("repeat_occurrences", 0) for e in enriched))
        candidates = [e for e in enriched if e.get("repeat_occurrences", 0) == min_rep]
        if len(candidates) > 1:
            order_map = {m: i for i, m in enumerate(TRANSCRIBE_MODELS)}
            candidates.sort(key=lambda x: order_map.get(x.get("model"), 9999))
        best = candidates[0]
        best["_decision_score"] = float(-best.get("repeat_occurrences", 0))
        return best

    max_score = max((e.get("score", float("-inf")) for e in enriched))
    candidates = [e for e in enriched if e.get("score", float("-inf")) == max_score]
    if not candidates:
        return None
    if len(candidates) > 1:
        order_map = {m: i for i, m in enumerate(TRANSCRIBE_MODELS)}
        candidates.sort(key=lambda x: order_map.get(x.get("model"), 9999))
    best = candidates[0]
    best["_decision_score"] = float(best.get("score", 0.0))
    return best
