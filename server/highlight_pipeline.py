# highlight_pipeline.py
"""
Highlight pipeline (with optional Cerebras semantic scoring + AI-based context-aware trimming).
- Uses ffmpeg for audio extraction & trimming
- Uses librosa to compute RMS on sliding windows
- Uses faster-whisper (tiny) for chunk-level ASR and to provide per-window transcript segments
- Optionally calls Cerebras LLM endpoint to get a semantic "interestingness" score (0..1)
- Uses Cerebras LLM to refine start/end timestamps for final highlights and optionally produce titles/descriptions.
"""

import os
import glob
import subprocess
import json
import time
import re
from typing import List, Dict, Tuple

import numpy as np
import librosa
from scipy.signal import find_peaks
import requests
from faster_whisper import WhisperModel

# Optionally read env via dotenv if you use a .env file in dev
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

# ----------------------------
# CONFIG (tweakable)
# ----------------------------
CHUNK_LENGTH = 30  # seconds (must match split step)
WINDOW_LEN = 5.0  # seconds: analysis window length
WINDOW_STEP = 2.5  # seconds: slide step
CLIP_DURATION = 30.0  # final highlight length (seconds)
TOP_K = 2  # number of final clips to produce
KEYWORDS = ["wow", "amazing", "goal", "applause", "laugh", "surprise", "win", "won"]

# score weights (semantic is optional)
W_AUDIO = 0.4
W_KEYWORD = 0.25
W_SCENE = 0.15
W_SEMANTIC = (
    0.20  # added weight for Cerebras semantic score (set to 0 if not using Cerebras)
)

# Cerebras integration controls:
USE_CEREBRAS = True  # set False to skip Cerebras calls
# How many top windows per chunk we will send to Cerebras for semantic scoring (keeps calls low)
TOP_SEMANTIC_PER_CHUNK = 3

# Cerebras configuration from env
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
CEREBRAS_API_URL = os.getenv(
    "CEREBRAS_API_URL"
)  # e.g. https://api.cerebras.cloud/v1/generate
# If your Cerebras endpoint requires a different payload/headers adjust `semantic_score_with_cerebras` & `refine_bounds_with_cerebras` below.

# Context window when asking Cerebras to refine bounds (seconds)
AI_CONTEXT_WINDOW = (
    60.0  # how much surrounding transcript (seconds) to provide to LLM for trimming
)

# ----------------------------
# ASR model (faster-whisper)
# ----------------------------
_asr_model = None


def get_asr_model():
    global _asr_model
    if _asr_model is None:
        # pick "tiny" to be fast on CPU; change to "small" if you have GPU / time
        _asr_model = WhisperModel("tiny")
    return _asr_model


# ----------------------------
# FFmpeg helpers
# ----------------------------
def ffmpeg_extract_audio(input_path, output_wav, sr=16000):
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-ar",
        str(sr),
        "-ac",
        "1",
        "-vn",
        output_wav,
    ]
    subprocess.run(cmd, check=True)


def ffmpeg_trim(input_path, start, duration, out_path):
    # Use -ss before -i for fast seeking, but keep -accurate_seek if necessary.
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        str(start),
        "-i",
        input_path,
        "-t",
        str(duration),
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        out_path,
    ]
    subprocess.run(cmd, check=True)


def get_video_duration(path: str) -> float:
    """
    Returns video duration in seconds using ffprobe. Returns 0.0 on failure.
    """
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode().strip()
        return float(out)
    except Exception:
        return 0.0


# ----------------------------
# RMS windows computation
# ----------------------------
def compute_rms_windows(wav_path, window_len=WINDOW_LEN, step=WINDOW_STEP, sr=16000):
    """
    Returns list of tuples (center_time_in_seconds, rms_value)
    """
    y, sr = librosa.load(wav_path, sr=sr, mono=True)
    frame_len = int(window_len * sr)
    hop_len = int(step * sr)
    if len(y) < frame_len:
        pad = frame_len - len(y)
        y = np.pad(y, (0, pad), mode="constant")

    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop_len)[0]
    times = librosa.frames_to_time(
        np.arange(len(rms)), sr=sr, hop_length=hop_len, n_fft=frame_len
    )
    return list(zip(times.tolist(), rms.tolist()))


# ----------------------------
# chunk-level ASR producing segments (start,end,text)
# ----------------------------
def get_asr_segments_for_chunk(chunk_path):
    """
    Uses faster-whisper to get segments with timestamps.
    Returns a list of dicts: [{'start': float, 'end': float, 'text': str}, ...]
    """
    model = get_asr_model()
    try:
        segments, info = model.transcribe(chunk_path)  # segments iterable
        segs = []
        for seg in segments:
            # faster-whisper segments typically have .start, .end, .text attributes
            start = getattr(seg, "start", None)
            end = getattr(seg, "end", None)
            text = getattr(seg, "text", "")
            if start is None:
                # fallback: no timestamps available -> treat as whole-chunk text
                segs = [{"start": 0.0, "end": CHUNK_LENGTH, "text": text}]
                break
            segs.append({"start": float(start), "end": float(end), "text": text})
        return segs
    except Exception as e:
        print("ASR error on chunk:", e)
        return []


# ----------------------------
# Build transcript text overlapping a window
# ----------------------------
def transcript_for_window(asr_segments, window_start, window_end):
    pieces = []
    for s in asr_segments:
        # segment times are relative to chunk start
        # include segment if overlapping window
        if (s["end"] >= window_start) and (s["start"] <= window_end):
            pieces.append(s["text"])
    return " ".join(pieces).strip()


# ----------------------------
# Cerebras semantic scoring helper
# ----------------------------
def semantic_score_with_cerebras(text: str) -> float:
    """
    Send `text` to Cerebras LLM endpoint and parse numeric score between 0..1.
    The function is deliberately permissive about response shape. If Cerebras returns
    a text containing a number in JSON or plain text, we attempt to extract it.
    """
    if not USE_CEREBRAS:
        return 0.0
    if not CEREBRAS_API_KEY or not CEREBRAS_API_URL:
        print("Cerebras API key/url not configured; skipping semantic scoring.")
        return 0.0

    prompt = (
        "Rate the 'interestingness' of the following short transcript window on a scale from 0.0 to 1.0.\n"
        "Return ONLY a JSON object with a single numeric field named `score`.\n\n"
        f"Transcript: '''{text}'''"
    )

    payload = {
        "model": "llama",
        "inputs": prompt,
        "max_tokens": 16,
        "temperature": 0.0,
    }
    headers = {
        "Authorization": f"Bearer {CEREBRAS_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(
            CEREBRAS_API_URL, headers=headers, json=payload, timeout=20
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print("Cerebras request error:", e)
        try:
            # fallback to raw text if json() failed
            data = {"raw": resp.text}  # type: ignore
        except Exception:
            return 0.0

    # Try multiple strategies to extract the model output:
    text_output = None
    if isinstance(data, dict):
        if "output" in data and isinstance(data["output"], str):
            text_output = data["output"]
        elif "generated_text" in data:
            text_output = data["generated_text"]
        elif (
            "choices" in data and isinstance(data["choices"], list) and data["choices"]
        ):
            ch0 = data["choices"][0]
            if isinstance(ch0, dict):
                text_output = ch0.get("text") or ch0.get("message", {}).get("content")
        else:
            # maybe the API returns raw fields
            try:
                text_output = json.dumps(data)
            except Exception:
                text_output = None

    if text_output is None:
        try:
            text_output = resp.text  # type: ignore
        except Exception:
            return 0.0

    # Now try to extract a number from JSON or plain text
    try:
        parsed = json.loads(text_output)
        if isinstance(parsed, dict) and "score" in parsed:
            val = float(parsed["score"])
            return float(max(0.0, min(1.0, val)))
    except Exception:
        pass

    m = re.search(r"([01](?:\.\d+)?|\d?\.\d+)", str(text_output))
    if m:
        try:
            val = float(m.group(1))
            if val > 1.0:
                val = val / 100.0 if val <= 100.0 else 1.0
            return float(max(0.0, min(1.0, val)))
        except Exception:
            return 0.0

    return 0.0


# ----------------------------
# Cerebras refinement helper: produce refined start/end & optional title
# ----------------------------
def refine_bounds_with_cerebras(
    center_time: float,
    segments_global: List[Dict],
    video_duration: float,
    max_clip_duration: float,
    context_start: float,
    context_end: float,
) -> Tuple[float, float, str]:
    """
    Ask Cerebras to suggest refined start/end (absolute seconds relative to full video)
    that capture the full context (e.g., whole joke/story/reaction) and an optional short title.

    segments_global: list of {'start', 'end', 'text'} with global timestamps (seconds)
    center_time: float (seconds)
    video_duration: float
    max_clip_duration: the desired max duration for a highlight (we'll respect but allow model to shorten)
    context_start/context_end: the bounds (seconds) within which the model should choose start/end.
    Returns: (start, end, title)
    """
    if not USE_CEREBRAS or not CEREBRAS_API_KEY or not CEREBRAS_API_URL:
        # fallback: simple centered clip
        start = max(0.0, center_time - (max_clip_duration / 2.0))
        end = min(
            video_duration or (start + max_clip_duration), start + max_clip_duration
        )
        return float(start), float(end), ""

    # Build a compact transcript representation limited to the provided context.
    lines = []
    # Only include segments overlapping context window
    for s in segments_global:
        if s["end"] >= context_start and s["start"] <= context_end:
            # clip text length to avoid huge payloads
            txt = s.get("text", "").replace("\n", " ").strip()
            if len(txt) > 400:
                txt = txt[:400] + "..."
            lines.append(f"[{s['start']:.2f}-{s['end']:.2f}] {txt}")

    transcript_blob = "\n".join(lines)
    # Build prompt: instruct precise JSON output
    prompt = (
        "You are given a short transcript fragment of a video with timestamps in seconds. "
        "There is an 'interesting moment' approximately at {:.2f}s. Choose refined START and END "
        "timestamps (seconds, absolute relative to the full video) that capture the complete context "
        "(for example a full joke, short story, or reaction). The interval MUST be inside the CONTEXT "
        "window provided below and no longer than {:.1f} seconds. If needed, choose a shorter interval "
        "that still captures the full event.\n\n"
        "Return ONLY a JSON object with keys: start (number), end (number), title (short string <= 10 words).\n\n"
        "CONTEXT_WINDOW_START: {:.2f}\n"
        "CONTEXT_WINDOW_END: {:.2f}\n\n"
        "TRANSCRIPT_LINES:\n{}\n\n"
        'Remember: output ONLY valid JSON (e.g. {{"start":12.3,"end":38.7,"title":"crowd cheers"}}).'
    ).format(
        center_time, max_clip_duration, context_start, context_end, transcript_blob
    )

    payload = {
        "model": "llama",
        "inputs": prompt,
        "max_tokens": 120,
        "temperature": 0.0,
    }
    headers = {
        "Authorization": f"Bearer {CEREBRAS_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(
            CEREBRAS_API_URL, headers=headers, json=payload, timeout=30
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print("Cerebras refine request error:", e)
        try:
            data = {"raw": resp.text}  # type: ignore
        except Exception:
            data = {}

    # Extract text output
    text_output = None
    if isinstance(data, dict):
        if "output" in data and isinstance(data["output"], str):
            text_output = data["output"]
        elif "generated_text" in data:
            text_output = data["generated_text"]
        elif (
            "choices" in data and isinstance(data["choices"], list) and data["choices"]
        ):
            ch0 = data["choices"][0]
            if isinstance(ch0, dict):
                text_output = ch0.get("text") or ch0.get("message", {}).get("content")
        else:
            try:
                text_output = json.dumps(data)
            except Exception:
                text_output = None
    if text_output is None:
        try:
            text_output = resp.text  # type: ignore
        except Exception:
            text_output = ""

    # Attempt parsing: try JSON first
    start = None
    end = None
    title = ""
    try:
        parsed = json.loads(text_output)
        if isinstance(parsed, dict):
            start = float(
                parsed.get(
                    "start", parsed.get("from", parsed.get("begin", None) or 0.0)
                )
            )
            end = float(
                parsed.get("end", parsed.get("to", None) or (start + max_clip_duration))
            )
            title = str(parsed.get("title", "") or parsed.get("label", "")).strip()
    except Exception:
        # fallback: regex find two numbers (start end)
        m = re.findall(r"([0-9]+(?:\.[0-9]+)?)", text_output)
        if len(m) >= 2:
            try:
                start = float(m[0])
                end = float(m[1])
            except Exception:
                start = None
                end = None

        # try to extract a short quoted title
        m2 = re.search(r'"title"\s*:\s*"([^"]{1,80})"', text_output)
        if m2:
            title = m2.group(1)

    # Validate and clamp
    if start is None or end is None or start >= end:
        # fallback to center-based clip
        start = max(0.0, center_time - (max_clip_duration / 2.0))
        end = min(
            video_duration or (start + max_clip_duration), start + max_clip_duration
        )
        title = title or ""
    else:
        # clamp inside context
        start = max(context_start, start)
        end = min(context_end, end)
        # enforce max_clip_duration
        if (end - start) > max_clip_duration:
            # center around center_time but respect extracted start/end direction
            mid = (start + end) / 2.0
            start = max(context_start, mid - (max_clip_duration / 2.0))
            end = min(context_end, start + max_clip_duration)
        # global clamps to video duration
        if video_duration and end > video_duration:
            end = video_duration
            if start > end:
                start = max(0.0, end - max_clip_duration)

    # final sanitization
    start = float(max(0.0, start))
    end = float(max(start + 0.1, end))  # ensure positive length
    if title and len(title) > 80:
        title = title[:80]

    return start, end, title


# ----------------------------
# Process chunks -> compute window-level scores (global timestamps)
# ----------------------------
def process_chunks_and_score(input_full_video_path, split_dir):
    """
    For each chunk file in split_dir:
      - extract audio and compute RMS windows
      - run chunk-level ASR (faster-whisper) to get segment timestamps and chunk transcript
      - compute per-window features and optionally perform a limited number of Cerebras semantic calls
    Returns tuple: (windows_list, asr_index)
      - windows_list: list of window dicts
      - asr_index: list of per-chunk dicts {'chunk_idx','chunk_start_global','segments'}
    """
    windows = []
    asr_index = (
        []
    )  # keep chunk-level ASR segments with global offsets for later refinement

    chunk_paths = sorted(glob.glob(os.path.join(split_dir, "chunk_*.mp4")))
    for idx, chunk_path in enumerate(chunk_paths):
        chunk_start_global = idx * CHUNK_LENGTH
        print(f"[pipeline] chunk {idx+1}/{len(chunk_paths)} -> {chunk_path}")

        # 1) extract audio for RMS
        wav_path = f"{chunk_path}.wav"
        try:
            ffmpeg_extract_audio(chunk_path, wav_path, sr=16000)
        except Exception as e:
            print("ffmpeg audio extract failed for", chunk_path, e)
            continue

        # 2) RMS windows
        rms_windows = compute_rms_windows(
            wav_path, window_len=WINDOW_LEN, step=WINDOW_STEP, sr=16000
        )

        # 3) ASR segments (with timestamps) for the chunk
        asr_segments = get_asr_segments_for_chunk(
            chunk_path
        )  # segments relative to chunk start

        # Save into asr_index with global timestamps
        global_segments = []
        for s in asr_segments:
            gs = {
                "start": float(chunk_start_global + s["start"]),
                "end": float(chunk_start_global + s["end"]),
                "text": s.get("text", ""),
            }
            global_segments.append(gs)
        asr_index.append(
            {
                "chunk_idx": idx,
                "chunk_start_global": float(chunk_start_global),
                "segments": global_segments,
            }
        )

        # 4) chunk-level keyword score (cheap)
        chunk_text = " ".join([s["text"] for s in asr_segments]).lower()
        kw_hits = sum(1 for kw in KEYWORDS if kw in chunk_text)
        kw_score = kw_hits / max(1, len(KEYWORDS))

        # 5) populate windows (semantic left to compute)
        for w_center, rms in rms_windows:
            global_center = chunk_start_global + w_center
            w_start = max(0.0, w_center - (WINDOW_LEN / 2.0))
            w_end = w_start + WINDOW_LEN
            # capture transcript text overlapping this window (relative to chunk start)
            window_transcript = transcript_for_window(asr_segments, w_start, w_end)
            windows.append(
                {
                    "chunk_idx": idx,
                    "global_center": float(global_center),
                    "window_start_in_chunk": float(w_start),
                    "window_end_in_chunk": float(w_end),
                    "rms": float(rms),
                    "kw_score": float(kw_score),
                    "scene_flag": 0.0,
                    "window_transcript": window_transcript,
                    "semantic": 0.0,  # placeholder
                }
            )

        # cleanup wav
        try:
            os.remove(wav_path)
        except Exception:
            pass

        # 6) limited Cerebras scoring per chunk: pick top-N windows by raw RMS
        if USE_CEREBRAS and CEREBRAS_API_KEY and CEREBRAS_API_URL:
            # find windows that belong to this chunk
            chunk_windows = [w for w in windows if w["chunk_idx"] == idx]
            if chunk_windows:
                top_windows = sorted(
                    chunk_windows, key=lambda x: x["rms"], reverse=True
                )[:TOP_SEMANTIC_PER_CHUNK]
                for tw in top_windows:
                    text_for_score = tw["window_transcript"] or ("")
                    if not text_for_score.strip():
                        continue
                    try:
                        sem = semantic_score_with_cerebras(text_for_score)
                        tw["semantic"] = float(sem)
                        print(
                            f"[cerebras] chunk {idx} window {tw['global_center']:.1f}s sem={sem:.3f}"
                        )
                    except Exception as e:
                        print("Cerebras scoring failed:", e)

    # If no windows, return empty
    if not windows:
        return [], asr_index

    # 7) normalize RMS across all windows and compute final score
    rms_vals = np.array([w["rms"] for w in windows], dtype=float)
    min_r, max_r = float(rms_vals.min()), float(rms_vals.max())
    if max_r - min_r < 1e-9:
        norm_rms = np.zeros_like(rms_vals)
    else:
        norm_rms = (rms_vals - min_r) / (max_r - min_r)

    for i, w in enumerate(windows):
        w["norm_rms"] = float(norm_rms[i])
        score = (
            W_AUDIO * w["norm_rms"]
            + W_KEYWORD * w["kw_score"]
            + W_SCENE * w["scene_flag"]
            + W_SEMANTIC * float(w.get("semantic", 0.0))
        )
        w["score"] = float(score)

    return windows, asr_index


# ----------------------------
# Select peaks and trim final clips (with AI-based refinement)
# ----------------------------
def select_peaks_and_trim(
    input_full_video_path,
    windows,
    asr_index,
    top_k=TOP_K,
    clip_duration=CLIP_DURATION,
    out_dir="highlights",
):
    os.makedirs(out_dir, exist_ok=True)
    if not windows:
        return []

    scores = np.array([w["score"] for w in windows])
    times = np.array([w["global_center"] for w in windows])

    thr = np.percentile(scores, 50)  # percentile threshold; tune as needed
    distance_windows = max(1, int((clip_duration / WINDOW_STEP)))
    peaks_idx, _ = find_peaks(scores, height=thr, distance=distance_windows)

    candidates = [
        {"time": float(times[i]), "score": float(scores[i])} for i in peaks_idx
    ]
    selected = sorted(candidates, key=lambda x: x["score"], reverse=True)[:top_k]

    # Build a flattened list of all global segments for easy access
    all_global_segments = []
    for chunk in asr_index:
        for seg in chunk.get("segments", []):
            all_global_segments.append(seg)

    video_duration = get_video_duration(input_full_video_path) or 0.0

    final_clips = []
    for j, sel in enumerate(selected):
        center = sel["time"]

        # Define context window for refinement (clamped to video duration)
        ctx_half = AI_CONTEXT_WINDOW / 2.0
        context_start = max(0.0, center - ctx_half)
        context_end = context_start + AI_CONTEXT_WINDOW
        if video_duration:
            context_end = min(context_end, video_duration)
            context_start = max(0.0, context_end - AI_CONTEXT_WINDOW)

        # Gather segments overlapping context (already global timestamps)
        context_segments = [
            s
            for s in all_global_segments
            if (s["end"] >= context_start and s["start"] <= context_end)
        ]

        # Ask Cerebras for refined start/end/title (only for top candidates)
        try:
            refined_start, refined_end, title = refine_bounds_with_cerebras(
                center_time=center,
                segments_global=context_segments,
                video_duration=video_duration,
                max_clip_duration=clip_duration,
                context_start=context_start,
                context_end=context_end,
            )
        except Exception as e:
            print("Refinement failed, falling back to centered clip:", e)
            refined_start = max(0.0, center - (clip_duration / 2.0))
            refined_end = min(
                video_duration or (refined_start + clip_duration),
                refined_start + clip_duration,
            )
            title = ""

        # compute duration and ensure within reasonable bounds
        duration = float(refined_end - refined_start)
        if duration <= 0.5:
            # fallback to centered clip
            refined_start = max(0.0, center - (clip_duration / 2.0))
            duration = float(
                min(
                    clip_duration,
                    (
                        (video_duration - refined_start)
                        if video_duration
                        else clip_duration
                    ),
                )
            )

        # trim
        out_path = os.path.join(out_dir, f"highlight_{j+1:02d}.mp4")
        try:
            ffmpeg_trim(input_full_video_path, refined_start, duration, out_path)
            final_clips.append(
                {
                    "file": out_path,
                    "start": float(refined_start),
                    "duration": float(duration),
                    "score": float(sel["score"]),
                    "title": str(title) if title else "",
                }
            )
        except Exception as e:
            print("ffmpeg trim failed:", e)

    return final_clips


# ----------------------------
# top-level convenience
# ----------------------------
def make_highlights_for_uploaded_video(
    input_full_video_path,
    split_dir,
    top_k=TOP_K,
    clip_duration=CLIP_DURATION,
    out_dir="highlights",
):
    """
    Back-compat wrapper: returns same structure as before, but with optional 'title' per clip.
    """
    windows, asr_index = process_chunks_and_score(input_full_video_path, split_dir)
    clips = select_peaks_and_trim(
        input_full_video_path,
        windows,
        asr_index,
        top_k=top_k,
        clip_duration=clip_duration,
        out_dir=out_dir,
    )
    # Keep backward-compatible keys (previously had file,start,duration,score)
    # Now we may include 'title' key additionally.
    return clips
