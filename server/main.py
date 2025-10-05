# main.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import os
import uuid
from pathlib import Path

from split_video import split_video_into_chunks
from highlight_pipeline import make_highlights_for_uploaded_video

# --- Directories ---
BASE_DIR = Path(__file__).parent.resolve()
VIDEO_DIR = BASE_DIR / "video"
SPLIT_DIR = VIDEO_DIR / "split"
HIGHLIGHT_DIR = BASE_DIR / "highlights"

# Ensure directories exist
for p in (VIDEO_DIR, SPLIT_DIR, HIGHLIGHT_DIR):
    p.mkdir(parents=True, exist_ok=True)

# --- FastAPI app ---
app = FastAPI(title="TailorTube - Highlights API (hackathon MVP)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://clipcraft-1.onrender.com/"],  # your frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Mount highlights folder as static files ---
app.mount("/highlights", StaticFiles(directory=HIGHLIGHT_DIR), name="highlights")

# --- Upload endpoint ---
@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    # Validate file type
    if not file.filename.lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".avi")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload an MP4/MOV/MKV/etc."
        )

    # Unique filename to avoid collisions
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    file_path = VIDEO_DIR / unique_name

    # Save uploaded file
    with open(file_path, "wb") as f:
        f.write(await file.read())

    # Create per-upload split dir
    upload_split_dir = SPLIT_DIR / unique_name
    upload_split_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Split video into chunks (~30s)
        split_video_into_chunks(str(file_path), str(upload_split_dir), chunk_length=30)

        # Generate highlights
        clips = make_highlights_for_uploaded_video(
            input_full_video_path=str(file_path),
            split_dir=str(upload_split_dir),
            top_k=2,
            clip_duration=30.0,
            out_dir=str(HIGHLIGHT_DIR / unique_name)
        )

        # Format response: paths compatible with browser/static files
        response_clips = []
        for c in clips:
            # Relative path from BASE_DIR, convert backslashes to forward slashes
            rel_path = os.path.relpath(c["file"], start=str(BASE_DIR)).replace("\\", "/")

            # Ensure it starts with 'highlights/' so mounted route works
            if not rel_path.startswith("highlights/"):
                rel_path = f"highlights/{rel_path.split('highlights')[-1].lstrip('/\\')}"

            response_clips.append({
                "file": rel_path,
                "start": c["start"],
                "duration": c["duration"],
                "score": c["score"],
            })

        return JSONResponse({"message": "Video processed", "highlights": response_clips})

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
