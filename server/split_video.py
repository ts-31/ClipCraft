import os
import subprocess


def split_video_into_chunks(input_path, output_dir, chunk_length=30):
    """
    Splits an MP4 video into fixed-length chunks.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_pattern = os.path.join(output_dir, "chunk_%03d.mp4")

    command = [
        "ffmpeg",
        "-i",
        input_path,
        "-c",
        "copy",
        "-map",
        "0",
        "-segment_time",
        str(chunk_length),
        "-f",
        "segment",
        "-reset_timestamps",
        "1",
        output_pattern,
    ]

    subprocess.run(command, check=True)
