#!/usr/bin/env python3
"""
Video cigarette detection: extracts frames from videos, runs same Qwen detection as ciggerate.py,
outputs JSON with start/end timestamps for each segment where cigarette is detected.
"""

import argparse
import json
import tempfile
from pathlib import Path

import cv2

# Reuse detection logic from ciggerate
from ciggerate import (
    CIGARETTE_PROMPT,
    PROJECT_BASE,
    detect_cigarette,
    load_model_and_processor,
    parse_cigarette_response,
)

from PIL import Image

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}


def get_video_paths(input_path: str) -> list[Path]:
    """Return list of video paths. If input_path is a file, return [path]. If dir, return all videos in it."""
    path = Path(input_path).resolve()
    if path.is_file():
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return [path]
        raise ValueError(f"Not a supported video file: {path} (use {VIDEO_EXTENSIONS})")
    if not path.is_dir():
        raise NotADirectoryError(f"Input path is not a directory or file: {input_path}")
    paths = [
        p
        for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return sorted(paths)


def get_video_info(video_path: Path) -> tuple[float, float, int]:
    """Return (duration_sec, fps, total_frames)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = frame_count / fps if frame_count else 0.0
        return duration_sec, fps, frame_count
    finally:
        cap.release()


def iter_frames_at_interval(
    video_path: Path,
    interval_seconds: float = 1.0,
):
    """
    Stream frames at interval_seconds. Yields (timestamp_sec, temp_image_path).
    Caller must delete the temp file after processing each frame (for long videos, avoids filling disk).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    frame_interval = max(1, int(round(interval_seconds * fps)))
    temp_dir = Path(tempfile.mkdtemp(prefix="video_cig_"))
    frame_idx = 0
    saved_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t_sec = frame_idx / fps
            if frame_idx % frame_interval == 0:
                out_path = temp_dir / f"frame_{saved_count:06d}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved_count += 1
                yield t_sec, out_path, temp_dir
            frame_idx += 1
    finally:
        cap.release()


def merge_detections_to_segments(
    frame_results: list[tuple[float, bool]],
    frame_interval_sec: float,
) -> list[dict]:
    """
    Merge consecutive frames with cigarette_detected=True into segments.
    Each segment: { "start_seconds": float, "end_seconds": float }.
    end_seconds = last detected frame timestamp + frame_interval (covers full segment).
    """
    segments = []
    in_segment = False
    start_sec = 0.0
    last_detected_sec = 0.0

    for t_sec, detected in frame_results:
        if detected:
            if not in_segment:
                in_segment = True
                start_sec = t_sec
            last_detected_sec = t_sec
        else:
            if in_segment:
                end_sec = last_detected_sec + frame_interval_sec
                segments.append({"start_seconds": round(start_sec, 2), "end_seconds": round(end_sec, 2)})
                in_segment = False

    if in_segment and frame_results:
        end_sec = last_detected_sec + frame_interval_sec
        segments.append({"start_seconds": round(start_sec, 2), "end_seconds": round(end_sec, 2)})

    return segments


def process_video(
    video_path: Path,
    model,
    processor,
    interval_seconds: float = 1.0,
    max_new_tokens: int = 256,
) -> dict:
    """Run cigarette detection on video; return result dict with segments and frame_results.
    Streams one frame at a time (extract -> process -> delete) so long videos (e.g. 2 hr) don't fill disk.
    """
    import shutil

    duration_sec, fps, total_frames = get_video_info(video_path)
    # Estimate frames to analyze for user
    num_frames_estimate = max(1, int(duration_sec / interval_seconds))
    duration_min = duration_sec / 60
    print(f"    Video: {duration_min:.1f} min, ~{num_frames_estimate} frames at {interval_seconds}s interval")

    frame_results = []
    frame_details = []
    temp_dir = None

    try:
        gen = iter_frames_at_interval(video_path, interval_seconds)
        for i, (t_sec, frame_path, td) in enumerate(gen):
            if temp_dir is None:
                temp_dir = td
            print(f"    Frame {i + 1} @ {t_sec:.1f}s")
            try:
                raw = detect_cigarette(
                    frame_path,
                    model,
                    processor,
                    prompt=CIGARETTE_PROMPT,
                    max_new_tokens=max_new_tokens,
                )
                with Image.open(frame_path) as img:
                    image_size = img.size
                parsed = parse_cigarette_response(raw, image_size=image_size)
                detected = parsed["cigarette_detected"]
                frame_results.append((t_sec, detected))
                frame_details.append({
                    "timestamp_seconds": round(t_sec, 2),
                    "cigarette_detected": detected,
                    "count": parsed["count"],
                    "description": parsed["description"],
                })
            except Exception as e:
                print(f"      Error: {e}")
                frame_results.append((t_sec, False))
                frame_details.append({
                    "timestamp_seconds": round(t_sec, 2),
                    "cigarette_detected": False,
                    "count": 0,
                    "description": "",
                    "error": str(e),
                })
            finally:
                if frame_path.exists():
                    frame_path.unlink(missing_ok=True)
    finally:
        if temp_dir and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    segments = merge_detections_to_segments(frame_results, interval_seconds)

    return {
        "video_id": video_path.name,
        "duration_seconds": round(duration_sec, 2),
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "frames_analyzed": len(frame_results),
        "frame_interval_seconds": interval_seconds,
        "segments": segments,
        "frame_results": frame_details,
    }


def run_pipeline(
    input_dir: str,
    output_path: str,
    model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    interval_seconds: float = 1.0,
    max_new_tokens: int = 256,
) -> None:
    """Process video(s): input_dir can be a single video file or a folder. Writes JSON with start/end timestamps."""
    video_paths = get_video_paths(input_dir)
    if not video_paths:
        print(f"No videos found in {input_dir}")
        return

    print(f"Loading model {model_name}...")
    model, processor = load_model_and_processor(model_name)

    results = []
    for v_idx, path in enumerate(video_paths):
        print(f"[{v_idx + 1}/{len(video_paths)}] {path.name}")
        try:
            out = process_video(
                path,
                model,
                processor,
                interval_seconds=interval_seconds,
                max_new_tokens=max_new_tokens,
            )
            results.append(out)
        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                "video_id": path.name,
                "duration_seconds": None,
                "segments": [],
                "frame_results": [],
                "error": str(e),
            })

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved results for {len(results)} video(s) to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Video cigarette detection: input folder (video) -> JSON with start/end timestamps."
    )
    parser.add_argument(
        "--input_dir",
        "-i",
        default="video/ponies_smoking.mp4",
        help="Input video file or folder (default: video/ponies_smoking.mp4)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="output/video_cigarette_detection.json",
        help="Output JSON file path (default: output/video_cigarette_detection.json in current folder)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="Hugging Face model name",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Sample one frame every N seconds (default: 1.0)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Max new tokens per frame (default: 256)",
    )
    args = parser.parse_args()

    run_pipeline(
        input_dir=args.input_dir,
        output_path=args.output,
        model_name=args.model,
        interval_seconds=args.interval,
        max_new_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
