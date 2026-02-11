#!/usr/bin/env python3
"""
Cigarette detection pipeline: reads images from ciggerate_images folder,
uses Qwen2.5-VL to detect cigarettes, and writes results to JSON.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except ImportError:
    raise ImportError(
        "Qwen2.5-VL requires transformers with Qwen2.5-VL support. Install with: "
        "pip install git+https://github.com/huggingface/transformers accelerate"
    )


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Project base path on drive (all paths under anish-sharma)
PROJECT_BASE = Path("/mnt/data1/anish-sharma")

CIGARETTE_PROMPT = """Analyze this image carefully and detect ANY cigarette-related content. Pay special attention to:
- Very small, minute, or tiny cigarettes (e.g. in background, on table, in hand, in ashtray).
- Partially visible cigarettes, cigarette butts, or cigarette packs.
- Cigarette smoke or someone holding/smoking a cigarette even if the cigarette is barely visible.

For each cigarette or cigarette-related item found, provide its bounding box (ROI) as normalized coordinates relative to image size: [x_min, y_min, x_max, y_max] where each value is between 0 and 1 (0=left/top, 1=right/bottom). Estimate the tightest rectangle that contains the cigarette.

Respond with valid JSON only:
{
  "cigarette_detected": true or false,
  "count": number of cigarettes or cigarette-related items visible (0 if none),
  "description": "Brief description of where and how cigarette appears, or 'No cigarette detected'.",
  "roi_description": "Description of region(s) where cigarette appears (e.g. 'top-left near hand', 'center of image'). Empty string if none.",
  "bboxes": [[x_min, y_min, x_max, y_max], ...] for each detection. Use one box per cigarette. Empty list if none. Values must be 0-1.
}"""


def _normalize_bbox(
    b: list,
    image_size: tuple[int, int] | None = None,
) -> list[float] | None:
    """Validate bbox and return [x_min, y_min, x_max, y_max] in 0-1 range.
    If any value > 1 and image_size (width, height) is given, treat as pixel coords and normalize.
    """
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return None
    try:
        x_min, y_min, x_max, y_max = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        # Model often returns pixel coords; normalize using image size if available
        if image_size and (x_max > 1 or y_max > 1 or x_min > 1 or y_min > 1):
            w, h = image_size
            if w > 0 and h > 0:
                x_min, x_max = x_min / w, x_max / w
                y_min, y_max = y_min / h, y_max / h
        x_min = max(0.0, min(1.0, x_min))
        y_min = max(0.0, min(1.0, y_min))
        x_max = max(0.0, min(1.0, x_max))
        y_max = max(0.0, min(1.0, y_max))
        if x_max <= x_min or y_max <= y_min:
            return None
        return [round(x_min, 4), round(y_min, 4), round(x_max, 4), round(y_max, 4)]
    except (TypeError, ValueError):
        return None


def parse_cigarette_response(
    raw: str,
    image_size: tuple[int, int] | None = None,
) -> dict:
    """Parse model response into cigarette_detected, count, description, roi_description, bboxes.
    image_size: (width, height) used to normalize pixel bbox coords from the model.
    """
    text = raw.strip()
    if "```" in text:
        start = text.find("```") + 3
        if text[start : start + 4].lower() == "json":
            start += 4
        while start < len(text) and text[start] in "\n\r":
            start += 1
        end = text.find("```", start)
        if end == -1:
            end = len(text)
        text = text[start:end].strip()
    try:
        data = json.loads(text)
        detected = data.get("cigarette_detected")
        if isinstance(detected, bool):
            pass
        elif isinstance(detected, str):
            detected = detected.strip().lower() in ("true", "yes", "1")
        else:
            detected = bool(detected)
        count = data.get("count")
        if count is None or not isinstance(count, (int, float)):
            count = 1 if detected else 0
        else:
            count = max(0, int(count))

        # Bounding boxes: support "bboxes" (list of lists) or single "bbox" (one list).
        # Model may return pixel coords; image_size (w, h) is used to normalize to 0-1.
        bboxes_raw = data.get("bboxes") or data.get("bbox")
        bboxes = []
        if isinstance(bboxes_raw, list):
            if bboxes_raw and isinstance(bboxes_raw[0], (list, tuple)):
                for b in bboxes_raw:
                    nb = _normalize_bbox(b, image_size)
                    if nb:
                        bboxes.append(nb)
            else:
                nb = _normalize_bbox(bboxes_raw, image_size)
                if nb:
                    bboxes.append(nb)
        roi_desc = data.get("roi_description", "")
        if not isinstance(roi_desc, str):
            roi_desc = str(roi_desc) if roi_desc else ""

        return {
            "cigarette_detected": detected,
            "count": count,
            "description": data.get("description", raw),
            "roi_description": roi_desc.strip(),
            "bboxes": bboxes,
        }
    except json.JSONDecodeError:
        return {
            "cigarette_detected": False,
            "count": 0,
            "description": raw,
            "roi_description": "",
            "bboxes": [],
        }


def get_image_paths(input_dir: str) -> list[Path]:
    """Return sorted list of image paths in input_dir."""
    input_path = Path(input_dir)
    if not input_path.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")
    paths = [
        p
        for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(paths)


def load_model_and_processor(model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
    """Load vision-language model and processor."""
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def detect_cigarette(
    image_path: Path,
    model,
    processor,
    prompt: str = CIGARETTE_PROMPT,
    max_new_tokens: int = 256,
) -> str:
    """Run cigarette detection on one image using Qwen2.5-VL."""
    file_url = "file://" + str(image_path.resolve())
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": file_url},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0].strip() if output_text else ""


def run_pipeline(
    input_dir: str,
    output_path: str,
    model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    max_new_tokens: int = 256,
) -> None:
    """Process all images in input_dir and write cigarette detection JSON."""
    image_paths = get_image_paths(input_dir)
    if not image_paths:
        print(f"No images found in {input_dir}")
        return

    print(f"Loading model {model_name}...")
    model, processor = load_model_and_processor(model_name)

    results = []
    for i, path in enumerate(image_paths):
        image_id = path.name
        print(f"[{i + 1}/{len(image_paths)}] {image_id}")
        try:
            raw = detect_cigarette(path, model, processor, max_new_tokens=max_new_tokens)
            with Image.open(path) as img:
                image_size = img.size  # (width, height)
            parsed = parse_cigarette_response(raw, image_size=image_size)
            results.append({
                "image_id": image_id,
                "cigarette_detected": parsed["cigarette_detected"],
                "count": parsed["count"],
                "description": parsed["description"],
                "roi_description": parsed["roi_description"],
                "bboxes": parsed["bboxes"],
                "text_desc": raw,
            })
        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                "image_id": image_id,
                "cigarette_detected": False,
                "count": 0,
                "description": "",
                "roi_description": "",
                "bboxes": [],
                "text_desc": "",
                "error": str(e),
            })

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(results)} detection results to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Cigarette detection: input folder (ciggerate_images) -> JSON with detection results."
    )
    parser.add_argument(
        "--input_dir",
        "-i",
        default=str(PROJECT_BASE / "ciggerate_images"),
        help="Folder containing input images (default: /mnt/data1/anish-sharma/ciggerate_images)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=str(PROJECT_BASE / "output" / "cigarette_detection.json"),
        help="Output JSON file path (default: /mnt/data1/anish-sharma/output/cigarette_detection.json)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="Hugging Face model name (default: Qwen/Qwen2.5-VL-7B-Instruct)",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Max new tokens per response (default: 256)",
    )
    args = parser.parse_args()

    run_pipeline(
        input_dir=args.input_dir,
        output_path=args.output,
        model_name=args.model,
        max_new_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
