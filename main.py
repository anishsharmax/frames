#!/usr/bin/env python3
"""
Image description pipeline: reads images from a folder and writes a JSON file
with image_id and detailed text_desc (what is present, actions, what is happening).
"""

import argparse
import json
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
except ImportError:
    raise ImportError(
        "Qwen2.5-VL requires transformers with Qwen2.5-VL support. Install with: "
        "pip install git+https://github.com/huggingface/transformers accelerate"
    )


# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Prompt for detailed image description (used when not doing shot/angle analysis)
DESCRIPTION_PROMPT = (
    "Describe this image in detail. Include: what objects and people are present, "
    "what actions are being performed, what is happening in the scene, the setting, "
    "colors, composition, and any other relevant information."
)

CONTEXT_INSTRUCTIONS = """Analyze the image based on these definitions:
SHOT TYPES:
- Wide Angle Shot: Full body, surroundings visible.
- Mid Angle Shot: Waist/knees to head.
- Close Shot: Face/Shoulders focused.
- Extreme Close Shot: Single feature (eye, object detail).
- Master Shot: Entire scene, establishing shot.
- Extreme Wide Shot: Subject is small, vast surroundings.
- Over The Shoulder Shot: Behind a character looking at another.
ANGLE TYPES:
- Top Angle Shot: Camera looks down (Bird's eye).
- Low Angle Shot: Camera looks up.
- Profile Shot: Side view of face.
- Back Shot: Behind subject.
- Eye Level: Standard angle (Output null).
"""

TASK_PROMPT = """Identify the Shot Type and Angle Type. Provide a detailed visual description.
Response format must be valid JSON:
{
  "shot_type": "Selected Shot Type",
  "angle_type": "Selected Angle Type or null",
  "description": "Detailed visual description."
}"""

# Full prompt for shot/angle + description task
SHOT_ANGLE_PROMPT = CONTEXT_INSTRUCTIONS + "\n\n" + TASK_PROMPT


def parse_shot_angle_response(raw: str) -> dict:
    """Parse model response into shot_type, angle_type, description. Handles markdown code blocks."""
    text = raw.strip()
    # Strip markdown code block if present
    if "```" in text:
        start = text.find("```") + 3
        if text[start : start + 4].lower() == "json":
            start += 4
        # Skip newline after ``` or ```json
        while start < len(text) and text[start] in "\n\r":
            start += 1
        end = text.find("```", start)
        if end == -1:
            end = len(text)
        text = text[start:end].strip()
    try:
        data = json.loads(text)
        return {
            "shot_type": data.get("shot_type"),
            "angle_type": data.get("angle_type"),
            "description": data.get("description", raw),
        }
    except json.JSONDecodeError:
        return {
            "shot_type": None,
            "angle_type": None,
            "description": raw,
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


def describe_image(
    image_path: Path,
    model,
    processor,
    prompt: str = SHOT_ANGLE_PROMPT,
    max_new_tokens: int = 512,
) -> str:
    """Generate a detailed text description for one image using Qwen2.5-VL."""
    # Use file:// URL for local image (per Qwen2.5-VL docs)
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
    max_new_tokens: int = 512,
) -> None:
    """Process all images in input_dir and write output JSON."""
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
            raw = describe_image(path, model, processor, max_new_tokens=max_new_tokens)
            parsed = parse_shot_angle_response(raw)
            results.append({
                "image_id": image_id,
                "shot_type": parsed["shot_type"],
                "angle_type": parsed["angle_type"],
                "description": parsed["description"],
                "text_desc": raw,
            })
        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                "image_id": image_id,
                "shot_type": None,
                "angle_type": None,
                "description": "",
                "text_desc": "",
                "error": str(e),
            })

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(results)} descriptions to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Image description pipeline: input folder -> JSON with image_id and text_desc."
    )
    parser.add_argument(
        "--input_dir",
        "-i",
        default="images",
        help="Folder containing input images (default: images)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="output/description.json",
        help="Output JSON file path (default: output/description.json)",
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
        default=512,
        help="Max new tokens per description (default: 512)",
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
