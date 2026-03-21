"""
python detr_resnet50.py --image image.jpg --model detr_resnet50.art --classes coco.txt --threshold 0.6 --output result.jpg
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from AllayRT import AllayRT
import argparse
import os

MODEL_W = 640
MODEL_H = 640


def preprocess(image):
    image = image.resize((MODEL_W, MODEL_H))
    image = np.array(image).astype(np.float32)
    image = image.transpose(2, 0, 1)
    image = image / 255.0
    image = np.expand_dims(image, axis=0)
    return image


def load_classes(path):
    with open(path, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    return classes


def main(args):
    # Load image
    image = Image.open(args.image).convert("RGB")
    inpt = preprocess(image)

    # Load model
    art = AllayRT()
    model = art.read_model(model=args.model)
    compiled_model = art.compile_model(model=model, device=args.device)

    outputs = compiled_model.run(inpt)

    boxes = outputs["boxes"]
    scores = outputs["logits"]
    classes = outputs["classes"]

    # Filter
    keep = scores > args.threshold
    boxes = boxes[keep]
    scores = scores[keep]
    classes = classes[keep]

    # Scale boxes
    width, height = image.size
    scale_x = width / MODEL_W
    scale_y = height / MODEL_H

    scaled_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)
        scaled_boxes.append([x1, y1, x2, y2])

    # Load class names
    class_names = None
    if args.classes and os.path.exists(args.classes):
        class_names = load_classes(args.classes)

    # Draw
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for box, score, cls in zip(scaled_boxes, scores, classes):
        x1, y1, x2, y2 = box

        cls_id = int(cls) - 1

        if class_names and cls_id < len(class_names):
            cls_name = class_names[cls_id]
        else:
            cls_name = str(cls_id)

        label = f"{cls_name}: {float(score):.3f}"

        draw.rectangle([x1, y1, x2, y2], outline="white", width=2)

        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]

        text_x = x1
        text_y = max(0, y1 - text_h - 4)

        draw.rectangle(
            [text_x, text_y, text_x + text_w + 4, text_y + text_h + 4], fill="white"
        )

        draw.text((text_x + 2, text_y + 2), label, fill="black", font=font)

    if args.output:
        image.save(args.output)
        print(f"Saved to {args.output}")
    else:
        image.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DETR Inference with AllayRT")

    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--model", type=str, required=True, help="Path to .art model")

    parser.add_argument(
        "--classes",
        type=str,
        required=False,
        default=None,
        help="Path to class names txt file (COCO)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Confidence threshold"
    )
    parser.add_argument("--device", type=str, default="CPU", help="Device (CPU/GPU)")
    parser.add_argument(
        "--output", type=str, default=None, help="Optional output image path"
    )

    args = parser.parse_args()
    main(args)
