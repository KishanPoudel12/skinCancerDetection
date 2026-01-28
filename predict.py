#!/usr/bin/env python3
"""
Single image prediction from command line
Usage: python predict.py --image path/to/image.jpg
"""
import argparse
from pathlib import Path
from PIL import Image

from src.predictor import SkinCancerPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to image")
    parser.add_argument("--model", default=None, help="Optional model path")
    parser.add_argument("--top-k", type=int, default=1, help="Show top K predictions")

    args = parser.parse_args()

    if not Path(args.image).exists():
        print(f"Error: Image not found: {args.image}")
        return

    print("Loading model...")
    predictor = SkinCancerPredictor(model_path=args.model)
    predictor.load()

    print(f"Processing {args.image}...")
    image = Image.open(args.image)

    if args.top_k == 1:
        result = predictor.predict(image)
        print(f"\nPrediction: {result['class_name']} ({result['class_code']})")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Risk: {'MALIGNANT - Consult doctor!' if result['is_malignant'] else 'Benign'}")
    else:
        predictions = predictor.predict_top_k(image, k=args.top_k)
        print(f"\nTop {args.top_k} Predictions:")
        for p in predictions:
            print(f"  {p['rank']}. {p['class_name']}: {p['confidence']:.2%}")


if __name__ == "__main__":
    main()