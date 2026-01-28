#!/usr/bin/env python3
"""
Train the model from command line
Usage: python train.py --model sequential --epochs 30
"""
import argparse
import sys

from src.trainer import SkinCancerTrainer


def main():
    parser = argparse.ArgumentParser(description="Train Skin Cancer Model")
    parser.add_argument(
        "--model",
        choices=["sequential", "resnet"],
        default="sequential",
        help="Model architecture"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs"
    )

    args = parser.parse_args()

    print(f"Starting training: {args.model} model for {args.epochs} epochs\n")

    trainer = SkinCancerTrainer(model_type=args.model)
    model_path = trainer.train(epochs=args.epochs)

    print(f"\n✅ Training complete!")
    print(f"Best model saved to: {model_path}")
    print(f"\nStart API with: python main.py")


if __name__ == "__main__":
    main()