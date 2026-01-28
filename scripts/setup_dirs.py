#!/usr/bin/env python3
"""Create necessary directories"""
from pathlib import Path

def setup():
    dirs = ["data/images", "models/checkpoints", "logs"]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"✓ {d}")
    print("\nSetup complete! Add your dataset to data/")

if __name__ == "__main__":
    setup()