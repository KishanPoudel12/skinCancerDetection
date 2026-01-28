#!/usr/bin/env python3
"""
Download HAM10000 dataset using Kaggle API
Requires: pip install kaggle, and ~/.kaggle/kaggle.json configured
"""
import subprocess
import sys
from pathlib import Path


def download():
    """Download dataset from Kaggle"""
    print("Downloading HAM10000 dataset from Kaggle...")

    try:
        # Download
        subprocess.run([
            "kaggle", "datasets", "download",
            "-d", "kmader/skin-cancer-mnist-ham10000",
            "-p", "data", "--unzip"
        ], check=True)

        print("✓ Download complete!")
        print("Place HAM10000_metadata.csv in data/ and images in data/images/")

    except subprocess.CalledProcessError:
        print("✗ Download failed. Please:")
        print("  1. Install kaggle: pip install kaggle")
        print("  2. Get API key from kaggle.com/account")
        print("  3. Place kaggle.json in ~/.kaggle/")
        sys.exit(1)


if __name__ == "__main__":
    download()