"""Utility functions"""
import base64
import io
import imghdr
from PIL import Image
from fastapi import HTTPException, UploadFile

from src.config import settings


def validate_image(filename: str) -> bool:
    """Check file extension"""
    return any(filename.lower().endswith(ext) for ext in settings.ALLOWED_EXTENSIONS)


def decode_base64_image(b64_string: str) -> Image.Image:
    """Decode base64 to PIL Image"""
    try:
        if ',' in b64_string:
            b64_string = b64_string.split(',')[1]

        img_bytes = base64.b64decode(b64_string)

        if not imghdr.what(None, img_bytes):
            raise ValueError("Invalid image content")

        return Image.open(io.BytesIO(img_bytes))
    except Exception as e:
        raise HTTPException(400, f"Invalid base64 image: {e}")


async def process_upload_file(file: UploadFile) -> Image.Image:
    """Validate and process uploaded file"""
    if not file.filename:
        raise HTTPException(400, "No file provided")

    if not validate_image(file.filename):
        raise HTTPException(400, f"Invalid file type. Allowed: {settings.ALLOWED_EXTENSIONS}")

    content = await file.read()

    if len(content) > settings.MAX_FILE_SIZE:
        raise HTTPException(413, f"File too large. Max: {settings.MAX_FILE_SIZE / 1024 / 1024:.1f}MB")

    if not imghdr.what(None, content):
        raise HTTPException(400, "Invalid image content")

    try:
        return Image.open(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(400, f"Cannot open image: {e}")