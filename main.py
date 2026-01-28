#!/usr/bin/env python3
"""
Start FastAPI server
Usage: python main.py [--reload]
"""
import argparse
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.api.routes import router

# Create app
app = FastAPI(
    title=settings.APP_NAME,
    description="Skin cancer detection API with FastAPI",
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router, prefix="/api/v1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes")
    parser.add_argument("--host", default=settings.HOST)
    parser.add_argument("--port", type=int, default=settings.PORT)

    args = parser.parse_args()

    print(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    print(f"API docs available at: http://{args.host}:{args.port}/docs")
    print(f"Press CTRL+C to stop\n")

    uvicorn.run(
        "main:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == "__main__":
    main()