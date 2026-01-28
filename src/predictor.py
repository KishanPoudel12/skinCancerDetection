"""Inference engine"""
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, List
from src.config import settings


class SkinCancerPredictor:
    def __init__(self, model_path: str = None):
        self.model_path = model_path or settings.MODEL_PATH
        self.model = None
        self.loaded = False

    def load(self):
        """Load model from disk"""
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}. Run training first.")

        self.model = tf.keras.models.load_model(self.model_path)
        self.loaded = True
        return self

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Prepare image for model"""
        if image.mode != 'RGB':
            image = image.convert('RGB')

        image = image.resize(settings.IMG_SIZE)
        arr = np.array(image).astype('float32') / 255.0
        return np.expand_dims(arr, axis=0)

    def predict(self, image: Image.Image) -> Dict:
        """Single image prediction"""
        if not self.loaded:
            self.load()

        processed = self.preprocess(image)
        preds = self.model.predict(processed, verbose=0)[0]

        top_idx = int(np.argmax(preds))
        top_class = settings.CLASS_NAMES[top_idx]

        all_probs = {
            settings.CLASS_DESCRIPTIONS[cls]: float(preds[i])
            for i, cls in enumerate(settings.CLASS_NAMES)
        }

        return {
            'class_code': top_class,
            'class_name': settings.CLASS_DESCRIPTIONS[top_class],
            'class_index': top_idx,
            'confidence': float(preds[top_idx]),
            'all_probabilities': dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True)),
            'is_malignant': top_class in settings.MALIGNANT_CLASSES
        }

    def predict_top_k(self, image: Image.Image, k: int = 3) -> List[Dict]:
        """Top K predictions"""
        if not self.loaded:
            self.load()

        processed = self.preprocess(image)
        preds = self.model.predict(processed, verbose=0)[0]

        top_indices = np.argsort(preds)[-k:][::-1]

        return [
            {
                'rank': i + 1,
                'class_code': settings.CLASS_NAMES[idx],
                'class_name': settings.CLASS_DESCRIPTIONS[settings.CLASS_NAMES[idx]],
                'confidence': float(preds[idx])
            }
            for i, idx in enumerate(top_indices)
        ]