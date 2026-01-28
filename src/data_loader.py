"""Dataset loading and preprocessing"""
import pandas as pd
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split
from typing import Tuple

from src.config import settings


class SkinCancerDataLoader:
    def __init__(self, data_dir: str = None):
        self.data_dir = Path(data_dir or settings.DATA_DIR)
        self.img_size = settings.IMG_SIZE
        self.batch_size = settings.BATCH_SIZE

    def load_metadata(self) -> pd.DataFrame:
        """Load and validate metadata CSV"""
        csv_path = self.data_dir / "HAM10000_metadata.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {csv_path}\n"
                "Download from: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000"
            )

        df = pd.read_csv(csv_path)

        # Build image paths
        image_dir = self.data_dir / "images"
        df['image_path'] = df['image_id'].apply(lambda x: str(image_dir / f"{x}.jpg"))

        # Verify images exist
        df['exists'] = df['image_path'].apply(lambda x: Path(x).exists())
        df = df[df['exists']].drop('exists', axis=1)

        return df

    def preprocess(self, filepath, label):
        """Load and preprocess image"""
        img = tf.io.read_file(filepath)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, self.img_size)
        img = img / 255.0
        return img, label

    def augment(self, image, label):
        """Data augmentation"""
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_rotation(image, 0.1)
        image = tf.image.random_zoom(image, (0.9, 1.1))
        return image, label

    def create_dataset(self, df: pd.DataFrame, augment: bool = False) -> tf.data.Dataset:
        """Create TF dataset from dataframe"""
        paths = df['image_path'].values
        labels = pd.get_dummies(df['dx']).values.astype('float32')

        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
        dataset = dataset.map(self.preprocess, num_parallel_calls=tf.data.AUTOTUNE)

        if augment:
            dataset = dataset.map(self.augment, num_parallel_calls=tf.data.AUTOTUNE)

        dataset = dataset.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        return dataset

    def get_splits(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """Train/Val/Test split"""
        df = self.load_metadata()

        # Stratified split
        train_df, temp_df = train_test_split(
            df, test_size=0.3, stratify=df['dx'], random_state=42
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.5, stratify=temp_df['dx'], random_state=42
        )

        print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

        return (
            self.create_dataset(train_df, augment=True),
            self.create_dataset(val_df, augment=False),
            self.create_dataset(test_df, augment=False)
        )