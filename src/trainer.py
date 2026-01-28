"""Training engine"""
import tensorflow as tf
from pathlib import Path
import time
from src.config import settings
from src.data_loader import SkinCancerDataLoader
from src.models import build_sequential_model, build_resnet_model


class SkinCancerTrainer:
    def __init__(self, model_type: str = "sequential"):
        self.model_type = model_type
        self.save_dir = Path("models/checkpoints")
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def get_model(self):
        """Build model architecture"""
        if self.model_type == "sequential":
            return build_sequential_model()
        elif self.model_type == "resnet":
            return build_resnet_model()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(self, epochs: int = None):
        """Execute training"""
        epochs = epochs or settings.EPOCHS

        # Load data
        print("Loading dataset...")
        loader = SkinCancerDataLoader()
        train_ds, val_ds, test_ds = loader.get_splits()

        # Build model
        print(f"\nBuilding {self.model_type} model...")
        model = self.get_model()
        model.summary()

        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True, monitor='val_accuracy'
            ),
            tf.keras.callbacks.ModelCheckpoint(
                str(self.save_dir / f"{self.model_type}_best.h5"),
                save_best_only=True, monitor='val_accuracy', mode='max'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                factor=0.5, patience=3, min_lr=1e-7
            )
        ]

        # Train
        print(f"\nTraining for {epochs} epochs...")
        start = time.time()

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )

        duration = time.time() - start
        print(f"\nTraining completed in {duration / 60:.1f} minutes")

        # Final evaluation
        print("\nEvaluating on test set...")
        results = model.evaluate(test_ds, verbose=0)
        print(f"Test Loss: {results[0]:.4f}, Test Accuracy: {results[1]:.2%}")

        # Save final model
        final_path = self.save_dir / f"{self.model_type}_final.h5"
        model.save(final_path)
        print(f"\nModel saved to: {final_path}")

        return str(self.save_dir / f"{self.model_type}_best.h5")