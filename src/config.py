"""Configuration settings"""
from pydantic_settings import BaseSettings
from typing import List, Tuple, Set, Dict


class Settings(BaseSettings):
    # API
    APP_NAME: str = "Skin Cancer Detection API"
    APP_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Model
    MODEL_PATH: str = "models/checkpoints/sequential_best.h5"
    IMG_SIZE: Tuple[int, int] = (224, 224)
    CLASS_NAMES: List[str] = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

    CLASS_DESCRIPTIONS: Dict[str, str] = {
        'akiec': 'Actinic keratoses and intraepithelial carcinoma',
        'bcc': 'Basal cell carcinoma',
        'bkl': 'Benign keratosis-like lesions',
        'df': 'Dermatofibroma',
        'mel': 'Melanoma',
        'nv': 'Melanocytic nevi',
        'vasc': 'Vascular lesions'
    }

    MALIGNANT_CLASSES: Set[str] = {'mel', 'bcc', 'akiec'}

    # Training
    DATA_DIR: str = "data"
    BATCH_SIZE: int = 64
    EPOCHS: int = 30
    LEARNING_RATE: float = 0.001

    # API Upload
    MAX_FILE_SIZE: int = 10 * 1024 * 1024
    ALLOWED_EXTENSIONS: Set[str] = {'.jpg', '.jpeg', '.png', '.bmp'}


settings = Settings()