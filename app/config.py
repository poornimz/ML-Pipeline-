import os
from pathlib import Path

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")