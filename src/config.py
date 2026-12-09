"""Central settings for Hidden Twin."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

PLACES_CSV = DATA_DIR / "places.csv"
CROWD_CSV = DATA_DIR / "crowd_history.csv"
MODEL_PATH = ARTIFACT_DIR / "crowd_model.joblib"
EMB_PATH = ARTIFACT_DIR / "embeddings.npy"
EMB_IDS_PATH = ARTIFACT_DIR / "embedding_ids.json"

# Synthetic history range
HISTORY_START = "2021-01-01"
HISTORY_END = "2026-09-30"
TEST_START = "2025-10-01"          # last 12 months held out for evaluation

# Embedding fusion: e = alpha * image + (1 - alpha) * text
ALPHA = 0.6
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"

# Re-ranking weights: score = ws*sim + wr*relief - wd*distance
W_SIM, W_RELIEF, W_DIST = 0.6, 0.3, 0.1
MAX_DIST_KM = 600
CANDIDATES = 20

# Crowd index (0-100) -> capacity label
LABELS = [(35, "low"), (60, "moderate"), (80, "high"), (101, "overloaded")]


def crowd_label(value: float) -> str:
    for upper, name in LABELS:
        if value < upper:
            return name
    return "overloaded"
