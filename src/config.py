from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "data" / "train"
QUERY_DIR = ROOT / "data" / "query"
GALLERY_DIR = ROOT / "data" / "gallery"

CHECKPOINT_DIR = ROOT / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "clothnet_best.pt"
INDEX_PATH = CHECKPOINT_DIR / "index.pt"

IMG_SIZE = 224
EMB_DIM = 128
WIDTH = 48

EPOCHS = 100
P_ITEMS = 16
K_IMAGES = 4
LR = 1e-3
WEIGHT_DECAY = 5e-4
MARGIN = 0.3
NUM_WORKERS = 4
EVAL_EVERY = 2
USE_AMP = True

USE_ARCFACE = True
ARC_S = 30.0
ARC_M = 0.4
ARC_WARMUP = 8
ARC_WEIGHT = 1.0
TRIPLET_WEIGHT = 1.0

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
