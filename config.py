import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEX_DIR = os.path.join(BASE_DIR, "index")

INDEX_FILE = os.path.join(INDEX_DIR, "sarees.faiss")
META_FILE = os.path.join(INDEX_DIR, "metadata.json")
COLOR_FILE = os.path.join(INDEX_DIR, "color_hists.npy")

# model settings
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

# weights
FULL_IMAGE_WEIGHT = 0.5
BORDER_WEIGHT = 0.25
PALLU_WEIGHT = 0.25
CLIP_WEIGHT = 0.7
COLOR_WEIGHT = 0.3

# search limits
CANDIDATE_POOL_SIZE = 50
DEFAULT_TOP_K = 5
MAX_TOP_K = 12