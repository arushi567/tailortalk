import numpy as np
import torch
import open_clip
from PIL import Image
import cv2

from config import CLIP_MODEL_NAME, CLIP_PRETRAINED, FULL_IMAGE_WEIGHT, BORDER_WEIGHT, PALLU_WEIGHT

_device = "cuda" if torch.cuda.is_available() else "cpu"
_model = None
_preprocess = None


def _load_model():
    global _model, _preprocess
    if _model is None:
        _model, _, _preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
        )
        _model.to(_device)
        _model.eval()
    return _model, _preprocess


def _clip_embed(img: Image.Image) -> np.ndarray:
    model, preprocess = _load_model()
    tensor = preprocess(img).unsqueeze(0).to(_device)
    with torch.no_grad():
        feat = model.encode_image(tensor)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()[0]


def _crop_border(img: Image.Image) -> Image.Image:
    # border usually runs along the bottom edge of a laid-out saree photo
    w, h = img.size
    return img.crop((0, int(h * 0.8), w, h))


def _crop_pallu(img: Image.Image) -> Image.Image:
    # pallu is the decorated end piece, typically shot at one side
    w, h = img.size
    return img.crop((int(w * 0.75), 0, w, h))


def get_combined_embedding(img: Image.Image) -> np.ndarray:
    """Full-image + border + pallu CLIP embeddings, weighted and re-normalized."""
    img = img.convert("RGB")

    full_vec = _clip_embed(img)
    border_vec = _clip_embed(_crop_border(img))
    pallu_vec = _clip_embed(_crop_pallu(img))

    combined = (
        FULL_IMAGE_WEIGHT * full_vec
        + BORDER_WEIGHT * border_vec
        + PALLU_WEIGHT * pallu_vec
    )
    combined = combined / np.linalg.norm(combined)
    return combined.astype("float32")


def get_color_histogram(img: Image.Image) -> np.ndarray:
    """3D HSV histogram, flattened and normalized - used for re-ranking."""
    img = img.convert("RGB")
    arr = np.array(img)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist.astype("float32")


def color_similarity(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    # correlation is bounded [-1, 1], easy to blend with cosine sim
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
