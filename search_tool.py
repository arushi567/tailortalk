import io
import json
import os

import faiss
import numpy as np
import requests
from PIL import Image

from config import (
    INDEX_FILE, META_FILE, COLOR_FILE,
    CANDIDATE_POOL_SIZE, CLIP_WEIGHT, COLOR_WEIGHT,
    DEFAULT_TOP_K, MAX_TOP_K,
)
from embeddings import get_combined_embedding, get_color_histogram, color_similarity

_index = None
_metadata = None
_color_hists = None

def _load_index():
    global _index, _metadata, _color_hists
    if _index is None:
        if not os.path.exists(INDEX_FILE):
            raise FileNotFoundError("no index found. run build_index.py first.")
        _index = faiss.read_index(INDEX_FILE)
        with open(META_FILE) as f:
            _metadata = json.load(f)
        _color_hists = np.load(COLOR_FILE)
    return _index, _metadata, _color_hists

def _load_image(image_path_or_url: str) -> Image.Image:
    if image_path_or_url.startswith("http://") or image_path_or_url.startswith("https://"):
        resp = requests.get(image_path_or_url, timeout=15)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content))
    return Image.open(image_path_or_url)

def search_similar_sarees(image_path_or_url: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    top_k = max(1, min(top_k, MAX_TOP_K))
    index, metadata, color_hists = _load_index()

    query_img = _load_image(image_path_or_url)
    query_vec = get_combined_embedding(query_img).reshape(1, -1)
    query_hist = get_color_histogram(query_img)

    pool_size = min(CANDIDATE_POOL_SIZE, index.ntotal)
    clip_scores, indices = index.search(query_vec, pool_size)
    clip_scores, indices = clip_scores[0], indices[0]

    reranked = []
    for clip_score, idx in zip(clip_scores, indices):
        if idx == -1:
            continue
        c_sim = color_similarity(query_hist, color_hists[idx])
        final_score = CLIP_WEIGHT * float(clip_score) + COLOR_WEIGHT * c_sim
        reranked.append((final_score, idx))

    reranked.sort(key=lambda x: x[0], reverse=True)
    top = reranked[:top_k]

    results = []
    for score, idx in top:
        item = metadata[idx]
        results.append({
            "filename": item["filename"],
            "path": item["path"],
            "score": round(score, 4),
        })
    return results