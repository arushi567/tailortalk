"""
Run this once, offline, after you've downloaded the saree dataset
into the data/ folder.

    python build_index.py --data-dir data --out-dir index

It walks every image in data-dir, computes the combined CLIP
embedding and a color histogram for each, and writes:
  - index/sarees.faiss     (FAISS index of combined embeddings)
  - index/metadata.json    (filenames, in the same order as the index)
  - index/color_hists.npy  (color histograms, same order)

Re-run it whenever the dataset changes.
"""

import argparse
import json
import os

import faiss
import numpy as np
from PIL import Image
from tqdm import tqdm

from embeddings import get_combined_embedding, get_color_histogram

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def find_images(folder):
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXTS:
                paths.append(os.path.join(root, f))
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="index")
    args = parser.parse_args()

    image_paths = find_images(args.data_dir)
    if not image_paths:
        raise SystemExit(f"No images found in {args.data_dir}. Did you download the dataset?")

    print(f"Found {len(image_paths)} images. Embedding...")

    embeddings = []
    color_hists = []
    metadata = []

    for path in tqdm(image_paths):
        try:
            img = Image.open(path)
        except Exception as e:
            print(f"Skipping {path}: {e}")
            continue

        embeddings.append(get_combined_embedding(img))
        color_hists.append(get_color_histogram(img))
        metadata.append({"filename": os.path.basename(path), "path": path})

    embeddings = np.stack(embeddings).astype("float32")
    color_hists = np.stack(color_hists).astype("float32")

    # inner product on L2-normalized vectors == cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    os.makedirs(args.out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(args.out_dir, "sarees.faiss"))
    np.save(os.path.join(args.out_dir, "color_hists.npy"), color_hists)
    with open(os.path.join(args.out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done. Indexed {len(metadata)} sarees into {args.out_dir}/")


if __name__ == "__main__":
    main()
