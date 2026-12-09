"""Module 2: multimodal place embeddings.

clip backend  : mean CLIP image embedding of the place's photos fused with the
                CLIP text embedding of its description + tags (same 512-d space).
tfidf backend : lightweight text-only fallback (no GPU / no model download),
                handy for testing the pipeline end to end.

Usage:
    python -m src.embeddings --backend clip      # needs torch + open_clip + photos
    python -m src.embeddings --backend tfidf
"""
import argparse
import json

import numpy as np
import pandas as pd

from .config import ALPHA, CLIP_MODEL, CLIP_PRETRAINED, EMB_IDS_PATH, EMB_PATH, IMAGE_DIR, PLACES_CSV


def place_text(row) -> str:
    tags = row.tags.replace("|", ", ")
    return f"A photo of {row.name}. {row.description} Known for {tags}."


def _norm(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def clip_embeddings(places: pd.DataFrame, alpha: float = ALPHA) -> np.ndarray:
    import open_clip
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained=CLIP_PRETRAINED, device=device)
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    model.eval()

    out = []
    with torch.no_grad():
        for row in places.itertuples():
            # CLIP's text encoder takes 77 tokens; tokenizer truncates longer text
            t = model.encode_text(tokenizer([place_text(row)]).to(device)).float().cpu().numpy()[0]
            t = _norm(t)

            files = sorted((IMAGE_DIR / row.place_id).glob("*.jpg")) if (IMAGE_DIR / row.place_id).exists() else []
            imgs = []
            for f in files:
                try:
                    imgs.append(preprocess(Image.open(f).convert("RGB")))
                except Exception:
                    pass
            if imgs:
                v = model.encode_image(torch.stack(imgs).to(device)).float().cpu().numpy()
                v = _norm(_norm(v).mean(axis=0))
                e = _norm(alpha * v + (1 - alpha) * t)
            else:
                e = t  # no photos: text only
            out.append(e)
            print(f"{row.place_id}: {len(imgs)} photos")
    return np.vstack(out).astype("float32")


def tfidf_embeddings(places: pd.DataFrame) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    # Tags count twice: they are the cleanest signal of the "experience"
    docs = [f"{r.description} {r.tags.replace('|', ' ')} {r.tags.replace('|', ' ')} {r.region_type}" for r in places.itertuples()]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit_transform(docs)
    k = min(48, tfidf.shape[1] - 1, len(places) - 1)
    return _norm(TruncatedSVD(k, random_state=0).fit_transform(tfidf)).astype("float32")


def build(backend: str):
    places = pd.read_csv(PLACES_CSV)
    emb = clip_embeddings(places) if backend == "clip" else tfidf_embeddings(places)
    np.save(EMB_PATH, emb)
    EMB_IDS_PATH.write_text(json.dumps({"backend": backend, "ids": places["place_id"].tolist()}))
    print(f"Saved {emb.shape} embeddings ({backend}) to {EMB_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["clip", "tfidf"], default="clip")
    build(ap.parse_args().backend)
