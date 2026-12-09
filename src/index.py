"""Vector index over place embeddings (FAISS if installed, NumPy otherwise)."""
import json

import numpy as np

from .config import EMB_IDS_PATH, EMB_PATH


class PlaceIndex:
    def __init__(self):
        self.emb = np.load(EMB_PATH).astype("float32")
        meta = json.loads(EMB_IDS_PATH.read_text())
        self.ids, self.backend = meta["ids"], meta["backend"]
        self.pos = {pid: i for i, pid in enumerate(self.ids)}
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.emb.shape[1])   # inner product = cosine on unit vectors
            self.index.add(self.emb)
        except ImportError:
            self.index = None

    def search(self, place_id: str, k: int):
        q = self.emb[self.pos[place_id]][None, :]
        if self.index is not None:
            sims, idx = self.index.search(q, k + 1)
            sims, idx = sims[0], idx[0]
        else:
            all_sims = self.emb @ q[0]
            idx = np.argsort(-all_sims)[: k + 1]
            sims = all_sims[idx]
        return [(self.ids[i], float(s)) for i, s in zip(idx, sims) if self.ids[i] != place_id][:k]
