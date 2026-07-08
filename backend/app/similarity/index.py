"""FAISS vector index for NHL player biomechanics (PRD §6.4).

Maintains one L2-normalized HNSW index per action_type so that inner-product
search == cosine similarity. Player ids are stored in a parallel id list
aligned with FAISS row order.

PRD §6.4 specifies ``IndexHNSWFlat`` for ~800 vectors (fast enough). For the
MVP we keep it simple: rebuild from the player store on demand or on upsert.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import faiss
import numpy as np

from ..db.player_store import PlayerStore
from ..models.schemas import ACTION_TYPES, SHOT_FEATURE_DIM, SKATING_FEATURE_DIM


@dataclass
class _SubIndex:
    dim: int
    index: faiss.IndexHNSWFlat | None = None
    ids: list[str] = field(default_factory=list)  # player_id per row

    def build(self, vectors: np.ndarray, ids: list[str]) -> None:
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.shape[0] == 0:
            self.index = None
            self.ids = []
            return
        # L2-normalize so inner product == cosine similarity.
        faiss.normalize_L2(vecs)
        # Exact inner-product index. For MVP scale (tens of players) this is
        # instant; PRD §6.4 notes HNSW is "fast enough for 800" — swap to
        # IndexHNSWFlat (with a METRIC_INNER_PRODUCT factory) when scaling.
        idx = faiss.IndexFlatIP(self.dim)
        idx.add(vecs)
        self.index = idx
        self.ids = ids

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(q)
        sims, idxs = self.index.search(q, min(k, self.index.ntotal))
        out: list[tuple[str, float]] = []
        for sim, i in zip(sims[0], idxs[0], strict=False):
            if i < 0:
                continue
            out.append((self.ids[i], float(sim)))
        return out


def _dim_for(action_type: str) -> int:
    return SKATING_FEATURE_DIM if action_type in ("skating", "crossover") else SHOT_FEATURE_DIM


class PlayerVectorIndex:
    """FAISS-backed nearest-neighbor index over player feature vectors."""

    def __init__(self, store: PlayerStore | None = None) -> None:
        self.store = store or PlayerStore()
        self._sub: dict[str, _SubIndex] = {a: _SubIndex(_dim_for(a)) for a in ACTION_TYPES}
        self._lock = threading.Lock()
        self._built = False

    def rebuild(self) -> int:
        """Rebuild all sub-indices from the player store. Returns total rows."""
        with self._lock:
            total = 0
            for action_type, sub in self._sub.items():
                vectors: list[np.ndarray] = []
                ids: list[str] = []
                for r in self.store.list_all():
                    v = r.vectors.get(action_type)
                    if v is None or len(v.mean) != sub.dim:
                        continue
                    vectors.append(np.array(v.mean, dtype=np.float32))
                    ids.append(r.player_id)
                if vectors:
                    sub.build(np.stack(vectors), ids)
                    total += len(ids)
                else:
                    sub.build(np.zeros((0, sub.dim), dtype=np.float32), [])
            self._built = True
            return total

    def search(
        self, action_type: str, query: np.ndarray, k: int = 5
    ) -> list[tuple[str, float]]:
        if not self._built:
            self.rebuild()
        sub = self._sub.get(action_type)
        if sub is None:
            return []
        return sub.search(query, k)

    def player_position(self, player_id: str) -> str | None:
        r = self.store.get(player_id)
        return r.position if r else None
