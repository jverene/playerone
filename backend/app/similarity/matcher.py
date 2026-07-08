"""Similarity matching engine (PRD §7).

Implements the §7.1 algorithm:
  1. Retrieve all player vectors for the action type from FAISS.
  2. Cosine similarity -> distance d_i = 1 - sim.
  3. Softmax with temperature tau: P_i = exp(-d_i / tau) / sum_j exp(-d_j / tau).
  4. Return top-k players with P_i * 100 as percentage.

Plus position filtering (§7.2) and confidence scoring (§7.3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import settings
from ..db.player_store import PlayerStore
from ..models.schemas import Match
from .index import PlayerVectorIndex


@dataclass
class MatchResult:
    matches: list[Match]
    feature_breakdown_query: dict[str, float]   # raw query feature values


def _softmax(distances: np.ndarray, tau: float) -> np.ndarray:
    """P_i = exp(-d_i / tau) / sum_j exp(-d_j / tau)."""
    if distances.size == 0:
        return np.array([])
    z = -distances / max(tau, 1e-6)
    z = z - z.max()  # numerical stability
    exp = np.exp(z)
    return exp / exp.sum()


def _is_forward(position: str) -> bool:
    return position in ("F", "C", "LW", "RW")


class SimilarityMatcher:
    def __init__(
        self,
        index: PlayerVectorIndex | None = None,
        store: PlayerStore | None = None,
        tau: float | None = None,
        top_k: int | None = None,
    ) -> None:
        self.store = store or PlayerStore()
        self.index = index or PlayerVectorIndex(self.store)
        self.tau = tau if tau is not None else settings.tau
        self.top_k = top_k if top_k is not None else settings.top_k

    def match(
        self,
        query: np.ndarray,
        action_type: str,
        input_position: str,
        query_quality: float = 0.85,
        feature_names: tuple[str, ...] | None = None,
    ) -> MatchResult:
        """Return the top-k matches with softmax probabilities and confidence."""
        # Retrieve a generous candidate set, then apply position filtering.
        raw = self.index.search(action_type, query, k=50)
        if not raw:
            return MatchResult(matches=[], feature_breakdown_query={})

        ids = [pid for pid, _ in raw]
        sims = np.array([s for _, s in raw])

        # Position filter (§7.2): forwards only match forwards, D only D.
        filtered = [
            (pid, sim)
            for pid, sim in zip(ids, sims, strict=False)
            if _positions_comparable(input_position, self.index.player_position(pid))
        ]
        if not filtered:
            filtered = list(zip(ids, sims, strict=False))

        f_ids = [pid for pid, _ in filtered]
        f_sims = np.array([s for _, s in filtered])
        distances = 1.0 - f_sims
        probs = _softmax(distances, self.tau)

        # Top-k by probability.
        order = np.argsort(probs)[::-1][: self.top_k]
        matches: list[Match] = []
        for i in order:
            pid = f_ids[i]
            rec = self.store.get(pid)
            name = f"{rec.first_name} {rec.last_name}" if rec else pid
            # Confidence (§7.3): blend input quality and database clip count.
            clip_count = 0
            if rec and action_type in rec.vectors:
                clip_count = rec.vectors[action_type].clip_count
            db_conf = min(1.0, clip_count / 10.0)  # saturates at 10 clips
            confidence = 0.5 * query_quality + 0.5 * db_conf
            matches.append(Match(
                player=name,
                similarity=float(probs[i]),
                confidence=round(confidence, 3),
            ))

        # Feature breakdown of the query vector for the dashboard.
        breakdown: dict[str, float] = {}
        if feature_names is not None:
            for name, val in zip(feature_names, query, strict=False):
                breakdown[name] = float(val)

        return MatchResult(matches=matches, feature_breakdown_query=breakdown)


def _positions_comparable(input_pos: str, db_pos: str | None) -> bool:
    """PRD §7.2: forwards compare to forwards, defensemen to defensemen."""
    if db_pos is None:
        return True
    return _is_forward(input_pos) == _is_forward(db_pos)
