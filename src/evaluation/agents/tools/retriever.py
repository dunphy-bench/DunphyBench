"""
Retriever: dense embedding search over the session's observation history.

Uses sentence-transformers (all-MiniLM-L6-v2) to encode observations and
queries; retrieves top-k entries by cosine similarity.

The model is loaded lazily on first use to avoid startup cost when the
retriever is disabled.

Agent interface — issue a tool_call action:
  {"observation": "...", "thoughts": "...", "action": "tool_call",
   "action_parameters": {"tool": "retriever", "query": "bedroom count"}}

Results are injected into the *next* turn's user message:
  RETRIEVAL RESULTS (query: "bedroom count")
  ────
  [Turn 3 | Env A] Two beds visible through doorway.
  [Turn 7 | Env B] Master bedroom confirmed — king bed.
  ────
"""
from __future__ import annotations


_MODEL_NAME = "all-MiniLM-L6-v2"


class Retriever:
    def __init__(self, top_k: int = 3) -> None:
        self.top_k = top_k
        self._model = None          # lazy-loaded SentenceTransformer
        self._entries: list[dict] = []
        self._embeddings = None     # numpy array shape (N, D), built incrementally

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def clear(self) -> None:
        self._entries = []
        self._embeddings = None

    # ── Index ──────────────────────────────────────────────────────────────

    def add(self, entry: dict) -> None:
        """
        Index one history entry.  `entry` must have at least:
          turn, env_label, step, observation (str)
        """
        import numpy as np
        text = entry.get("observation") or ""
        emb  = self._encode(text)
        self._entries.append(entry)
        if self._embeddings is None:
            self._embeddings = emb[np.newaxis, :]
        else:
            self._embeddings = np.vstack([self._embeddings, emb])

    # ── Query ──────────────────────────────────────────────────────────────

    def query(self, q: str) -> list[dict]:
        """Return top-k entries by cosine similarity to the query string."""
        import numpy as np
        if not self._entries or self._embeddings is None:
            return []
        q_emb   = self._encode(q)                              # (D,)
        # Cosine similarity: dot(E, q) / (||E|| * ||q||)
        norms   = np.linalg.norm(self._embeddings, axis=1) * (np.linalg.norm(q_emb) + 1e-8)
        norms   = np.where(norms == 0, 1e-8, norms)
        sims    = self._embeddings @ q_emb / norms             # (N,)
        k       = min(self.top_k, len(self._entries))
        top_idx = np.argsort(sims)[::-1][:k]
        return [self._entries[int(i)] for i in top_idx]

    # ── Internal ───────────────────────────────────────────────────────────

    def _encode(self, text: str):
        emb = self._model_instance.encode([text], show_progress_bar=False)
        return emb[0]

    @property
    def _model_instance(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            print(f"  [Retriever] Loading {_MODEL_NAME} …")
            self._model = SentenceTransformer(_MODEL_NAME)
            print("  [Retriever] Model ready.")
        return self._model
