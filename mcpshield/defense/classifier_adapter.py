"""Layer 3b — Pluggable calibrated small-encoder / JSON guard classifier adapter."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional


class GuardClassifierAdapter:
    """Supports either a lightweight pure-Python JSON TF-IDF+LogReg artifact or ONNX Runtime."""

    def __init__(self, threshold: float = 0.50, temperature: float = 1.0) -> None:
        self.threshold = threshold
        self.temperature = max(0.05, temperature)
        self._json_model: Optional[dict] = None
        self._onnx_session = None

    def load_json_model(self, path: str | Path) -> None:
        self._json_model = json.loads(Path(path).read_text(encoding="utf-8"))
        self.threshold = float(self._json_model.get("threshold", self.threshold))
        self.temperature = max(0.05, float(self._json_model.get("temperature", self.temperature)))

    def load_onnx(self, path: str | Path) -> None:
        import onnxruntime as ort  # optional dependency
        self._onnx_session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def predict_proba(self, text: str, struct_features: Optional[List[float]] = None) -> float:
        if self._json_model is None:
            return 0.0
        vocab = self._json_model["vocab"]
        idf = self._json_model["idf"]
        w = self._json_model["weights"]
        bias = float(self._json_model["bias"])
        w_struct = self._json_model.get("struct_weights") or []

        # Tokenize identically to training script (lowercase word + bigrams).
        import re
        toks = re.findall(r"[a-z0-9_./:-]{2,}", text.lower())[:512]
        bigrams = [f"{toks[i]} {toks[i+1]}" for i in range(len(toks) - 1)]
        tf: dict[str, int] = {}
        for t in toks + bigrams:
            if t in vocab:
                tf[t] = tf.get(t, 0) + 1
        norm = math.sqrt(sum((cnt * idf[vocab[t]]) ** 2 for t, cnt in tf.items())) or 1.0
        logit = bias
        for t, cnt in tf.items():
            idx = vocab[t]
            logit += ((cnt * idf[idx]) / norm) * w[idx]
        if struct_features and w_struct:
            for fv, wv in zip(struct_features, w_struct):
                logit += float(fv) * float(wv)
        scaled = max(-30.0, min(30.0, logit / self.temperature))
        return 1.0 / (1.0 + math.exp(-scaled))
