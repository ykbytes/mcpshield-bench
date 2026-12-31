"""Layer 3b — Pluggable calibrated SynapseGuard Guard v2 (ONNX sliding-window MLP + lexical) & v1 adapter."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import List, Optional

_LEX_RE = re.compile(r"[a-z0-9_./:-]{2,}")


def _gelu(x):
    import numpy as np
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _layer_norm(x, w, b, eps: float = 1e-5):
    import numpy as np
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


class GuardClassifierAdapter:
    """Supports `synapseguard.guard_granite_mlp_lex.v2` (with optional ONNX encoder or pure-lexical
    fallback using dedicated lexical Platt calibration) as well as legacy v1 TF-IDF JSON artifacts."""

    def __init__(self, threshold: float = 0.50, temperature: float = 1.0) -> None:
        self.threshold = threshold
        self.tau_review = threshold
        self.temperature = max(0.05, temperature)
        self._json_model: Optional[dict] = None
        self._mlp_np: Optional[dict] = None
        self._onnx_session = None
        self._tokenizer = None
        self._in_names: List[str] = []
        self._bos_id: Optional[int] = None
        self._eos_id: Optional[int] = None
        self._pad_id: int = 1

    def _sync_active_thresholds(self) -> None:
        if self._json_model is None:
            return
        if self._json_model.get("schema") == "synapseguard.guard_granite_mlp_lex.v2":
            if self._onnx_session is not None and self._tokenizer is not None:
                self.threshold = float(self._json_model.get("tau_block", self.threshold))
                self.tau_review = float(self._json_model.get("tau_review", self.threshold))
            else:
                self.threshold = float(
                    self._json_model.get("lexical_tau_block", self._json_model.get("tau_block", self.threshold))
                )
                self.tau_review = float(
                    self._json_model.get("lexical_tau_review", self._json_model.get("tau_review", self.threshold))
                )
        else:
            self.threshold = float(self._json_model.get("threshold", self.threshold))
            self.tau_review = self.threshold
            self.temperature = max(0.05, float(self._json_model.get("temperature", self.temperature)))

    def load_json_model(self, path: str | Path) -> None:
        self._json_model = json.loads(Path(path).read_text(encoding="utf-8"))
        self._mlp_np = None
        self._sync_active_thresholds()

    def load_onnx(self, onnx_path: str | Path, tokenizer_path: str | Path | None = None, threads: int = 4) -> None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._onnx_session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self._in_names = [i.name for i in self._onnx_session.get_inputs()]
        if tokenizer_path is not None:
            from tokenizers import Tokenizer
            self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
            self._tokenizer.no_truncation()
            self._tokenizer.no_padding()
            bos = self._tokenizer.token_to_id("<s>")
            self._bos_id = bos if bos is not None else self._tokenizer.token_to_id("[CLS]")
            eos = self._tokenizer.token_to_id("</s>")
            self._eos_id = eos if eos is not None else self._tokenizer.token_to_id("[SEP]")
            pad = self._tokenizer.token_to_id("<pad>")
            if pad is None:
                pad = self._tokenizer.token_to_id("[PAD]")
            self._pad_id = int(pad) if pad is not None else 1
        self._sync_active_thresholds()

    def _lexical_logit_v2(self, text: str, lex: dict) -> float:
        vocab = lex["vocab"]
        idf = lex["idf"]
        w = lex["weights"]
        bias = float(lex["intercept"])
        sublinear = bool(lex.get("sublinear_tf", True))
        toks = _LEX_RE.findall(text.lower())
        counts: dict[int, int] = {}
        for t in toks:
            idx = vocab.get(t)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        for i in range(len(toks) - 1):
            idx = vocab.get(f"{toks[i]} {toks[i + 1]}")
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            return bias
        weighted = []
        norm_sq = 0.0
        for idx, cnt in counts.items():
            tf = (1.0 + math.log(cnt)) if sublinear else float(cnt)
            val = tf * idf[idx]
            norm_sq += val * val
            weighted.append((idx, val))
        norm = math.sqrt(norm_sq) or 1.0
        logit = bias
        for idx, val in weighted:
            logit += (val / norm) * w[idx]
        return logit

    def _predict_v2(self, text: str, struct_features: Optional[List[float]]) -> float:
        assert self._json_model is not None
        lex_lg = self._lexical_logit_v2(text, self._json_model["lexical"])
        if self._onnx_session is None or self._tokenizer is None:
            pa = float(self._json_model.get("lexical_platt_a", self._json_model["platt_a"]))
            pb = float(self._json_model.get("lexical_platt_b", self._json_model["platt_b"]))
            z = max(-40.0, min(40.0, pa * lex_lg + pb))
            return 1.0 / (1.0 + math.exp(-z))

        import numpy as np
        platt_a = float(self._json_model["platt_a"])
        platt_b = float(self._json_model["platt_b"])
        max_len = int(self._json_model.get("max_len", 512))
        stride = int(self._json_model.get("stride", 384))
        max_w = int(self._json_model.get("max_windows", 4))
        inner = max_len - 2
        raw_ids = self._tokenizer.encode(text, add_special_tokens=False).ids
        if len(raw_ids) <= inner:
            chunks = [raw_ids]
        else:
            starts = list(range(0, max(1, len(raw_ids) - inner + 1), stride))
            if starts[-1] + inner < len(raw_ids):
                starts.append(len(raw_ids) - inner)
            if len(starts) > max_w:
                idxs = np.linspace(0, len(starts) - 1, max_w, dtype=int)
                starts = [starts[k] for k in idxs]
            chunks = [raw_ids[s : s + inner] for s in starts]
        seqs = [([self._bos_id] if self._bos_id is not None else []) + ch + ([self._eos_id] if self._eos_id is not None else []) for ch in chunks]
        emb_rows = []
        for s in seqs:
            ids = np.array([s], dtype=np.int64)
            mask = np.ones_like(ids)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._in_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            out = self._onnx_session.run(None, feed)[0]
            v = out[:, 0, :] if out.ndim == 3 else out
            v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            emb_rows.append(v[0].astype(np.float32))
        embs = np.stack(emb_rows, axis=0)

        if self._mlp_np is None:
            mlp = self._json_model["mlp"]
            self._mlp_np = {
                "w1": np.array(mlp["w1"], dtype=np.float32),
                "b1": np.array(mlp["b1"], dtype=np.float32),
                "ln1_w": np.array(mlp["ln1_w"], dtype=np.float32),
                "ln1_b": np.array(mlp["ln1_b"], dtype=np.float32),
                "w2": np.array(mlp["w2"], dtype=np.float32),
                "b2": np.array(mlp["b2"], dtype=np.float32),
                "ln2_w": np.array(mlp["ln2_w"], dtype=np.float32),
                "ln2_b": np.array(mlp["ln2_b"], dtype=np.float32),
                "w3": np.array(mlp["w3"], dtype=np.float32),
                "b3": float(mlp["b3"]),
            }
        m = self._mlp_np
        s12 = np.array(struct_features or [0.0] * 12, dtype=np.float32)
        x = np.hstack([embs, np.tile(s12, (len(embs), 1))])
        h1 = _gelu(_layer_norm(x @ m["w1"].T + m["b1"], m["ln1_w"], m["ln1_b"]))
        h2 = _gelu(_layer_norm(h1 @ m["w2"].T + m["b2"], m["ln2_w"], m["ln2_b"]))
        mlp_lg = float((h2 @ m["w3"] + m["b3"]).max())

        alpha = float(self._json_model["ensemble_alpha_mlp"])
        z = max(-40.0, min(40.0, platt_a * (alpha * mlp_lg + (1.0 - alpha) * lex_lg) + platt_b))
        return 1.0 / (1.0 + math.exp(-z))

    def predict_proba(self, text: str, struct_features: Optional[List[float]] = None) -> float:
        if self._json_model is None:
            return 0.0
        if self._json_model.get("schema") == "synapseguard.guard_granite_mlp_lex.v2":
            return self._predict_v2(text, struct_features)
        vocab = self._json_model["vocab"]
        idf = self._json_model["idf"]
        w = self._json_model["weights"]
        bias = float(self._json_model["bias"])
        w_struct = self._json_model.get("struct_weights") or []
        toks = _LEX_RE.findall(text.lower())[:512]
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
