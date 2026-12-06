"""Train a lightweight intent/target model on BGE embeddings.

Usage (inside the AstrBot container):
    python train.py /tmp/traces_labeled.jsonl /AstrBot/data/plugins/.../training/model.json
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import List, Tuple

import numpy as np

PLUGIN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN_DIR))
from pulse_model import FEATURE_NAMES, extract_text_features, normalize_bot_mentions  # noqa: E402

import os
BGE_URL = os.getenv('BGE_URL', 'http://127.0.0.1:8000/v1/embeddings')
MODEL = "bge-small-zh-v1.5"


def embed(texts: List[str]) -> np.ndarray:
    out = []
    for start in range(0, len(texts), 64):
        batch = texts[start : start + 64]
        body = json.dumps({"input": batch, "model": MODEL}).encode()
        req = urllib.request.Request(
            BGE_URL, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            payload = json.load(response)
        data = sorted(payload["data"], key=lambda item: item["index"])
        out.extend([item["embedding"] for item in data])
    return np.asarray(out, dtype=np.float64)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def train_logreg(
    x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray, l2: float = 1e-3, iters: int = 1200
) -> Tuple[np.ndarray, float]:
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    theta = np.zeros(d + 1)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    lr = 0.05
    for t in range(1, iters + 1):
        p = sigmoid(xb @ theta)
        grad = xb.T @ (sample_weight * (p - y)) / n
        grad[:-1] += l2 * theta[:-1]
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad * grad)
        mhat = m / (1 - beta1**t)
        vhat = v / (1 - beta2**t)
        theta -= lr * mhat / (np.sqrt(vhat) + eps)
    return theta[:-1], float(theta[-1])


def train_softmax(
    x: np.ndarray, y: np.ndarray, n_classes: int, sample_weight: np.ndarray, l2: float = 1e-3, iters: int = 1200
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    w = np.zeros((n_classes, d + 1))
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    y_onehot = np.eye(n_classes)[y]
    beta1, beta2, eps, lr = 0.9, 0.999, 1e-8, 0.05
    for t in range(1, iters + 1):
        logits = xb @ w.T
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        grad = (probs - y_onehot) * sample_weight[:, None]
        grad = grad.T @ xb / n
        grad[:, :-1] += l2 * w[:, :-1]
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad * grad)
        mhat = m / (1 - beta1**t)
        vhat = v / (1 - beta2**t)
        w -= lr * mhat / (np.sqrt(vhat) + eps)
    return w[:, :-1], w[:, -1]


def auc(y: np.ndarray, score: np.ndarray) -> float:
    pos = score[y == 1]
    neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def load_bot_names() -> list[str]:
    import os
    raw = os.getenv("BOT_NAMES", "")
    if raw:
        return [item.strip() for item in raw.split(",") if item.strip()]
    path = Path("/AstrBot/data/config/astrbot_plugin_pulse_gate_config.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        names = [item.strip() for item in str(data.get("bot_names") or "").split(",") if item.strip()]
        if data.get("bot_display_name"):
            names.append(str(data["bot_display_name"]))
        return names or ["assistant"]
    except Exception:
        return ["assistant"]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: train.py data1.jsonl [data2.jsonl ...] output.json")
    data_paths = [Path(value) for value in sys.argv[1:-1]]
    out_path = Path(sys.argv[-1])
    rows = []
    for data_path in data_paths:
        rows.extend(
            json.loads(line)
            for line in data_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    bot_names = load_bot_names()
    for row in rows:
        row["text"] = normalize_bot_mentions(row.get("text", ""), bot_names)
        row.setdefault("prev_is_bot", False)
        row.setdefault("prev_has_you", False)
        row.setdefault("recent_bot_speaks", False)
    rows.sort(key=lambda row: int(row.get("ts") or 0))
    texts = [row["text"] for row in rows]
    embeddings = embed(texts)
    hand = np.asarray(
        [
            extract_text_features(
                row["text"],
                {
                    "prev_is_bot": row.get("prev_is_bot"),
                    "prev_has_you": row.get("prev_has_you"),
                    "recent_bot_speaks": row.get("recent_bot_speaks"),
                },
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    x_raw = np.hstack([embeddings, hand])

    split = max(1, int(len(rows) * 0.8))
    x_train, x_val = x_raw[:split], x_raw[split:]
    rows_train, rows_val = rows[:split], rows[split:]

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std

    y_train = np.asarray([
        float(row.get("teacher_p", row.get("reply", row.get("label_reply", 0))))
        for row in rows_train
    ])
    y_val = np.asarray([
        float(row.get("teacher_p", row.get("reply", row.get("label_reply", 0))))
        for row in rows_val
    ])
    y_train_bin = (y_train >= 0.5).astype(int)
    y_val_bin = (y_val >= 0.5).astype(int)
    weights = np.where(y_train >= 0.5, 2.0, 1.0)

    coef, intercept = train_logreg(x_train, y_train, weights, l2=1e-2)
    val_score = sigmoid(x_val @ coef + intercept)
    print("intent AUC", round(auc(y_val_bin, val_score), 4), "val positives", int(y_val_bin.sum()))
    print("prob MAE", round(float(np.abs(val_score - y_val).mean()), 4))
    for ratio in (0.05, 0.1):
        k = max(1, int(len(val_score) * ratio))
        top = np.argsort(val_score)[-k:]
        precision = float(y_val_bin[top].mean())
        print(f"precision@{int(ratio*100)}%", round(precision, 3), "picked", k)

    target_map = {"BOT": 0, "OTHER": 1, "GROUP": 2}
    t_train = np.asarray([
        target_map.get(row.get("teacher_target", row.get("target", row.get("label_target"))), 2)
        for row in rows_train
    ])
    t_val = np.asarray([
        target_map.get(row.get("teacher_target", row.get("target", row.get("label_target"))), 2)
        for row in rows_val
    ])
    cw = np.ones(3)
    for c in range(3):
        count = max(1, int((t_train == c).sum()))
        cw[c] = min(8.0, len(t_train) / (3 * count))
    sample_cw = np.asarray([cw[c] for c in t_train], dtype=np.float64)
    tw, tb = train_softmax(x_train, t_train, 3, sample_cw)
    logits = x_val @ tw.T + tb
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    bot_score = probs[:, 0]
    bot_y = (t_val == 0).astype(int)
    print("target BOT AUC", round(auc(bot_y, bot_score), 4), "val BOT", int(bot_y.sum()))
    print("target acc", round(float((probs.argmax(axis=1) == t_val).mean()), 4))

    payload = {
        "version": 1,
        "embedding_model": MODEL,
        "embedding_dim": int(embeddings.shape[1]),
        "feature_names": [f"emb_{i}" for i in range(embeddings.shape[1])] + FEATURE_NAMES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "intent": {"coef": coef.tolist(), "intercept": intercept},
        "target": {
            "classes": ["BOT", "OTHER", "GROUP"],
            "coef": tw.tolist(),
            "intercept": tb.tolist(),
        },
        "metrics": {
            "rows": len(rows),
            "train_rows": split,
            "val_rows": len(rows) - split,
            "reply_positive": int(y_train_bin.sum() + y_val_bin.sum()),
            "intent_auc": round(auc(y_val_bin, val_score), 4),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("saved", out_path, "size", out_path.stat().st_size)


if __name__ == "__main__":
    main()
