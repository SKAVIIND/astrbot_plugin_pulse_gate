"""轻量意图/目标模型：BGE embedding + 手工特征 + 逻辑回归。"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

BOT_TAG = "{BOT}"

FEATURE_NAMES = [
    "len_norm",
    "has_question",
    "has_you",
    "has_plural",
    "has_ask_word",
    "has_exclaim",
    "has_emoji",
    "repeat_ratio",
    "digit_ratio",
    "punct_ratio",
    "is_short",
    "prev_is_bot",
    "prev_has_you",
    "recent_bot_speaks",
    "has_bot_tag",
]


def normalize_bot_mentions(text: str, names: List[str]) -> str:
    """把配置里的 Bot 昵称统一替换成 {BOT}，便于通用训练和推理。"""
    text = str(text or "")
    aliases = sorted({str(name).strip().lstrip("@") for name in names if str(name).strip()}, key=len, reverse=True)
    for alias in aliases:
        text = text.replace("@" + alias, BOT_TAG).replace(alias, BOT_TAG)
    return text


def extract_text_features(text: str, context: Dict[str, Any] | None = None) -> List[float]:
    text = str(text or "")
    n = max(1, len(text))
    counts: Dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    repeat_ratio = (max(counts.values()) / n) if counts else 0.0
    punct = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    digits = sum(1 for ch in text if ch.isdigit())
    emoji = any(ord(ch) > 0x1F000 for ch in text)
    context = context or {}
    return [
        min(n, 200) / 200.0,
        1.0 if ("?" in text or "？" in text) else 0.0,
        1.0 if ("你" in text or "您" in text) else 0.0,
        1.0 if any(word in text for word in ("大家", "各位", "你们", "群友")) else 0.0,
        1.0
        if any(word in text for word in ("怎么", "什么", "为什么", "如何", "哪", "多少", "吗"))
        else 0.0,
        1.0 if ("!" in text or "！" in text) else 0.0,
        1.0 if emoji else 0.0,
        repeat_ratio,
        digits / n,
        punct / n,
        1.0 if n <= 4 else 0.0,
        1.0 if context.get("prev_is_bot") else 0.0,
        1.0 if context.get("prev_has_you") else 0.0,
        1.0 if context.get("recent_bot_speaks") else 0.0,
        1.0 if BOT_TAG in text else 0.0,
    ]


@dataclass
class PulsePrediction:
    reply_prob: float
    target_class: str
    target_probs: Dict[str, float]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "reply_prob": round(self.reply_prob, 4),
            "target": self.target_class,
            "target_probs": {k: round(v, 4) for k, v in self.target_probs.items()},
        }


class PulseModel:
    def __init__(self, payload: Dict[str, Any]):
        self.payload = payload
        self.embedding_dim = int(payload.get("embedding_dim", 0))
        self.mean: List[float] = list(payload.get("mean") or [])
        self.std: List[float] = list(payload.get("std") or [])
        self.intent_coef: List[float] = list((payload.get("intent") or {}).get("coef") or [])
        self.intent_intercept = float((payload.get("intent") or {}).get("intercept", 0.0))
        target = payload.get("target") or {}
        self.target_classes: List[str] = list(target.get("classes") or [])
        self.target_coef: List[List[float]] = [list(row) for row in (target.get("coef") or [])]
        self.target_intercept: List[float] = list(target.get("intercept") or [])

    @classmethod
    def load(cls, path: str | Path) -> Optional["PulseModel"]:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if not payload.get("intent") or not payload.get("target"):
                return None
            return cls(payload)
        except Exception:
            return None

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0:
            z = math.exp(-value)
            return 1.0 / (1.0 + z)
        z = math.exp(value)
        return z / (1.0 + z)

    def _features(
        self, embedding: List[float], text: str, context: Dict[str, Any] | None = None
    ) -> List[float]:
        raw = list(embedding[: self.embedding_dim]) + extract_text_features(text, context)
        if len(self.mean) != len(raw):
            raise ValueError("feature dimension mismatch")
        out = []
        for value, mean, std in zip(raw, self.mean, self.std):
            out.append((value - mean) / (std if std > 1e-6 else 1.0))
        return out

    def predict(
        self, embedding: List[float], text: str, context: Dict[str, Any] | None = None
    ) -> PulsePrediction:
        x = self._features(embedding, text, context)
        intent_z = self.intent_intercept + sum(c * v for c, v in zip(self.intent_coef, x))
        reply_prob = self._sigmoid(intent_z)

        target_probs: Dict[str, float] = {}
        if self.target_classes and self.target_coef:
            logits = []
            for coef, bias in zip(self.target_coef, self.target_intercept):
                logits.append(bias + sum(c * v for c, v in zip(coef, x)))
            top = max(logits)
            exps = [math.exp(v - top) for v in logits]
            total = sum(exps) or 1.0
            target_probs = {
                name: value / total for name, value in zip(self.target_classes, exps)
            }
        target_class = max(target_probs, key=target_probs.get) if target_probs else "GROUP"
        return PulsePrediction(reply_prob, target_class, target_probs)
