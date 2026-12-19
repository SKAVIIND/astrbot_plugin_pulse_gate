"""AstrBot 感知层插件：BGE 两层漏斗，只决定“回不回”，不负责生成回复。

工作方式：
- 每条消息先做意图（REPLY / IGNORE）和目标对象（是否对 Bot 说）判断
- 忽略的消息调用 event.stop_event()，AstrBot 默认 LLM 不会回复
- 允许的消息设置 is_wake / is_at_or_wake_command，让 AstrBot 继续走原有
  persona、LLM Provider、NapCat/AstrBot 适配器链路
- 支持随机心跳延迟、消息合并、冷却、每群预算、群白名单

回复生成、人格、模型提供商全部继续使用 AstrBot 自己的配置。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import At, Image, Plain, Reply
from astrbot.api.star import Context, Star, StarTools

from .pulse_model import PulseModel, normalize_bot_mentions


DEFAULT_POLICY: Dict[str, Any] = {
    "intent": {
        "reply_templates": [
            "@assistant 帮我看看这个报错",
            "assistant 你觉得这个方案怎么样",
            "这个报错是什么原因导致的",
            "帮我解释一下这个概念",
            "这个参数怎么调",
        ],
        "ignore_templates": [
            "今天中午吃什么",
            "晚安各位",
            "111 111 111",
            "群友之间互相聊天",
            "和我无关的群聊",
        ],
    },
    "target": {
        "to_bot_templates": [
            "A对assistant说：帮我看看这个",
            "@assistant 你觉得呢",
            "回复assistant的消息",
            "问assistant一个问题",
        ],
        "not_to_bot_templates": [
            "A对B说：你预算多少",
            "群友之间互相聊天",
            "在群里泛问，没有明确对象",
            "提到assistant但不是在问她",
        ],
        "third_person_markers": ["刚才说的", "之前说的", "那个说法", "提过", "说过"],
        "direct_address_markers": ["你觉得", "在吗", "帮我", "看一下", "解释", "怎么", "来张图"],
    },
}


CONFIG_SECTIONS: Dict[str, List[str]] = {
    "runtime": [
        "enabled", "enforce", "group_mode", "private_mode",
        "group_whitelist", "ignore_platforms", "ignore_commands",
    ],
    "perception": [
        "bot_names", "bot_display_name", "bypass_direct_address",
        "allow_ambiguous_target",
    ],
    "heartbeat": [
        "heartbeat_min_sec", "heartbeat_max_sec", "max_buffer_messages",
        "merge_separator", "cooldown_messages", "cooldown_seconds",
        "budget_window_seconds", "max_replies", "quote_trigger_message",
        "preserve_merged_components",
    ],
    "decision": [
        "decision_chain", "decision_strategy", "decision_fallback",
    ],
    "judge": [
        "judge_endpoint", "judge_protocol", "judge_proxy", "judge_api_key",
        "judge_model", "judge_threshold", "judge_timeout",
        "judge_context_size", "judge_persona", "judge_persona_max_chars",
        "judge_shadow_mode", "judge_cache_ttl",
    ],
    "vector": [
        "embedding_provider_id", "use_model", "shadow_mode", "model_path",
        "reply_threshold", "target_threshold", "policy_path",
        "intent_min_score", "intent_min_margin", "target_min_score",
        "target_min_margin",
    ],
    "llm": [
        "llm_judge_provider", "llm_judge_history_messages", "llm_judge_persona",
        "llm_judge_persona_max_chars", "llm_judge_threshold",
        "llm_judge_timeout", "llm_shadow_mode",
    ],
    "review": [
        "debug", "review_enabled", "review_window", "review_flush_seconds",
    ],
}
CONFIG_BACKUP_NAME = "config_backup.json"

@dataclass
class Record:
    message_id: str
    sender: str
    user_id: str
    text: str
    components: List[Any] = field(default_factory=list)
    is_bot: bool = False
    is_private: bool = False
    mentions_bot: bool = False
    mentions_other: bool = False
    reply_to_bot: bool = False
    reply_to_other: bool = False
    reply_sender: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class SessionState:
    history: Deque[Record] = field(default_factory=lambda: deque(maxlen=30))
    pending: List[Record] = field(default_factory=list)
    message_index: int = 0
    last_reply_index: Optional[int] = None
    last_reply_at: float = 0.0
    reply_times: List[float] = field(default_factory=list)
    latest_event: Any = None
    merge_timer: Optional[asyncio.Task] = None
    merge_generation: int = 0
    merge_direct: bool = False
    merge_quote_id: str = ""
    merge_mode: str = "both"
    seen_ids: Deque[str] = field(default_factory=lambda: deque(maxlen=100))
    timeline: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=80))
    pending_reviews: List[Dict[str, Any]] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class BgeClient:
    """Embedding 客户端：只使用 AstrBot 原生 embedding provider。"""

    def __init__(self, provider=None):
        self.provider = provider
        self._cache: Dict[str, List[float]] = {}
        self._lock: Optional[asyncio.Lock] = None

    def set_provider(self, provider) -> None:
        self.provider = provider
        self._cache.clear()

    async def embed_async(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.provider is None:
            raise RuntimeError("未配置 embedding provider")
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            pending = [text for text in texts if text not in self._cache]
            if pending:
                vectors = await self.provider.get_embeddings(pending)
                for text, vector in zip(pending, vectors):
                    self._cache[text] = list(vector)
            return [self._cache[text] for text in texts]

    @staticmethod
    def cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if not na or not nb:
            return 0.0
        return dot / (na * nb)

    async def score_labels(
        self, text: str, labels: Dict[str, List[str]]
    ) -> Dict[str, Tuple[float, str]]:
        vector = (await self.embed_async([text]))[0]
        result: Dict[str, Tuple[float, str]] = {}
        for label, templates in labels.items():
            best_score, best_template = -1.0, ""
            for template, template_vector in zip(templates, await self.embed_async(templates)):
                score = self.cosine(vector, template_vector)
                if score > best_score:
                    best_score, best_template = score, template
            result[label] = (best_score, best_template)
        return result


class PerceptionRouterPlugin(Star):
    """BGE 感知层：意图漏斗 + 目标对象漏斗 + 防过度回应。"""

    def __init__(self, context: Context, config: AstrBotConfig | None = None):
        super().__init__(context)
        self.config = config or {}
        self._migrate_config()
        self.policy = self._load_policy()
        self.intent_labels = {
            "REPLY": list((self.policy.get("intent") or {}).get("reply_templates") or [])
            or DEFAULT_POLICY["intent"]["reply_templates"],
            "IGNORE": list((self.policy.get("intent") or {}).get("ignore_templates") or [])
            or DEFAULT_POLICY["intent"]["ignore_templates"],
        }
        self.target_labels = {
            "TO_BOT": list((self.policy.get("target") or {}).get("to_bot_templates") or [])
            or DEFAULT_POLICY["target"]["to_bot_templates"],
            "NOT_TO_BOT": list(
                (self.policy.get("target") or {}).get("not_to_bot_templates") or []
            )
            or DEFAULT_POLICY["target"]["not_to_bot_templates"],
        }
        self.third_markers = list(
            (self.policy.get("target") or {}).get("third_person_markers") or []
        )
        self.direct_markers = list(
            (self.policy.get("target") or {}).get("direct_address_markers") or []
        )
        self.bot_names = self._cfg_list("bot_names", "assistant,小助手")
        self.bge = BgeClient()
        self.sessions: Dict[str, SessionState] = {}
        self.bge_ready = False
        self.model: Optional[PulseModel] = None
        self.embedding_provider = None
        self._judge_persona_cache: Dict[str, Tuple[float, str]] = {}
        self._external_judge_cache: Dict[str, Tuple[float, float, int]] = {}
        self._review_path: Optional[Path] = None

    def _refresh_embedding_options(self) -> None:
        """把当前可用的 embedding provider 写入 schema，让 WebUI 显示下拉。"""
        try:
            providers = list(self.context.get_all_embedding_providers())
            options = []
            for provider in providers:
                try:
                    pid = str(provider.meta().id)
                except Exception:
                    continue
                if pid and pid not in options:
                    options.append(pid)
            schema_path = Path(__file__).resolve().parent / "_conf_schema.json"
            data = json.loads(schema_path.read_text(encoding="utf-8"))
            vector = data.get("vector") or {}
            items = vector.get("items") or {}
            field = items.get("embedding_provider_id") or {}
            if field.get("options") != options:
                field["options"] = options
                items["embedding_provider_id"] = field
                vector["items"] = items
                data["vector"] = vector
                schema_path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                logger.info("[pulse-gate] 已更新 embedding provider 下拉: %s", options)
        except Exception:
            logger.debug("[pulse-gate] 更新 embedding provider 下拉失败", exc_info=True)

    async def initialize(self):
        self._review_path = self._plugin_data_dir() / "review.jsonl"
        self._refresh_embedding_options()
        self.embedding_provider = self._resolve_embedding_provider()
        if self.embedding_provider is not None:
            self.bge.set_provider(self.embedding_provider)
            try:
                logger.info(
                    "[pulse-gate] 使用 AstrBot embedding provider: %s (dim=%s)",
                    self.embedding_provider.meta().id,
                    self.embedding_provider.get_dim(),
                )
            except Exception:
                logger.info("[pulse-gate] 使用 AstrBot embedding provider")
        self._load_model()
        if self.embedding_provider is not None:
            try:
                self._persist_embedding_provider(
                    self.embedding_provider.meta().id
                )
            except Exception:
                logger.debug("[pulse-gate] 写回 embedding provider 失败", exc_info=True)
        try:
            await self.bge.embed_async(
                self.intent_labels["REPLY"]
                + self.intent_labels["IGNORE"]
                + self.target_labels["TO_BOT"]
                + self.target_labels["NOT_TO_BOT"],
            )
            self.bge_ready = True
            logger.info(
                "[pulse-gate] embedding 模板已预热 | intent=%d target=%d",
                len(self.intent_labels["REPLY"]) + len(self.intent_labels["IGNORE"]),
                len(self.target_labels["TO_BOT"]) + len(self.target_labels["NOT_TO_BOT"]),
            )
        except Exception as exc:
            logger.warning("[pulse-gate] embedding 预热失败，将按需重试: %s", exc)

    @staticmethod
    def _plugin_data_dir() -> Path:
        try:
            from astrbot.core.utils.astrbot_path import get_astrbot_data_path

            base = Path(get_astrbot_data_path())
        except Exception:
            base = Path.home() / ".astrbot" / "data"
        path = base / "plugin_data" / "astrbot_plugin_pulse_gate"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _track_message(self, state: SessionState, record: Record) -> None:
        if not self._cfg_bool("review_enabled", True):
            return
        entry = {
            "time": round(record.timestamp, 3),
            "sender": record.sender,
            "text": record.text,
            "is_bot": record.is_bot,
        }
        state.timeline.append(entry)
        window = max(0, int(self._cfg("review_window", 5) or 0))
        flush_seconds = max(30, int(self._cfg("review_flush_seconds", 600) or 600))
        now = time.time()
        keep = []
        for item in state.pending_reviews:
            if window <= 0:
                self._write_review(item)
                continue
            item["after"].append(entry)
            if len(item["after"]) >= window or now - item["time"] >= flush_seconds:
                self._write_review(item)
            else:
                keep.append(item)
        state.pending_reviews = keep

    def _record_review(
        self,
        state: SessionState,
        umo: str,
        merged: str,
        allow: bool,
        reason: str,
    ) -> None:
        if not self._cfg_bool("review_enabled", True):
            return
        window = max(0, int(self._cfg("review_window", 5) or 0))
        before = list(state.timeline)[-(window + 1):-1] if window else []
        item = {
            "time": time.time(),
            "umo": umo,
            "decision": "REPLY" if allow else "IGNORE",
            "reason": reason,
            "merged": merged,
            "before": before,
            "after": [],
        }
        if window <= 0:
            self._write_review(item)
        else:
            state.pending_reviews.append(item)

    def _write_review(self, item: Dict[str, Any]) -> None:
        if self._review_path is None:
            return
        try:
            with self._review_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        except Exception:
            logger.debug("[pulse-gate] 写入 review 失败", exc_info=True)

    def _flush_reviews(self, state: SessionState) -> None:
        for item in state.pending_reviews:
            self._write_review(item)
        state.pending_reviews.clear()

    def _resolve_embedding_provider(self):
        provider_id = str(self._cfg("embedding_provider_id", "") or "").strip()
        try:
            providers = list(self.context.get_all_embedding_providers())
        except Exception:
            logger.warning("[pulse-gate] 获取 embedding provider 失败", exc_info=True)
            return None
        if not providers:
            logger.warning("[pulse-gate] 没有可用的 embedding provider")
            return None
        detail = []
        for provider in providers:
            try:
                detail.append(f"{provider.meta().id}(dim={provider.get_dim()})")
            except Exception:
                detail.append(str(provider.meta().id))
        logger.info("[pulse-gate] 可用 embedding providers: %s", ", ".join(detail))
        if provider_id:
            for provider in providers:
                if provider.meta().id == provider_id:
                    return provider
            logger.warning(
                "[pulse-gate] 未找到 embedding provider %s，回退到 %s",
                provider_id,
                providers[0].meta().id,
            )
            return providers[0]
        return providers[0]

    def _persist_embedding_provider(self, provider_id: str) -> None:
        """把实际使用的 provider 写回配置，避免 UI 显示空值。"""
        provider_id = str(provider_id or "").strip()
        if not provider_id:
            return
        try:
            current = str(self._cfg("embedding_provider_id", "") or "").strip()
            if current == provider_id:
                return
            vector = self.config.get("vector")
            if not isinstance(vector, dict):
                vector = {}
                self.config["vector"] = vector
            vector["embedding_provider_id"] = provider_id
            saver = getattr(self.config, "save_config", None)
            if callable(saver):
                saver()
            logger.info(
                "[pulse-gate] 已写入 embedding_provider_id=%s", provider_id
            )
        except Exception:
            logger.debug("[pulse-gate] 保存 embedding_provider_id 失败", exc_info=True)

    def _load_model(self) -> None:
        if not self._cfg_bool("use_model", True):
            logger.info("[pulse-gate] 模型已关闭（use_model=false）")
            return
        path_value = str(self._cfg("model_path", "training/model.json") or "training/model.json")
        path = Path(path_value)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        self.model = PulseModel.load(path)
        provider = getattr(self, "embedding_provider", None)
        if self.model is not None and provider is not None:
            try:
                dim = int(provider.get_dim())
            except Exception:
                dim = 0
            if dim and dim != self.model.embedding_dim:
                configured = str(self._cfg("embedding_provider_id", "") or "").strip()
                if not configured:
                    try:
                        for candidate in self.context.get_all_embedding_providers():
                            if int(candidate.get_dim()) == self.model.embedding_dim:
                                self.embedding_provider = candidate
                                self.bge.set_provider(candidate)
                                dim = self.model.embedding_dim
                                logger.info(
                                    "[pulse-gate] 自动切换到维度匹配的 embedding provider: %s",
                                    candidate.meta().id,
                                )
                                self._persist_embedding_provider(
                                    candidate.meta().id
                                )
                                break
                    except Exception:
                        logger.debug("[pulse-gate] 自动选择 embedding provider 失败", exc_info=True)
            if dim and dim != self.model.embedding_dim:
                logger.warning(
                    "[pulse-gate] embedding provider 维度 %s 与模型 %s 不一致，改用模板相似度",
                    dim,
                    self.model.embedding_dim,
                )
                self.model = None
        if self.model is None:
            logger.warning("[pulse-gate] 模型加载失败或不存在: %s", path)
        else:
            logger.info(
                "[pulse-gate] 模型已加载: %s | shadow=%s | reply_threshold=%.2f",
                path.name,
                self._cfg_bool("shadow_mode", True),
                self._cfg_float("reply_threshold", 0.5),
            )

    def _cfg_bool(self, key: str, default: bool) -> bool:
        value = self._cfg(key, default)
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on", "是", "开")
        return bool(value)

    def _cfg_float(self, key: str, default: float) -> float:
        try:
            return float(self._cfg(key, default))
        except (TypeError, ValueError):
            return default

    def _normalize_for_model(self, text: str) -> str:
        names = list(self.bot_names) + [str(self._cfg("bot_display_name", "assistant"))]
        return normalize_bot_mentions(text, names)

    @staticmethod
    def _model_context(state: SessionState, latest: Record) -> Dict[str, Any]:
        history = [item for item in state.history if item.message_id != latest.message_id]
        previous = history[-1] if history else None
        prev_text = previous.text if previous else ""
        recent_bot = any(item.is_bot for item in history[-5:])
        return {
            "prev_is_bot": bool(previous and previous.is_bot),
            "prev_has_you": bool(previous and ("你" in prev_text or "您" in prev_text)),
            "recent_bot_speaks": recent_bot,
        }

    def _load_config_backup(self) -> Dict[str, Any]:
        try:
            path = self._plugin_data_dir() / CONFIG_BACKUP_NAME
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
        except Exception:
            logger.debug("[pulse-gate] 读取配置备份失败", exc_info=True)
        return {}

    @staticmethod
    def _find_in_dict(data: Dict[str, Any], key: str) -> Tuple[bool, Any]:
        if not isinstance(data, dict):
            return False, None
        if key in data:
            return True, data[key]
        for value in data.values():
            if isinstance(value, dict) and key in value:
                return True, value[key]
        return False, None

    @staticmethod
    def _as_bool(value: Any, default: bool = False) -> bool:
        if isinstance(value, str):
            text = value.strip().lower()
            if text in ("1", "true", "yes", "on", "是", "开"):
                return True
            if text in ("0", "false", "no", "off", "否", "关"):
                return False
            return default
        return default if value is None else bool(value)

    def _derive_legacy_decision(self, data: Dict[str, Any]) -> Tuple[List[str], str]:
        """把旧版的 enable_emb_judge / judge_order 迁移成 decision_chain。"""
        def get(key: str, default: Any) -> Any:
            found, value = self._find_in_dict(data, key)
            return value if found else default

        order = str(get("judge_order", "emb_first") or "emb_first").strip().lower()
        emb_on = self._as_bool(get("enable_emb_judge", True), True)
        llm_on = self._as_bool(get("enable_llm_judge", False), False)
        if order == "emb_only":
            chain = ["emb"] if emb_on else []
        elif order == "llm_only":
            chain = ["llm"] if llm_on else []
        elif order == "llm_first":
            chain = (["llm"] if llm_on else []) + (["emb"] if emb_on else [])
        else:
            chain = (["emb"] if emb_on else []) + (["llm"] if llm_on else [])
        fallback = str(get("judge_fallback", "ignore") or "ignore").strip().lower()
        if fallback == "emb" and emb_on and "emb" not in chain:
            chain.append("emb")
        return chain, ("reply" if fallback == "reply" else "ignore")

    def _migrate_config(self) -> None:
        """把旧扁平/旧分板块配置迁移到新的板块结构。"""
        backup = self._load_config_backup()
        changed = False
        for section, keys in CONFIG_SECTIONS.items():
            block = self.config.get(section)
            if not isinstance(block, dict):
                block = {}
                self.config[section] = block
                changed = True
            for key in keys:
                found, value = self._find_in_dict(backup, key)
                if not found:
                    found, value = self._find_in_dict(self.config, key)
                if found:
                    block[key] = value
                    changed = True
                self.config.pop(key, None)

        # 旧版 order 配置 -> decision_chain。
        legacy_keys = ("enable_emb_judge", "enable_llm_judge", "judge_order", "judge_fallback")
        backup_has_chain = self._find_in_dict(backup, "decision_chain")[0]
        backup_has_legacy = any(
            self._find_in_dict(backup, key)[0] for key in legacy_keys
        )
        current_has_chain = self._find_in_dict(self.config, "decision_chain")[0]
        current_has_legacy = any(
            self._find_in_dict(self.config, key)[0] for key in legacy_keys
        )
        if (backup_has_legacy and not backup_has_chain) or (
            not backup_has_legacy
            and not backup_has_chain
            and not current_has_chain
            and current_has_legacy
        ):
            legacy_chain, legacy_fallback = self._derive_legacy_decision(
                backup if backup_has_legacy else self.config
            )
            if legacy_chain:
                decision = self.config.setdefault("decision", {})
                decision["decision_chain"] = legacy_chain
                decision.setdefault("decision_fallback", legacy_fallback)
                changed = True
                logger.info(
                    "[pulse-gate] 旧版判断顺序已迁移为 decision_chain=%s",
                    legacy_chain,
                )

        for key in legacy_keys:
            if key in self.config:
                self.config.pop(key, None)
                changed = True
            for block in list(self.config.values()):
                if isinstance(block, dict) and key in block:
                    block.pop(key, None)
                    changed = True

        if not changed:
            return
        saver = getattr(self.config, "save_config", None)
        saved = True
        if callable(saver):
            try:
                saver()
            except Exception:
                saved = False
                logger.debug("[pulse-gate] 保存分级配置失败", exc_info=True)
        if saved and backup:
            try:
                (self._plugin_data_dir() / CONFIG_BACKUP_NAME).unlink(missing_ok=True)
                logger.info("[pulse-gate] 配置已迁移到新板块")
            except Exception:
                logger.debug("[pulse-gate] 删除配置备份失败", exc_info=True)

    def _cfg(self, key: str, default: Any = None) -> Any:
        try:
            if key in self.config:
                value = self.config.get(key)
            else:
                value = None
                for section in CONFIG_SECTIONS:
                    block = self.config.get(section)
                    if isinstance(block, dict) and key in block:
                        value = block[key]
                        break
        except Exception:
            return default
        return default if value is None else value

    def _cfg_list(self, key: str, default: Any) -> List[str]:
        raw = self._cfg(key, default)
        if isinstance(raw, str) and raw.strip().startswith("["):
            try:
                raw = json.loads(raw)
            except Exception:
                pass
        if isinstance(raw, (list, tuple, set)):
            return [str(item).strip() for item in raw if str(item).strip()]
        text = str(raw or "")
        return [item.strip() for item in re.split(r"[,，\n]", text) if item.strip()]

    def _load_policy(self) -> Dict[str, Any]:
        path_value = str(self._cfg("policy_path", "policy.json") or "policy.json")
        path = Path(path_value)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                logger.info("[pulse-gate] 已加载 policy: %s", path)
                return data
        except Exception as exc:
            logger.warning("[pulse-gate] policy 加载失败 %s: %s", path, exc)
        return DEFAULT_POLICY

    def _session(self, event: AstrMessageEvent) -> SessionState:
        key = event.unified_msg_origin
        if key not in self.sessions:
            self.sessions[key] = SessionState()
        return self.sessions[key]

    def _already_handled(self, event: AstrMessageEvent) -> bool:
        """是否已经被其他插件处理，不再进入心跳/LLM 延迟。"""
        try:
            if event.is_stopped():
                return True
        except Exception:
            pass
        # 插件已经自己发过消息（例如复读插件直接 event.send）
        if getattr(event, "_has_send_oper", False):
            return True
        # 插件明确禁止默认 LLM（例如吃什么插件 should_call_llm(True)）
        if getattr(event, "call_llm", False):
            return True
        # 插件自己发起了 LLM 请求
        try:
            if event.get_extra("provider_request"):
                return True
        except Exception:
            pass
        return False

    def _ignored_platform(self, event: AstrMessageEvent) -> bool:
        """当前平台是否被排除（例如 WebUI 内置 webchat）。"""
        ignored = [item.lower() for item in self._cfg_list("ignore_platforms", "webchat")]
        if not ignored:
            return False
        keys: List[str] = []
        for getter in ("get_platform_name", "get_platform_id"):
            try:
                value = getattr(event, getter)()
            except Exception:
                value = None
            if value:
                keys.append(str(value).strip().lower())
        try:
            meta = getattr(event, "platform_meta", None)
            if meta is not None:
                for attr in ("name", "id"):
                    value = getattr(meta, attr, "")
                    if value:
                        keys.append(str(value).strip().lower())
        except Exception:
            pass
        return any(item in keys for item in ignored)

    def _mode(self, event: AstrMessageEvent) -> str:
        """返回当前会话的工作模式：both / heartbeat / perception / off。"""
        try:
            is_private = event.is_private_chat()
        except Exception:
            is_private = False
        key = "private_mode" if is_private else "group_mode"
        default = "heartbeat" if is_private else "both"
        mode = str(self._cfg(key, default) or default).lower()
        if mode not in ("both", "heartbeat", "perception", "off"):
            mode = default
        return mode

    def _managed(self, event: AstrMessageEvent) -> bool:
        mode = self._mode(event)
        if mode == "off":
            return False
        if event.is_private_chat():
            return True
        whitelist = self._cfg_list("group_whitelist", "")
        if not whitelist:
            return True
        group_id = str(event.get_group_id() or "")
        return group_id in whitelist

    def _is_bot(self, value: Any, self_id: str) -> bool:
        text = str(value or "").strip().lower().lstrip("@")
        if not text:
            return False
        if self_id and text == self_id.lower():
            return True
        return any(name and name in text for name in self.bot_names)

    def _mention_role(self, text: str) -> str:
        lower = text.lower()
        aliases = [name for name in self.bot_names if name]
        if not aliases or not any(alias in lower for alias in aliases):
            return "none"
        escaped = "|".join(
            re.escape(alias) for alias in sorted(aliases, key=len, reverse=True)
        )
        if re.search(rf"@\s*(?:{escaped})", text, re.I):
            return "vocative"
        markers = self.direct_markers or ["你觉得", "在吗", "帮我", "看一下", "解释", "怎么"]
        marker_pattern = "|".join(re.escape(item) for item in markers)
        third = self.third_markers or ["刚才说的", "之前说的", "那个说法", "提过", "说过"]
        third_pattern = "|".join(re.escape(item) for item in third)

        # 第三人称优先：assistant 刚才说的...
        if re.search(
            rf"(?:{escaped})[\s，,。！？!?、：:]*(?:{third_pattern})", text, re.I
        ):
            return "third_person"

        # assistant，你觉得... / assistant 在吗
        if re.search(
            rf"(^|[\s，,。！？!?、：:@])(?:{escaped})(?=[，,：:\s]*(?:{marker_pattern}))",
            text,
            re.I,
        ):
            return "vocative"

        # 只要名字出现在句首/标点后，就视为当面叫 Bot。
        # assistant / assistant? / assistant出来 / assistant 这个报错 / assistant我喜欢你
        # 第三人称（assistant 刚才说的 / assistant 那个说法）已经在上面的 third_person 分支返回。
        if re.search(
            rf"(^|[\s，,。！？!?、：:])@?(?:{escaped})", text, re.I
        ):
            return "vocative"

        if re.search(rf"(问|叫|找)(一下)?\s*(?:{escaped})", text, re.I):
            return "vocative"
        return "mention"

    def _extract(
        self, event: AstrMessageEvent
    ) -> Tuple[str, bool, bool, bool, str]:
        self_id = str(event.get_self_id() or "")
        parts: List[str] = []
        mentions_bot = False
        mentions_other = False
        reply_to_bot = False
        reply_to_other = False
        reply_sender = ""
        try:
            components = event.get_messages() or []
        except Exception:
            components = []
        for component in components:
            if isinstance(component, Plain):
                parts.append(str(component.text or ""))
            elif isinstance(component, At):
                name = str(getattr(component, "name", "") or "")
                qq = str(getattr(component, "qq", "") or "")
                if self._is_bot(qq, self_id) or self._is_bot(name, self_id):
                    mentions_bot = True
                else:
                    mentions_other = True
            elif isinstance(component, Reply):
                sender_id = str(getattr(component, "sender_id", "") or "")
                sender_nickname = str(getattr(component, "sender_nickname", "") or "")
                qq = str(getattr(component, "qq", "") or "")
                reply_sender = sender_nickname or sender_id or qq
                if (
                    self._is_bot(sender_id, self_id)
                    or self._is_bot(sender_nickname, self_id)
                    or self._is_bot(qq, self_id)
                ):
                    reply_to_bot = True
                else:
                    reply_to_other = True
        text = "".join(parts).strip() or str(event.message_str or "").strip()
        if not text and any(isinstance(component, Image) for component in components):
            text = "[图片]"
        return (
            text,
            mentions_bot,
            mentions_other,
            reply_to_bot,
            reply_to_other,
            reply_sender,
        )

    def _drop(self, event: AstrMessageEvent, reason: str) -> None:
        """按 enforce 配置决定是否阻止 AstrBot 默认 LLM 回复。"""
        if bool(self._cfg("enforce", False)):
            logger.debug("[pulse-gate] IGNORE | %s | %s", event.message_str, reason)
            event.stop_event()
        elif bool(self._cfg("debug", False)):
            logger.info(
                "[pulse-gate] SHADOW IGNORE | %s | %s",
                event.message_str,
                reason,
            )

    def _record_user(
        self,
        event: AstrMessageEvent,
        text: str,
        mentions_bot: bool,
        mentions_other: bool,
        reply_to_bot: bool,
        reply_to_other: bool,
        reply_sender: str,
    ) -> Record:
        message_id = str(getattr(event.message_obj, "message_id", "") or "")
        try:
            is_private = bool(event.is_private_chat())
        except Exception:
            is_private = False
        try:
            components = list(event.get_messages() or [])
        except Exception:
            components = []
        record = Record(
            message_id=message_id,
            sender=str(event.get_sender_name() or event.get_sender_id() or "unknown"),
            user_id=str(event.get_sender_id() or ""),
            text=text,
            components=components,
            is_private=is_private,
            mentions_bot=mentions_bot,
            mentions_other=mentions_other,
            reply_to_bot=reply_to_bot,
            reply_to_other=reply_to_other,
            reply_sender=reply_sender,
        )
        state = self._session(event)
        state.message_index += 1
        state.history.append(record)
        state.pending.append(record)
        if message_id:
            state.seen_ids.append(message_id)
        return record

    def _record_self(self, event: AstrMessageEvent) -> None:
        text = str(event.message_str or "").strip()
        if not text:
            return
        state = self._session(event)
        record = Record(
            message_id=str(getattr(event.message_obj, "message_id", "") or ""),
            sender=str(self._cfg("bot_display_name", "assistant")),
            user_id=str(event.get_self_id() or ""),
            text=text,
            is_bot=True,
        )
        state.history.append(record)
        self._track_message(state, record)

    def _infer_target(
        self, record: Record, history: Deque[Record]
    ) -> Tuple[str, str]:
        # 私聊里对话对象天然是 Bot，不需要靠 @ 或称呼判断。
        if record.is_private:
            return "bot", "private_chat"
        if record.reply_to_bot:
            return "bot", "reply_to_bot"
        if record.mentions_bot:
            return "bot", "mentions_bot"
        if record.reply_to_other:
            return record.reply_sender or "other", "reply_to_other"
        if record.mentions_other:
            return "other", "mentions_other"
        if any(word in record.text for word in ("你们", "大家", "各位", "群友")):
            return "group", "group_plural"
        role = self._mention_role(record.text)
        if role == "vocative":
            return "bot", "vocative"
        if role == "third_person":
            return "other", "third_person"
        previous = None
        for item in reversed(history):
            if item.message_id != record.message_id:
                previous = item
                break
        if previous and previous.is_bot and re.search(
            r"(你|您|那你|刚才|上面|这个怎么|你觉得)", record.text
        ):
            return "bot", "recent_bot_reference"
        if previous and not previous.is_bot and re.search(r"(你|您)", record.text):
            return previous.sender, "recent_human_reference"
        return "unknown", "unknown"

    async def _intent(
        self, record: Record, history: Deque[Record]
    ) -> Tuple[bool, str, Dict[str, Tuple[float, str]], float]:
        direct = record.mentions_bot or record.reply_to_bot or self._mention_role(
            record.text
        ) == "vocative"
        # 只 embed 消息正文：前缀会稀释语义，导致分差被压缩。
        text = record.text
        try:
            scores = await self.bge.score_labels(text, self.intent_labels)
            ranked = sorted(scores.items(), key=lambda item: item[1][0], reverse=True)
            best_label, (best_score, _) = ranked[0]
            second_score = ranked[1][1][0]
            margin = best_score - second_score
        except Exception as exc:
            logger.warning("[pulse-gate] BGE 意图失败: %s", exc)
            return (direct, "BGE 不可用，仅显式对话放行", {}, 0.0)

        min_score = float(self._cfg("intent_min_score", 0.45))
        min_margin = float(self._cfg("intent_min_margin", 0.05))
        if direct:
            return True, "显式 @ / 回复 / 当面称呼，直接放行", scores, margin
        if best_score < min_score:
            return False, f"{best_label} 分数 {best_score:.4f} < {min_score:.2f}", scores, margin
        if margin < min_margin:
            return False, f"分差 {margin:.4f} < {min_margin:.2f}", scores, margin
        return best_label == "REPLY", f"{best_label} 分数 {best_score:.4f}", scores, margin

    async def _target(
        self, record: Record, history: Deque[Record]
    ) -> Tuple[bool, str, str, Dict[str, Tuple[float, str]], float]:
        target, kind = self._infer_target(record, history)
        if kind in (
            "bot",
            "private_chat",
            "mentions_bot",
            "reply_to_bot",
            "vocative",
            "recent_bot_reference",
        ):
            return True, target, "目标显式指向 Bot", {}, 0.0
        if kind in (
            "other",
            "reply_to_other",
            "mentions_other",
            "third_person",
            "recent_human_reference",
        ):
            return False, target, "目标显式指向其他群友", {}, 0.0
        if kind == "group":
            return False, target, "群内泛问，不默认算作对 Bot 说", {}, 0.0

        try:
            # 目标层同样只 embed 正文；对谁说话靠称呼、代词和上下文规则判断。
            scores = await self.bge.score_labels(record.text, self.target_labels)
        except Exception as exc:
            logger.warning("[pulse-gate] BGE 目标失败: %s", exc)
            return False, target, "BGE 不可用且目标不明确", {}, 0.0

        # 目标不明确时默认忽略；避免“上下文提过一次 Bot，之后每条都激活”。
        if not bool(self._cfg("allow_ambiguous_target", False)):
            to_bot, _ = scores["TO_BOT"]
            not_to_bot, _ = scores["NOT_TO_BOT"]
            return (
                False,
                target,
                f"目标不明确，按人格规则忽略（BGE {to_bot:.4f}/{not_to_bot:.4f}）",
                scores,
                to_bot - not_to_bot,
            )
        to_bot, _ = scores["TO_BOT"]
        not_to_bot, _ = scores["NOT_TO_BOT"]
        margin = to_bot - not_to_bot
        min_score = float(self._cfg("target_min_score", 0.55))
        min_margin = float(self._cfg("target_min_margin", 0.03))
        if to_bot >= min_score and margin >= min_margin:
            return True, target, f"TO_BOT {to_bot:.4f} margin {margin:+.4f}", scores, margin
        return False, target, f"NOT_TO_BOT {not_to_bot:.4f} margin {margin:+.4f}", scores, margin

    def _gate(self, state: SessionState, record: Record, direct: bool) -> Tuple[bool, str]:
        messages = int(self._cfg("cooldown_messages", 3))
        seconds = float(self._cfg("cooldown_seconds", 0))
        window = float(self._cfg("budget_window_seconds", 600))
        maximum = int(self._cfg("max_replies", 6))
        now = time.time()

        cutoff = now - window
        state.reply_times = [stamp for stamp in state.reply_times if stamp >= cutoff]
        if maximum > 0 and len(state.reply_times) >= maximum:
            return False, f"群回复预算 {maximum} 次 / {window:.0f}s 已用完"

        if state.last_reply_index is not None:
            gap = state.message_index - state.last_reply_index
            if gap <= messages and not direct:
                return False, f"消息冷却中：距上次回复 {gap} 条"
        if seconds > 0 and state.last_reply_at > 0:
            elapsed = now - state.last_reply_at
            if elapsed < seconds:
                return False, f"时间冷却中：距上次回复 {elapsed:.1f}s"

        state.last_reply_index = state.message_index
        state.last_reply_at = now
        if maximum > 0:
            state.reply_times.append(now)
        return True, "通过"

    def _direct_bypass_enabled(self) -> bool:
        return bool(self._cfg("bypass_direct_address", True))

    def _heartbeat_delay(self) -> float:
        try:
            low = float(self._cfg("heartbeat_min_sec", 3.0))
        except (TypeError, ValueError):
            low = 3.0
        try:
            high = float(self._cfg("heartbeat_max_sec", 8.0))
        except (TypeError, ValueError):
            high = 8.0
        low, high = max(0.0, low), max(0.0, high)
        if high < low:
            low, high = high, low
        if high <= 0:
            return 0.0
        return random.uniform(low, high)

    @staticmethod
    def _component_key(item: Any) -> str:
        kind = type(item).__name__
        for attr in ("qq", "name", "file", "url", "path", "id", "message_str"):
            value = getattr(item, attr, None)
            if value:
                return f"{kind}:{value}"
        return f"{kind}:{id(item)}"

    def _rewrite_event(
        self,
        event: AstrMessageEvent,
        merged: str,
        direct: bool,
        quote_id: str = "",
        merged_count: int = 1,
        extra_components: Optional[List[Any]] = None,
    ) -> None:
        """准备重投递事件：不改写文本，只补充更早消息的非文本组件。"""
        try:
            message_obj = getattr(event, "message_obj", None)
            if message_obj is not None and quote_id:
                # 引用回复指向触发本轮对话的那条消息，避免合并后引用错人。
                if bool(self._cfg_bool("quote_trigger_message", True)):
                    try:
                        message_obj.message_id = str(quote_id)
                    except Exception:
                        logger.debug("[pulse-gate] 设置引用消息 id 失败", exc_info=True)

            # 补充更早消息的非文本组件（图片、引用、文件等），不改写文本。
            if (
                message_obj is not None
                and extra_components
                and bool(self._cfg_bool("preserve_merged_components", True))
            ):
                try:
                    current = list(getattr(message_obj, "message", None) or [])
                    has_reply = any(isinstance(item, Reply) for item in current)
                    seen = set()
                    for item in current:
                        seen.add(self._component_key(item))
                    for item in extra_components:
                        if isinstance(item, Plain):
                            continue
                        if isinstance(item, Reply) and has_reply:
                            continue
                        key = self._component_key(item)
                        if key in seen:
                            continue
                        seen.add(key)
                        current.append(item)
                    message_obj.message = current
                except Exception:
                    logger.debug("[pulse-gate] 补充合并组件失败", exc_info=True)

            # 不改写 message_str / message_obj.message，避免破坏 prompt 缓存。
            # 合并内容在 on_llm_request 里作为临时 content part 注入。
            if merged_count > 1 and merged:
                event.set_extra("_heartbeat_merged_text", merged)
            else:
                event.set_extra("_heartbeat_merged_text", "")

            # 清除 stop_event 留下的状态。
            event.continue_event()
            event.is_wake = True
            event.is_at_or_wake_command = True
            event.call_llm = False
            event._has_send_oper = False  # type: ignore[attr-defined]

            # 防止本插件再次拦截合并后的事件。
            event.set_extra("_heartbeat_merge_requeued", True)
            event.set_extra("_heartbeat_direct_bot", direct)
            setattr(event, "_heartbeat_merge_requeued", True)
        except Exception:
            logger.warning("[pulse-gate] 重写合并事件失败", exc_info=True)

    @filter.on_llm_request()
    async def inject_merged_text(self, event: AstrMessageEvent, req: Any):
        """把合并的多条消息作为临时用户内容注入，不改写原事件。"""
        merged = ""
        prior = None
        try:
            merged = str(event.get_extra("_heartbeat_merged_text") or "").strip()
            prior = event.get_extra("_heartbeat_merged_prior_text", None)
        except Exception:
            merged = ""
            prior = None
        try:
            event.set_extra("_heartbeat_merged_text", "")
            event.set_extra("_heartbeat_merged_prior_text", "")
        except Exception:
            pass
        if not merged:
            return

        parts = getattr(req, "extra_user_content_parts", None) or []
        has_group_context = False
        for part in parts:
            if isinstance(part, dict):
                text = part.get("text")
            else:
                text = getattr(part, "text", None)
            if isinstance(text, str) and (
                "--- BEGIN CONTEXT ---" in text
                or "<background_context" in text
            ):
                has_group_context = True
                break
        if has_group_context:
            logger.debug("[pulse-gate] 已有群聊上下文，跳过合并消息注入")
            return

        # 当前消息已经在 req.prompt 中，这里只补充更早的合并消息。
        if prior is not None:
            text_to_inject = str(prior or "").strip()
        else:
            text_to_inject = merged
        if not text_to_inject:
            return
        try:
            from astrbot.core.agent.message import TextPart

            part = TextPart(text=f"[本轮合并消息]\n{text_to_inject}").mark_as_temp()
            req.extra_user_content_parts.append(part)
            logger.debug("[pulse-gate] 已注入合并消息 %d 字", len(text_to_inject))
        except Exception:
            logger.warning("[pulse-gate] 注入合并消息失败", exc_info=True)

    async def _requeue_event(self, event: AstrMessageEvent) -> None:
        """重新投递到 AstrBot 事件队列。"""
        queue = None
        try:
            getter = getattr(self.context, "get_event_queue", None)
            if callable(getter):
                queue = getter()
        except Exception:
            queue = None
        if queue is None:
            event_bus = getattr(self.context, "event_bus", None)
            queue = getattr(event_bus, "event_queue", None)
        if queue is None:
            raise RuntimeError("找不到 AstrBot event_queue，无法重新投递")
        await queue.put(event)

    def _decision_chain(self) -> List[str]:
        raw = self._cfg("decision_chain", ["llm", "emb"])
        if isinstance(raw, str) and raw.strip().startswith("["):
            try:
                raw = json.loads(raw)
            except Exception:
                pass
        if isinstance(raw, (list, tuple, set)):
            items = [str(item).strip().lower() for item in raw if str(item).strip()]
        else:
            items = [
                item.strip().lower()
                for item in re.split(r"[,，\n]", str(raw or ""))
                if item.strip()
            ]
        allowed = ["emb", "llm", "judge"]
        return [item for item in items if item in allowed]

    def _decision_strategy(self) -> str:
        strategy = str(
            self._cfg("decision_strategy", "first_allow") or "first_allow"
        ).strip().lower()
        if strategy not in ("first_allow", "first_veto", "vote"):
            strategy = "first_allow"
        return strategy

    def _decision_fallback(self) -> str:
        fallback = str(
            self._cfg("decision_fallback", "ignore") or "ignore"
        ).strip().lower()
        return "reply" if fallback == "reply" else "ignore"

    async def _judge_persona(
        self,
        event: AstrMessageEvent,
        *,
        enabled: Optional[bool] = None,
        limit: Optional[int] = None,
    ) -> str:
        if enabled is None:
            enabled = self._cfg_bool("llm_judge_persona", True)
        if not enabled:
            return ""
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        now = time.time()
        cached = self._judge_persona_cache.get(umo)
        if cached and now - cached[0] < 300:
            text = cached[1]
        else:
            text = ""
            try:
                pm = getattr(self.context, "persona_manager", None)
                if pm is not None:
                    platform_name = event.get_platform_name()
                    result = await pm.resolve_selected_persona(
                        umo=umo,
                        conversation_persona_id=None,
                        platform_name=platform_name,
                    )
                    persona = (
                        result[1]
                        if isinstance(result, (tuple, list)) and len(result) >= 2
                        else None
                    )
                    if isinstance(persona, dict):
                        text = str(persona.get("prompt") or "").strip()
                    elif persona is not None:
                        text = str(getattr(persona, "prompt", "") or "").strip()
            except Exception:
                logger.debug("[pulse-gate] 读取判断人格失败", exc_info=True)
            self._judge_persona_cache[umo] = (now, text)
        if limit is None:
            limit = max(0, int(self._cfg("llm_judge_persona_max_chars", 1200) or 0))
        if limit and len(text) > limit:
            text = text[:limit]
        return text

    @staticmethod
    def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
        text = str(text or "")
        start = text.find("{")
        while start >= 0:
            try:
                obj, _ = json.JSONDecoder().raw_decode(text[start:])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
            start = text.find("{", start + 1)
        return None

    @staticmethod
    def _parse_judge_probability(text: str) -> Optional[float]:
        text = str(text or "").strip()
        if not text:
            return None
        obj = PerceptionRouterPlugin._extract_json_object(text)
        if isinstance(obj, dict):
            for key in (
                "noul",
                "probability",
                "prob",
                "score",
                "value",
                "reply",
                "decision",
                "allow",
                "should_reply",
            ):
                value = obj.get(key)
                if isinstance(value, bool):
                    return 1.0 if value else 0.0
                if isinstance(value, (int, float)):
                    number = float(value)
                    if 0.0 <= number <= 1.0:
                        return number
        match = re.search(r"(?:0(?:\.\d+)?|1(?:\.0+)?)", text)
        if match:
            try:
                number = float(match.group(0))
                if 0.0 <= number <= 1.0:
                    return number
            except Exception:
                pass
        lowered = text.lower()
        if any(token in lowered for token in ("true", "yes", "allow", "reply", "回复")):
            return 1.0
        if any(token in lowered for token in ("false", "no", "ignore", "reject", "不回复")):
            return 0.0
        return None

    async def _judge_llm(
        self, event: AstrMessageEvent, merged: str, state: SessionState
    ) -> Optional[Tuple[bool, str]]:
        """让 LLM 判断要不要接话、是不是对 Bot 说。失败返回 None。"""
        try:
            provider_id = str(self._cfg("llm_judge_provider", "") or "").strip()
            if not provider_id:
                provider_id = await self.context.get_current_chat_provider_id(
                    event.unified_msg_origin
                )
            count = max(0, int(self._cfg("llm_judge_history_messages", 4) or 4))
            history = list(state.history)[-(count + 1):-1] if count else []
            lines = []
            for item in history[-4:]:
                speaker = "{BOT}" if item.is_bot else item.sender
                text = self._normalize_for_model(item.text)
                lines.append(f"{speaker}: {text}")
            prompt = (
                "最近消息：\n"
                + ("\n".join(lines) if lines else "（无）")
                + f"\n当前消息：\n{self._normalize_for_model(merged)}"
            )
            system = (
                "你是群聊发言判断器。判断 Bot 是否应该回复当前消息，以及当前消息是否在对 Bot 说。"
                "尽量少插话。只输出 JSON："
                '{"reply":0或1,"target":"BOT|OTHER|GROUP","confidence":0到1}'
            )
            persona = await self._judge_persona(event)
            if persona:
                system += f"\n\n# Bot 人格\n{persona}"
            response = await asyncio.wait_for(
                self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=prompt,
                    system_prompt=system,
                ),
                timeout=float(self._cfg("llm_judge_timeout", 15) or 15),
            )
            content = str(getattr(response, "completion_text", "") or "")
            data = self._extract_json_object(content)
            if not isinstance(data, dict):
                raise ValueError("no json")
            reply_raw = data.get("reply", 0)
            if isinstance(reply_raw, bool):
                reply = reply_raw
            elif isinstance(reply_raw, (int, float)):
                reply = bool(int(reply_raw))
            else:
                reply = str(reply_raw).strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "reply",
                    "allow",
                )
            target = str(data.get("target", "OTHER") or "OTHER").upper()
            try:
                confidence = float(data.get("confidence", 0.5))
            except (TypeError, ValueError):
                confidence = 0.5
            threshold = self._cfg_float("llm_judge_threshold", 0.6)
            allow = reply and target != "OTHER" and confidence >= threshold
            logger.info(
                "[pulse-gate] LLM JUDGE | reply=%s target=%s conf=%.2f | %s",
                int(reply), target, confidence,
                merged[:60].replace("\n", " / "),
            )
            if self._cfg_bool("llm_shadow_mode", True):
                return None
            return allow, f"llm reply={int(reply)} target={target} conf={confidence:.2f}"
        except Exception as exc:
            logger.warning("[pulse-gate] LLM 判断失败: %s", exc)
            return None

    def _build_judge_state(
        self,
        state: SessionState,
        records: List[Record],
        merged: str,
    ) -> str:
        count = max(1, int(self._cfg("judge_context_size", 8) or 8))
        context = list(state.history)
        if not context:
            context = list(records)
        else:
            known = {item.message_id for item in context[-max(count, len(records)):]}
            for item in records:
                if item.message_id not in known:
                    context.append(item)
        selected = context[-count:]
        lines: List[str] = []
        for item in selected:
            if item.is_bot:
                speaker = "机器人"
            else:
                speaker = f"{item.sender}({item.user_id})" if item.user_id else item.sender
            tags: List[str] = []
            if item.mentions_bot:
                tags.append("@bot")
            if item.reply_to_bot:
                tags.append("reply_bot")
            tag = f" [{'/'.join(tags)}]" if tags else ""
            text = str(item.text or "").strip()
            if text:
                lines.append(f"{speaker}{tag}: {text}")
        if not lines:
            lines.append(str(merged or "").strip())
        return "\n".join(lines)

    @staticmethod
    def _post_judge_sync(
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout: float,
        proxy: str = "",
    ) -> Dict[str, Any]:
        import urllib.request

        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        if proxy:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": proxy, "https": proxy})
            )
            with opener.open(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    async def _judge_judge(
        self,
        event: AstrMessageEvent,
        state: SessionState,
        records: List[Record],
        merged: str,
    ) -> Optional[Tuple[bool, str]]:
        """外部 Judge（TypeSafe System One / Jev / Felo / OpenAI）判断回复概率。"""
        endpoint = str(self._cfg("judge_endpoint", "") or "").strip()
        api_key = str(self._cfg("judge_api_key", "") or "").strip()
        proxy = str(self._cfg("judge_proxy", "") or "").strip()
        if not endpoint or not api_key:
            if self._cfg_bool("debug", False):
                logger.debug("[pulse-gate] JUDGE 未配置 endpoint/key，跳过")
            return None

        protocol = str(self._cfg("judge_protocol", "auto") or "auto").strip().lower()
        if protocol not in ("auto", "systemone", "felo", "openai"):
            protocol = "auto"
        base = endpoint.rstrip("/")
        if protocol == "auto":
            lowered = base.lower()
            if "felo.ai" in lowered or "felo" in lowered:
                protocol = "felo"
            elif lowered.endswith("/chat/completions"):
                protocol = "openai"
            else:
                protocol = "systemone"
        if protocol == "felo":
            url = base if base.endswith("/decisions") else base + "/decisions"
        elif protocol == "openai":
            url = (
                base
                if base.endswith("/chat/completions")
                else base + "/chat/completions"
            )
        else:
            url = base if base.endswith("/systemone") else base + "/systemone"

        model = str(self._cfg("judge_model", "jev-latest") or "jev-latest").strip()
        threshold = self._cfg_float("judge_threshold", 0.6)
        timeout = max(1.0, self._cfg_float("judge_timeout", 8.0))

        target = ""
        if records:
            latest = records[-1]
            target, kind = self._infer_target(latest, state.history)
            if kind in (
                "other",
                "reply_to_other",
                "mentions_other",
                "third_person",
                "recent_human_reference",
            ):
                return False, f"judge target: {target} ({kind})"

        state_text = self._build_judge_state(state, records, merged)
        instructions = (
            "阅读以上对话记录，判断机器人现在是否应该主动回复最后一条消息。"
            "如果消息是在问机器人问题、寻求帮助、@机器人、引用机器人、或明确需要机器人参与，则应该回复；"
            "如果只是群友之间闲聊、复读、表情、与他人对话，则不应该回复。"
            "只输出一个 0 到 1 之间的小数，表示应该回复的概率。"
        )
        persona = await self._judge_persona(
            event,
            enabled=self._cfg_bool("judge_persona", True),
            limit=max(0, int(self._cfg("judge_persona_max_chars", 1200) or 0)),
        )
        if persona:
            instructions = (
                "机器人当前扮演的角色设定如下：\n"
                f"--- 角色设定开始 ---\n{persona}\n--- 角色设定结束 ---\n\n"
                f"{instructions}\n请结合这个角色的性格、说话风格和互动习惯来判断。"
            )

        cache_key = hashlib.sha1(
            f"{protocol}|{url}|{model}|{state_text}|{instructions}".encode("utf-8")
        ).hexdigest()
        now = time.time()
        ttl = max(0, int(self._cfg("judge_cache_ttl", 60) or 0))
        cached = self._external_judge_cache.get(cache_key)
        if cached and ttl > 0 and now - cached[0] <= ttl:
            prob, latency_ms = cached[1], cached[2]
            cached_hit = True
        else:
            cached_hit = False
            if protocol == "openai":
                system_prompt = (
                    f"{instructions}\n只输出一个 0 到 1 之间的小数，不要输出其他内容。"
                )
                payload = {
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 32,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": state_text},
                    ],
                }
            else:
                question: Dict[str, Any] = {
                    "type": "noul",
                    "instructions": instructions,
                }
                if protocol == "felo":
                    question["criteria"] = {
                        "true": "应该回复",
                        "false": "不应该回复",
                    }
                payload = {
                    "model": model,
                    "state": state_text,
                    "questions": {"should_reply": question},
                }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "astrbot-pulse-gate/1.7",
            }
            started = time.perf_counter()
            try:
                try:
                    import aiohttp

                    async with aiohttp.ClientSession(
                        timeout=aiohttp.ClientTimeout(total=timeout)
                    ) as session:
                        async with session.post(
                            url,
                            headers=headers,
                            json=payload,
                            proxy=proxy or None,
                        ) as response:
                            if response.status != 200:
                                raise ValueError(f"JUDGE HTTP {response.status}")
                            data = await response.json()
                except ImportError:
                    data = await asyncio.to_thread(
                        self._post_judge_sync, url, headers, payload, timeout, proxy
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[pulse-gate] JUDGE 判断失败: %s", exc)
                return None
            latency_ms = int((time.perf_counter() - started) * 1000)
            if protocol == "openai":
                choices = data.get("choices") if isinstance(data, dict) else None
                content = ""
                if isinstance(choices, list) and choices:
                    message = choices[0].get("message") if isinstance(choices[0], dict) else None
                    if isinstance(message, dict):
                        content = str(message.get("content") or "")
                prob = self._parse_judge_probability(content)
            else:
                answers = data.get("answers") if isinstance(data, dict) else None
                answer = answers.get("should_reply") if isinstance(answers, dict) else None
                raw = answer.get("noul") if isinstance(answer, dict) else None
                if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    prob = (
                        self._parse_judge_probability(
                            json.dumps(answer, ensure_ascii=False)
                        )
                        if isinstance(answer, dict)
                        else None
                    )
                else:
                    prob = float(raw)
            if prob is None:
                logger.warning("[pulse-gate] JUDGE 响应无法解析概率")
                return None
            if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
                logger.warning("[pulse-gate] JUDGE 概率超出范围: %r", prob)
                return None
            self._external_judge_cache[cache_key] = (now, prob, latency_ms)
            if len(self._external_judge_cache) > 512:
                cutoff = now - max(ttl, 60) * 4
                self._external_judge_cache = {
                    key: value
                    for key, value in self._external_judge_cache.items()
                    if value[0] >= cutoff
                }

        allow = prob >= threshold
        shadow = self._cfg_bool("judge_shadow_mode", True)
        logger.info(
            "[pulse-gate] JUDGE | %s prob=%.3f threshold=%.2f target=%s latency=%dms%s%s | %s",
            protocol,
            prob,
            threshold,
            target or "?",
            latency_ms,
            " cache" if cached_hit else "",
            " shadow" if shadow else "",
            merged[:60].replace("\n", " / "),
        )
        if shadow:
            return None
        return allow, f"judge[{protocol}] prob={prob:.3f} threshold={threshold:.2f}"

    async def _evaluate_merged(
        self,
        event: AstrMessageEvent,
        state: SessionState,
        records: List[Record],
        merged: str,
        direct: bool,
    ) -> Tuple[bool, str]:
        """按 decision_chain 顺序组合 emb / llm / judge 三个判断模型。"""
        if direct and self._direct_bypass_enabled():
            return True, "直接 @ / 引用回复 Bot，绕过判断"

        chain = self._decision_chain()
        strategy = self._decision_strategy()
        fallback = self._decision_fallback()
        if not chain:
            return self._fallback_decision(fallback, state, records, direct)

        results: List[Tuple[str, bool, str]] = []
        for name in chain:
            try:
                result = await self._run_decision_backend(
                    name, event, state, records, merged, direct
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[pulse-gate] %s 判断异常: %s", name, exc)
                result = None
            if result is None:
                continue
            allow, reason = result
            results.append((name, allow, reason))
            if strategy == "first_allow" and allow:
                return self._finish_allow(state, records, direct, name, reason)
            if strategy == "first_veto" and not allow:
                return False, f"{name}: {reason}"

        if not results:
            return self._fallback_decision(fallback, state, records, direct)

        if strategy == "first_allow":
            name, _, reason = results[-1]
            return False, f"全部拒绝 | {name}: {reason}"

        if strategy == "first_veto":
            name, _, reason = results[-1]
            return self._finish_allow(
                state, records, direct, name, f"全部允许 | {reason}"
            )

        allow_votes = sum(1 for _, allow, _ in results if allow)
        reject_votes = len(results) - allow_votes
        summary = " | ".join(
            f"{name}:{'Y' if allow else 'N'}" for name, allow, _ in results
        )
        if allow_votes == reject_votes:
            return self._fallback_decision(fallback, state, records, direct)
        if allow_votes > reject_votes:
            return self._finish_allow(state, records, direct, "vote", summary)
        return False, f"vote 多数拒绝 | {summary}"

    def _finish_allow(
        self,
        state: SessionState,
        records: List[Record],
        direct: bool,
        source: str,
        reason: str,
    ) -> Tuple[bool, str]:
        gate_ok, gate_reason = self._gate(state, records[-1], direct)
        if not gate_ok:
            return False, f"gate: {gate_reason}"
        return True, f"{source}: {reason}"

    def _fallback_decision(
        self,
        fallback: str,
        state: SessionState,
        records: List[Record],
        direct: bool,
    ) -> Tuple[bool, str]:
        if fallback == "reply":
            return self._finish_allow(
                state, records, direct, "fallback", "decision fallback=reply"
            )
        return False, "decision fallback=ignore"

    async def _run_decision_backend(
        self,
        name: str,
        event: AstrMessageEvent,
        state: SessionState,
        records: List[Record],
        merged: str,
        direct: bool,
    ) -> Optional[Tuple[bool, str]]:
        if name == "emb":
            return await self._evaluate_emb(state, records, merged, direct)
        if name == "llm":
            return await self._judge_llm(event, merged, state)
        if name == "judge":
            return await self._judge_judge(event, state, records, merged)
        logger.warning("[pulse-gate] 未知决策模型: %s", name)
        return None

    async def _evaluate_emb(
        self,
        state: SessionState,
        records: List[Record],
        merged: str,
        direct: bool,
    ) -> Tuple[bool, str]:
        """原有的 embedding / BGE 判断路径。"""
        if direct and self._direct_bypass_enabled():
            return True, "直接 @ / 引用回复 Bot，绕过 BGE"

        latest = records[-1]
        synthetic = Record(
            message_id=latest.message_id,
            sender=latest.sender,
            user_id=latest.user_id,
            text=merged,
            is_private=latest.is_private,
            mentions_bot=direct,
            mentions_other=any(item.mentions_other for item in records),
            reply_to_bot=direct,
        )

        if self.model is not None and self._cfg_bool("use_model", True):
            try:
                model_text = self._normalize_for_model(merged)
                context = self._model_context(state, latest)
                embedding = (await self.bge.embed_async([model_text]))[0]
                prediction = self.model.predict(embedding, model_text, context)
                bot_prob = prediction.target_probs.get("BOT", 0.0)
                logger.info(
                    "[pulse-gate] MODEL | %s | reply=%.3f target=%s BOT=%.3f",
                    merged[:80].replace("\n", " / "),
                    prediction.reply_prob,
                    prediction.target_class,
                    bot_prob,
                )
                if not self._cfg_bool("shadow_mode", True):
                    reply_threshold = self._cfg_float("reply_threshold", 0.5)
                    target_threshold = self._cfg_float("target_threshold", 0.4)
                    if prediction.reply_prob < reply_threshold:
                        return False, (
                            f"model reply {prediction.reply_prob:.3f} "
                            f"< {reply_threshold:.2f}"
                        )
                    if bot_prob < target_threshold:
                        return False, (
                            f"model target {prediction.target_class} "
                            f"BOT={bot_prob:.3f} < {target_threshold:.2f}"
                        )
                    return True, (
                        f"model reply={prediction.reply_prob:.3f} "
                        f"target=BOT({bot_prob:.3f})"
                    )
            except Exception as exc:
                logger.warning("[pulse-gate] 模型判断失败，回退 BGE: %s", exc)

        intent_ok, intent_reason, _, _ = await self._intent(synthetic, state.history)
        if not intent_ok:
            return False, f"intent: {intent_reason}"

        target_ok, target, target_reason, _, _ = await self._target(
            synthetic, state.history
        )
        if not target_ok:
            return False, f"target: {target} | {target_reason}"

        return True, f"intent/target 通过 | target={target}"

    async def _perceive_now(
        self,
        event: AstrMessageEvent,
        state: SessionState,
        record: Record,
        direct: bool,
    ) -> None:
        """perception 模式：不延迟，立即做一次 BGE 判断。"""
        allow, reason = await self._evaluate_merged(
            event, state, [record], record.text, direct
        )
        self._record_review(
            state, event.unified_msg_origin, record.text, allow, reason
        )
        state.pending.clear()
        if allow:
            if bool(self._cfg("enforce", False)):
                event.is_wake = True
                event.is_at_or_wake_command = True
            if bool(self._cfg("debug", False)):
                logger.info("[pulse-gate] PERCEPTION REPLY | %s | %s", record.text, reason)
        else:
            if bool(self._cfg("enforce", False)):
                event.stop_event()
            logger.info("[pulse-gate] PERCEPTION IGNORE | %s | %s", record.text, reason)

    async def _heartbeat_wake(
        self,
        umo: str,
        state: SessionState,
        generation: int,
        delay: float,
    ) -> None:
        """等待随机心跳时间，合并消息并决定是否重新唤醒 LLM。"""
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        event = None
        records: List[Record] = []
        direct = False
        merged = ""
        mode = "both"
        try:
            async with state.lock:
                if state.merge_generation != generation:
                    return
                if not state.pending or state.latest_event is None:
                    return
                event = state.latest_event
                records = list(state.pending)
                direct = state.merge_direct
                mode = state.merge_mode
                quote_id = state.merge_quote_id
                state.pending.clear()
                state.latest_event = None
                state.merge_timer = None
                state.merge_direct = False
                state.merge_quote_id = ""

            separator = str(self._cfg("merge_separator", "\n"))
            merged = separator.join(
                f"{item.sender}: {item.text}" for item in records
            ).strip()
            if not merged or event is None:
                return

            if mode == "heartbeat":
                allow, reason = True, "heartbeat 模式，不做 BGE 判断"
            else:
                allow, reason = await self._evaluate_merged(
                    event, state, records, merged, direct
                )
            self._record_review(state, umo, merged, allow, reason)
            if not allow and bool(self._cfg("enforce", False)):
                logger.info(
                    "[pulse-gate] HEARTBEAT IGNORE | %s | %s", merged, reason
                )
                return

            extra_components: List[Any] = []
            for item in records[:-1]:
                for component in item.components:
                    if not isinstance(component, Plain):
                        extra_components.append(component)
            self._rewrite_event(
                event, merged, direct, quote_id, len(records), extra_components
            )
            prior = ""
            if len(records) > 1:
                prior = separator.join(
                    f"{item.sender}: {item.text}" for item in records[:-1]
                ).strip()
            try:
                event.set_extra("_heartbeat_merged_prior_text", prior)
            except Exception:
                logger.debug("[pulse-gate] 设置合并前置消息失败", exc_info=True)
            await self._requeue_event(event)
            logger.info(
                "[pulse-gate] HEARTBEAT REPLY | %d 条消息 | %s | %s",
                len(records),
                reason,
                merged[:120].replace("\n", " / "),
            )
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("[pulse-gate] 心跳合并失败 | umo=%s", umo)

    # 放在最后执行：先让命令/功能插件处理，只有没人处理的消息才进入心跳+BGE。
    @filter.event_message_type(filter.EventMessageType.ALL, priority=-100)
    async def on_message(self, event: AstrMessageEvent):
        if not bool(self._cfg("enabled", True)):
            return

        # 指定平台（默认 webchat）完全交给 AstrBot 默认逻辑。
        if self._ignored_platform(event):
            return

        # 其他插件已经处理过（命令、吃什么、复读等），立即放行。
        if self._already_handled(event):
            return

        # 合并后的重投递事件：直接放行，避免再次拦截。
        try:
            if getattr(event, "_heartbeat_merge_requeued", False) or event.get_extra(
                "_heartbeat_merge_requeued", False
            ):
                return
        except Exception:
            pass

        try:
            if event.is_stopped():
                return
        except Exception:
            pass

        self_id = str(event.get_self_id() or "")
        sender_id = str(event.get_sender_id() or "")
        if self_id and sender_id == self_id:
            self._record_self(event)
            return

        (
            text,
            mentions_bot,
            mentions_other,
            reply_to_bot,
            reply_to_other,
            reply_sender,
        ) = self._extract(event)
        if not text:
            return

        if bool(self._cfg("ignore_commands", True)) and text.startswith(("/", "!")):
            return

        if not self._managed(event):
            return

        mode = self._mode(event)
        if mode == "off":
            return

        state = self._session(event)
        message_id = str(getattr(event.message_obj, "message_id", "") or "")
        if message_id and message_id in state.seen_ids:
            event.stop_event()
            return

        record = self._record_user(
            event,
            text,
            mentions_bot,
            mentions_other,
            reply_to_bot,
            reply_to_other,
            reply_sender,
        )
        self._track_message(state, record)
        direct = (
            mentions_bot
            or reply_to_bot
            or self._mention_role(text) == "vocative"
        )
        state.latest_event = event
        state.merge_direct = state.merge_direct or direct
        message_id = str(getattr(event.message_obj, "message_id", "") or "")
        if not state.merge_quote_id and message_id:
            state.merge_quote_id = message_id
        if direct and message_id and bool(self._cfg_bool("quote_trigger_message", True)):
            # 直接叫 Bot 的那条优先作为引用目标
            state.merge_quote_id = message_id

        if mode == "perception":
            await self._perceive_now(event, state, record, direct)
            return

        state.merge_mode = mode

        try:
            max_messages = int(self._cfg("max_buffer_messages", 20))
        except (TypeError, ValueError):
            max_messages = 20
        if max_messages > 0 and len(state.pending) > max_messages:
            state.pending = state.pending[-max_messages:]

        if state.merge_timer and not state.merge_timer.done():
            state.merge_timer.cancel()

        state.merge_generation += 1
        generation = state.merge_generation
        delay = self._heartbeat_delay()
        state.merge_timer = asyncio.create_task(
            self._heartbeat_wake(event.unified_msg_origin, state, generation, delay)
        )

        # 立即拦截，防止默认 LLM 秒回。
        event.stop_event()
        if bool(self._cfg("debug", False)):
            logger.info(
                "[pulse-gate] HEARTBEAT BUFFER | delay=%.2fs | buffer=%d | %s",
                delay,
                len(state.pending),
                text,
            )

    @filter.command("pulse_judge", alias={"judge测试"})
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def pulse_judge_test(self, event: AstrMessageEvent, text: str = ""):
        """用当前 judge 配置判定一段文本，便于验证端点 / Key / 代理。"""
        content = (text or "").strip()
        if not content:
            yield event.plain_result("用法：/pulse_judge <要判断的文本>")
            return
        try:
            is_private = bool(event.is_private_chat())
        except Exception:
            is_private = False
        record = Record(
            message_id=f"pulse-judge-{int(time.time() * 1000)}",
            sender=str(event.get_sender_name() or event.get_sender_id() or "unknown"),
            user_id=str(event.get_sender_id() or ""),
            text=content,
            is_private=is_private,
        )
        state = self._session(event)
        result = await self._judge_judge(event, state, [record], content)
        if result is None:
            yield event.plain_result(
                "judge: 无结果（未配置 / 影子模式 / 请求失败，详见日志）"
            )
            return
        allow, reason = result
        yield event.plain_result(
            f"judge: {'REPLY' if allow else 'IGNORE'} | {reason}"
        )

    @filter.command("pulse", alias={"心跳感知", "nodebot"})
    async def nodebot_status(self, event: AstrMessageEvent):
        judge_state = "on" if str(self._cfg("judge_api_key", "") or "").strip() else "off"
        yield event.plain_result(
            "pulse gate\n"
            f"enabled={self._cfg('enabled', True)} enforce={self._cfg('enforce', False)}\n"
            f"decision={self._decision_chain()} strategy={self._decision_strategy()}\n"
            f"judge={judge_state} model={self._cfg('judge_model', 'jev-latest')} "
            f"shadow={self._cfg_bool('judge_shadow_mode', True)}\n"
            f"bge={self.bge.endpoint}\n"
            f"policy={self._cfg('policy_path', 'policy.json')}\n"
            f"sessions={len(self.sessions)}"
        )
