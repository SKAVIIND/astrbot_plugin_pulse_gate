# 心跳感知（Pulse Gate）

`Pulse Gate` = 心跳（pulse）+ 闸门（gate）。

它只负责两件事：判断这条消息该不该接，以及接的时候先停顿多久。

它只负责判断：

- 这条消息要不要回复（REPLY / IGNORE）
- 当前是不是在对 Bot 说（目标对象）
- 消息积累过程中要不要冷却/限流

回复生成、人格、模型 Provider、平台适配全部继续使用 AstrBot 自己的能力。

## 工作方式

```text
AstrBot 收到消息
  → 加入本会话合并 buffer
  → 随机 3-8 秒心跳
  → 新消息取消旧倒计时并重新计时
  → 倒计时结束，合并文本
  → BGE 两层判断
      ├─ IGNORE → 不重新入队，保持 stop
      └─ REPLY  → 重写 event 并重新入队一次
                  → AstrBot 正常走 persona + LLM + NapCat 回复
```

所以只要 AstrBot 的平台适配器（如 aiocqhttp）已经接入，不需要额外配置。

## 和其他插件的关系

本插件最后执行（`priority=-100`），先让命令和功能插件处理消息：

- 命令插件（`/吃什么` 等）
- 关键词/氛围插件（吃什么、复读、点歌等）
- 任何已经 `stop_event()`、已经 `event.send()`、已经设置 `call_llm=True`
  或已经发起自己的 LLM 请求的插件

只有“没有任何插件处理”的普通消息才会进入心跳合并和 BGE 判断，因此
不会再把需要立即响应的功能延迟 3-8 秒。

## 配置

AstrBot WebUI → 插件 → 心跳感知。

关键配置：

- `enforce`：是否真的阻止 IGNORE 消息。建议先关闭观察，确认后再打开。
- `group_whitelist`：只管理指定群，留空为所有群。
- `ignore_platforms`：不接管的平台，默认 `webchat`（AstrBot WebUI 内置聊天），这些平台完全交给 AstrBot 默认逻辑。
- `group_mode`：群聊模式 `both / heartbeat / perception / off`。
- `private_mode`：私聊模式 `both / heartbeat / perception / off`，默认 `heartbeat`。
- `embedding_provider_id`：AstrBot 原生 Embedding Provider 下拉；留空使用第一个可用 provider。
- `policy_path`：判断策略 JSON，默认 `policy.json`。
- `heartbeat_min_sec` / `heartbeat_max_sec`：随机心跳延迟，默认 3-8 秒。
- `merge_separator`：合并消息分隔符。
- `max_buffer_messages`：单次最多合并消息数。
- `cooldown_messages` / `cooldown_seconds`：回复后的冷却。
- `budget_window_seconds` / `max_replies`：每群回复预算。
- `bot_names`：Bot 的别名，用于 @、当面称呼、第三人称提及识别。
- `allow_ambiguous_target`：默认关闭。目标不明确时直接忽略，避免“历史里提过一次 Bot，之后每条都激活”。
- `bypass_direct_address`：默认开启。直接 `@bot`、引用回复 Bot 绕过 BGE、冷却和预算，但仍然参与心跳合并。

## 关于上下文重复激活

现在感知判断和心跳合并都在这个插件内：

```text
收到消息
  → 加入合并 buffer
  → 随机 3-8 秒倒计时
  → 新消息取消旧倒计时并重新计时
  → 倒计时结束，合并成一段文本
  → 做一次 BGE 两层判断
      ├─ IGNORE → 不回复
      └─ REPLY  → 重写 event 并重新入队一次
```

第一层意图判断只看**当前消息/合并后的当前消息**，不把历史整段拼给 BGE。

第二层目标判断：
- 显式 @ / 引用回复 / 当面称呼 / 近期 Bot 发言回指 → 放行
- @ 其他人 / 引用回复其他人 → 视为对别人说话
- 群内泛问 / 第三人称提及 / 目标不明确 → 默认忽略
- 只有开启 `allow_ambiguous_target` 时，目标不明确才交给 BGE 决定

这样上下文里曾经出现过 `@bot`，不会导致后面的普通消息反复激活。

## 群聊 / 私聊模式

两个能力可以在不同场景自由组合：

| 模式 | 心跳延迟合并 | BGE 意图/目标判断 |
|---|---|---|
| `both` | ✅ | ✅ |
| `heartbeat` | ✅ | ❌ |
| `perception` | ❌ | ✅ |
| `off` | ❌ | ❌ |

默认：

```text
群聊 group_mode = both
私聊 private_mode = heartbeat
```

私聊里对话对象天然是 Bot，所以不会因为没有 @ 被目标层忽略。

如果想让私聊也做 BGE 意图判断，把 `private_mode` 改成 `both`；如果私聊要完全交给 AstrBot 默认逻辑，改成 `off`。

## 和其他发言判断插件

如果同时安装了其他“要不要回复”的判断插件，建议只让其中一个处于强制模式，否则可能互相干扰。

推荐先用 `enforce=false` 观察日志，确认判断结果后再打开。

## 命令

```text
/pulse
/心跳感知
/nodebot   # 兼容旧命令
```

查看插件状态、embedding provider、策略文件和会话数。

## 意图模型

插件支持一个轻量模型：`embedding + 手工特征 + 逻辑回归`，输出连续概率而不是二极管。

```json
{"reply": 0.696, "target": "GROUP", "bot": 0.065}
```

相关配置：

```json
"use_model": true,
"shadow_mode": true,
"model_path": "training/model.json",
"reply_threshold": 0.5,
"target_threshold": 0.4
```

- `shadow_mode=true`：只记录概率，不真正拦截，用于观察和收集样本
- `reply_threshold`：接话概率阈值，越高越少说话
- `target_threshold`：目标为 Bot 的概率阈值

训练脚本和模型说明见 `training/README.md`。

## Provider 与人工检查

- `llm_judge_provider`：AstrBot 原生 Provider 下拉（留空用当前会话）
- `embedding_provider_id`：AstrBot 原生 Embedding Provider 下拉（留空用第一个可用 provider）
- `llm_judge_history_messages`：LLM 判断带多少条上下文
- `llm_judge_persona`：判断请求是否追注当前人格
- `llm_judge_persona_max_chars`：追注人格字数上限

人工检查日志写入：

```text
data/plugin_data/astrbot_plugin_pulse_gate/review.jsonl
```

每条记录包含：

```text
决策（REPLY/IGNORE）、原因、合并文本
前后各 review_window 条消息
```

`review_window=5`、`review_flush_seconds=600` 可调。

## 配置分组

配置页现在分为：

```text
基础与范围 / 感知 / 心跳与回复 / 判断顺序 / 向量判断 / LLM 判断 / 调试与人工检查
```

`embedding_provider_id` 的下拉选项由插件加载时自动写入 schema；如果页面还是输入框，刷新一次配置页。

## 判断优先级

支持两种判断器，可单独开关、设置优先级和回退：

```json
"enable_emb_judge": true,
"enable_llm_judge": false,
"judge_order": "emb_first",
"judge_fallback": "emb",
"llm_judge_provider": "",
"llm_judge_threshold": 0.6,
"llm_judge_timeout": 15,
"llm_shadow_mode": true
```

| 模式 | 行为 |
|---|---|
| `emb_only` | 只用 embedding/BGE |
| `emb_first` | 向量优先；向量拒绝时再问 LLM |
| `llm_first` | LLM 优先；失败或拒绝时回退 |
| `llm_only` | 只用 LLM |

`judge_fallback`：

- `emb`：回退向量判断
- `ignore`：直接不回复
- `reply`：直接放行

`llm_shadow_mode=true` 时只记录 LLM 判断，不实际生效，适合先观察成本和准确率。

## 合并消息的注入方式

防抖合并后**不改写** `event.message_str` 和 `message_obj.message`，避免破坏 prompt 缓存。

- 原事件保持原样
- 合并文本存在 `event.extra`
- `on_llm_request` 时用 `TextPart(...).mark_as_temp()` 追加到 `req.extra_user_content_parts`
- 只对多条消息的批次注入；单条消息不重复注入
- 引用回复仍然指向触发消息
- 更早消息的非文本组件（Image / Reply / At / File 等）会追加到重投递事件，
  文本仍然不改写；最新消息已有 Reply 时不会重复追加

## 引用回复

合并多条消息后，插件会把 `message_obj.message_id` 改成**触发本轮对话的那条消息**：

- 有人直接叫 Bot / @ Bot → 引用那条
- 没有人直接叫 Bot → 引用批次里的第一条

AstrBot 的 `platform_settings.reply_with_quote` 会用它生成引用，所以工具调用后的最终回复也会引用正确的人，不会指到合并批次的最后一条。

配置 `quote_trigger_message=false` 可关闭。

## 策略文件

`policy.json` 由教师模型生成，包含：

- intent.reply_templates
- intent.ignore_templates
- target.to_bot_templates
- target.not_to_bot_templates
- third_person_markers
- direct_address_markers

替换人格时，生成新的 policy 后覆盖这个文件，重启插件/ AstrBot。
