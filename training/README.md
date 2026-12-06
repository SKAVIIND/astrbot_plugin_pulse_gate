# 训练数据与模型

这里放意图模型的导出、打标和训练脚本。原始聊天数据不提交。

## 流程

```text
export_logs.py   从 AstrBot 日志导出群消息
label.py         用教师模型打 0-1 接话概率和 target
train.py         用 BGE embedding + 手工特征训练逻辑回归
```

## 环境变量

```text
BGE_URL       默认 http://127.0.0.1:8000/v1/embeddings
TEACHER_URL   默认 http://127.0.0.1:8787/v1/chat/completions
TEACHER_MODEL 默认 Chat
```

## 训练

```bash
python training/train.py training/data.jsonl training/model.json
```

模型输出连续概率：

```json
{"reply_prob": 0.696, "target": "GROUP", "target_probs": {"GROUP": 0.935}}
```

运行时由 `reply_threshold` 和 `target_threshold` 控制，阈值可以随时调整。

## 当前基线

- 930 条群消息，教师模型软标签
- intent AUC ≈ 0.70
- target BOT AUC ≈ 0.70
- 默认 `shadow_mode=true`，只记录概率，不拦截

数据量还小，建议先跑影子模式收集更多样本，再定期重训。
