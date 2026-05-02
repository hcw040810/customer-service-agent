# 客服知识库 / 工单分流 Agent 系统

多 Agent 协作的智能客服系统，覆盖 **意图识别 → 知识库检索 → 诊断追问 → 回答生成 → 升级判断** 完整闭环。

## 架构

```
用户消息
  → Intent Agent (8分类 + 情绪 + 紧急度)
  → Retrieval Agent (ChromaDB 语义搜索 + 关键词兜底)
  → Diagnosis Agent (最多3轮追问, 缩小问题范围)
  → Response Agent (共情 → 步骤 → 时效 → 备选方案)
  → Escalation Agent (L1/L2/L3 三级升级 + 坐席摘要)
```

## 快速开始

```bash
pip install -r requirements.txt

# 交互模式
python main.py --api-key sk-xxx --base-url https://api.deepseek.com/v1 --model deepseek-chat

# 单次查询
python main.py --api-key sk-xxx -q "API 返回 429 错误怎么办"

# 索引知识库
python main.py --api-key sk-xxx --index
```

## 配置

编辑 `config.py` 或通过命令行参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--api-key` | LLM API Key | `$OPENAI_API_KEY` |
| `--base-url` | API 地址 | `https://api.openai.com/v1` |
| `--model` | 模型名称 | `gpt-4o-mini` |

兼容所有 OpenAI 接口协议的模型（DeepSeek / Qwen / GPT / Claude API）。

## 知识库

- `knowledge_base/data/faq.json` — FAQ 数据，按格式扩充
- `knowledge_base/data/tickets.json` — 历史工单及解决方案

首次运行自动索引至 ChromaDB。
