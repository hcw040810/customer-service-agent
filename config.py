"""配置文件 — 统一管理所有 Agent 参数、LLM 配置、知识库路径。"""

import os
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class LLMConfig:
    """LLM 调用配置，兼容所有 OpenAI 兼容接口（DeepSeek / Qwen / GPT / Claude API 等）。"""
    api_key: str = os.getenv("OPENAI_API_KEY", "sk-your-api-key")
    base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    temperature: float = 0.3
    max_tokens: int = 2048

@dataclass
class AgentConfig:
    """多 Agent 行为开关和阈值。"""
    # 意图识别
    intent_model: str = "gpt-4o-mini"
    # 检索 top-K
    retrieval_top_k: int = 5
    retrieval_score_threshold: float = 0.25
    # 诊断最大追问轮数
    diagnosis_max_rounds: int = 3
    # 回答最大长度
    response_max_tokens: int = 1024
    # 升级阈值（置信度低于此值自动升级）
    escalation_confidence_threshold: float = 0.6

@dataclass
class KnowledgeBaseConfig:
    """知识库路径和嵌入模型配置。"""
    faq_path: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(__file__), "knowledge_base", "data", "faq.json"))
    tickets_path: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(__file__), "knowledge_base", "data", "tickets.json"))
    persist_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(__file__), "knowledge_base", "chroma_db"))
    embedding_model: str = "all-MiniLM-L6-v2"  # 默认轻量模型，中文场景建议改为 paraphrase-multilingual-MiniLM-L12-v2

# 意图分类标签
INTENT_LABELS = [
    "technical_issue",       # 技术故障 / BUG
    "billing_inquiry",       # 账单 / 费用咨询
    "account_management",    # 账户管理（密码、权限）
    "product_inquiry",       # 产品功能咨询
    "complaint",             # 投诉
    "refund_request",        # 退款申请
    "general_question",      # 一般性问题
    "urgent",                # 紧急问题（系统宕机等）
]

# 升级触发关键词（强信号直接升级）
ESCALATION_KEYWORDS = [
    "投诉", "退款", "赔偿", "律师", "起诉", "315",
    "宕机", "数据丢失", "安全漏洞", "隐私泄露",
    "CEO", "总裁", "媒体", "曝光", "12315",
]
