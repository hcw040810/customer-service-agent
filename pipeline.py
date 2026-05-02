"""Agent 流水线编排器 — 串联 5 个 Agent，处理消息并路由。"""

from dataclasses import dataclass, field
from typing import Any
from config import LLMConfig, AgentConfig, KnowledgeBaseConfig
from utils.llm import LLMClient
from knowledge_base.store import KnowledgeStore
from agents.intent_agent import IntentAgent
from agents.retrieval_agent import RetrievalAgent
from agents.diagnosis_agent import DiagnosisAgent
from agents.response_agent import ResponseAgent
from agents.escalation_agent import EscalationAgent

@dataclass
class PipelineResult:
    """一次完整的流水线处理结果。"""
    message: str
    intent: dict = field(default_factory=dict)
    retrieval: dict = field(default_factory=dict)
    diagnosis: dict = field(default_factory=dict)
    response: dict = field(default_factory=dict)
    escalation: dict = field(default_factory=dict)
    # 流程控制
    needs_follow_up: bool = False
    follow_up_questions: list = field(default_factory=list)
    is_complete: bool = False
    route: str = ""  # "auto_reply" | "follow_up" | "escalate"
    summary: str = ""

class CustomerServicePipeline:
    """客服工单分流主流水线。

    流程:
    1. 意图识别 → 2. 知识库检索 → 3. 诊断分析 → 4. 生成回复 → 5. 升级判断
    """

    def __init__(self, llm_config: LLMConfig = None, agent_config: AgentConfig = None, kb_config: KnowledgeBaseConfig = None):
        self.llm_config = llm_config or LLMConfig()
        self.agent_config = agent_config or AgentConfig()
        self.kb_config = kb_config or KnowledgeBaseConfig()

        # 初始化 LLM
        global _llm
        from utils.llm import _llm as g_llm
        if g_llm is None:
            import utils.llm
            utils.llm._llm = LLMClient(self.llm_config)

        # 初始化知识库
        self.store = KnowledgeStore(self.kb_config, self.agent_config)
        # 初始化所有 Agent
        self.intent_agent = IntentAgent()
        self.retrieval_agent = RetrievalAgent(self.store)
        self.diagnosis_agent = DiagnosisAgent()
        self.response_agent = ResponseAgent(self.agent_config)
        self.escalation_agent = EscalationAgent(self.agent_config)

    def index_knowledge_base(self) -> dict:
        """索引知识库（首次使用需调用）。"""
        return self.store.index_all()

    def process(self, message: str, conversation_history: list[dict] = None) -> PipelineResult:
        """处理单条用户消息，走完整流水线。"""
        result = PipelineResult(message=message)

        # Step 1: 意图识别
        result.intent = self.intent_agent.analyze(message)

        # 如果有升级关键词触发，直接走升级路径
        if result.intent.get("escalation_triggered"):
            result.escalation = {
                "should_escalate": True,
                "escalation_level": "L3",
                "reasons": [result.intent.get("escalation_reason", "高敏感词触发")],
                "priority": "critical",
                "human_summary": f"用户消息包含高敏感关键词，已自动标记升级。\n【用户消息】{message}",
                "suggested_team": "高级客服经理组",
                "sla_minutes": 5,
                "auto_decision": True,
            }
            result.route = "escalate"
            result.is_complete = True
            result.summary = "⚠ 检测到高风险关键词，已自动升级至人工坐席"
            return result

        # Step 2: 知识库检索
        result.retrieval = self.retrieval_agent.retrieve(message)

        # Step 3: 诊断分析
        result.diagnosis = self.diagnosis_agent.analyze(
            message, result.intent, result.retrieval.get("context", "")
        )

        # 判断是否需要追问
        if not result.diagnosis.get("confident_enough") and self.diagnosis_agent.rounds < self.diagnosis_agent.max_rounds:
            result.needs_follow_up = True
            result.follow_up_questions = result.diagnosis.get("follow_up_questions", [])
            result.route = "follow_up"
            result.summary = f"需要补充信息，生成 {len(result.follow_up_questions)} 个追问"
            return result

        # Step 4: 生成回复
        result.response = self.response_agent.generate(
            message, result.intent, result.diagnosis, result.retrieval
        )

        # Step 5: 升级判断
        result.escalation = self.escalation_agent.evaluate(
            message, result.intent, result.diagnosis, result.response, result.retrieval
        )

        if result.escalation.get("should_escalate"):
            result.route = "escalate"
            result.summary = f"升级至 {result.escalation.get('escalation_level', 'L1')} — {result.escalation.get('suggested_team', '人工坐席')}"
        else:
            result.route = "auto_reply"
            result.summary = "自动回复已生成，可发送"

        result.is_complete = True
        return result

    def process_with_follow_up(self, original_message: str, user_replies: list[str], previous_result: PipelineResult) -> PipelineResult:
        """处理用户对追问的回复，继续流水线。"""
        result = PipelineResult(message=original_message)
        result.intent = previous_result.intent

        # 用补充信息重新检索
        full_query = original_message + " " + " ".join(user_replies)
        result.retrieval = self.retrieval_agent.retrieve(full_query)

        # 结合回复重新诊断
        result.diagnosis = self.diagnosis_agent.process_user_reply(
            original_message, user_replies, result.intent, result.retrieval.get("context", "")
        )

        # 生成最终回复
        result.response = self.response_agent.generate(
            full_query, result.intent, result.diagnosis, result.retrieval
        )

        # 升级判断
        result.escalation = self.escalation_agent.evaluate(
            full_query, result.intent, result.diagnosis, result.response, result.retrieval
        )

        if result.escalation.get("should_escalate"):
            result.route = "escalate"
            result.summary = f"补充信息后升级至 {result.escalation.get('escalation_level', 'L1')}"
        else:
            result.route = "auto_reply"
            result.summary = "追问完成，自动回复已生成"

        result.is_complete = True
        return result
