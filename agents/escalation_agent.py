"""升级 Agent — 判断是否转人工，生成完整的问题摘要供人工坐席接管。"""

from utils.llm import get_llm
from config import AgentConfig

SYSTEM_PROMPT = """你是客服升级决策专家。判断当前问题是否应该升级到人工客服。输出 JSON：
{
  "should_escalate": true/false,
  "escalation_level": "L1/L2/L3/不升级",
  "reasons": ["原因1", "原因2"],
  "priority": "normal/high/critical",
  "human_summary": "给人工坐席的摘要（含已做排查、已获取的信息、建议方向）",
  "suggested_team": "建议分配的团队",
  "sla_minutes": 建议响应时间(分钟)
}

升级规则：
- L1（一线客服）: 账户操作、密码重置、一般咨询 → SLA 30min
- L2（技术专家）: 技术故障、接口异常、SDK 报错 → SLA 15min
- L3（高级经理）: 投诉、退款纠纷、法律风险、舆情 → SLA 5min

必须升级的情况：
- 涉及退款、投诉、法律威胁
- 自动回复置信度低于阈值
- 历史工单显示已升级处理的同类问题
- 用户明确要求人工服务
- 紧急度高（4-5）且自动解决不可行"""

class EscalationAgent:
    def __init__(self, config: AgentConfig = None):
        self.llm = get_llm()
        self.config = config or AgentConfig()

    def evaluate(self, message: str, intent: dict, diagnosis: dict, response: dict, retrieval_result: dict) -> dict:
        # 硬规则 — 强制升级
        force_escalate = (
            intent.get("escalation_triggered") or
            intent.get("urgency", 0) >= 5 or
            intent.get("intent") in ["complaint", "refund_request", "urgent"] or
            response.get("confidence", 1.0) < self.config.escalation_confidence_threshold or
            "人工" in message or "转人工" in message or "客服" in message
        )

        if force_escalate:
            level = "L3" if intent.get("intent") in ["complaint", "refund_request"] else ("L2" if intent.get("intent") in ["technical_issue", "urgent"] else "L1")
            sla_map = {"L1": 30, "L2": 15, "L3": 5}
            return {
                "should_escalate": True,
                "escalation_level": level,
                "reasons": ["规则触发：高风险类别或低置信度自动升级"],
                "priority": "critical" if level == "L3" else "high",
                "human_summary": self._build_summary(message, intent, diagnosis, retrieval_result),
                "suggested_team": {"L1": "一线客服组", "L2": "技术支持组", "L3": "高级客服经理组"}[level],
                "sla_minutes": sla_map[level],
                "auto_decision": True,
            }

        # LLM 辅助判断
        user_prompt = f"""用户消息: {message}
意图分析: {intent}
诊断结果: {diagnosis}
自动回复置信度: {response.get('confidence', 'N/A')}
知识库命中: {retrieval_result.get('source_summary', '')}

是否需要升级？"""
        result = self.llm.chat_json(SYSTEM_PROMPT, user_prompt)

        if result.get("should_escalate") or intent.get("urgency", 0) >= 4:
            result["human_summary"] = result.get("human_summary") or self._build_summary(message, intent, diagnosis, retrieval_result)
        return result

    def _build_summary(self, message: str, intent: dict, diagnosis: dict, retrieval_result: dict) -> str:
        best = retrieval_result.get("best_match")
        parts = [
            f"【用户问题】{message}",
            f"【意图】{intent.get('intent')} | 紧急度: {intent.get('urgency')}/5 | 情绪: {intent.get('sentiment')}",
            f"【问题摘要】{intent.get('summary', '')}",
            f"【诊断】{diagnosis.get('diagnosis', '尚未进行深度诊断')}",
            f"【缺失信息】{', '.join(diagnosis.get('missing_key_info', [])) or '无'}",
        ]
        if best:
            parts.append(f"【知识库最匹配】[{best['source']}] {best['content'][:200]}")
            parts.append(f"【参考方案】{best.get('metadata', {}).get('answer', best.get('metadata', {}).get('resolution', ''))[:300]}")
        return "\n".join(parts)
