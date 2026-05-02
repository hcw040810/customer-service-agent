"""意图识别 Agent — 判断用户问题类型、紧急度、情绪倾向。"""

from utils.llm import get_llm
from config import INTENT_LABELS, ESCALATION_KEYWORDS

SYSTEM_PROMPT = """你是一个顶级的客服意图识别专家。根据用户消息，输出 JSON：
{
  "intent": "类别",
  "confidence": 0.0-1.0,
  "urgency": 1-5,
  "sentiment": "positive/neutral/negative/angry",
  "summary": "一句话问题总结",
  "auto_resolvable": true/false
}

分类标准：
- technical_issue: 技术故障、BUG、报错、接口异常
- billing_inquiry: 账单、费用、发票、支付、套餐
- account_management: 密码、手机号、绑定、权限
- product_inquiry: 功能怎么用、有没有某功能、使用咨询
- complaint: 投诉、不满、对服务质量的负面反馈
- refund_request: 明确要求退款
- general_question: 以上都不匹配的一般性问题
- urgent: 系统宕机、数据丢失、安全漏洞等紧急问题

urgency 评分：1=不急 2=普通 3=比较急 4=很急 5=紧急
auto_resolvable: 知识库能覆盖且不涉及退款/投诉/法律问题时为 true"""

class IntentAgent:
    def __init__(self):
        self.llm = get_llm()

    def analyze(self, message: str) -> dict:
        # 关键词硬匹配 — 快速通道
        for kw in ESCALATION_KEYWORDS:
            if kw in message:
                return {
                    "intent": "complaint" if kw in ["投诉", "赔偿", "律师", "起诉", "315", "媒体", "曝光", "12315"] else "urgent",
                    "confidence": 0.98,
                    "urgency": 5,
                    "sentiment": "angry",
                    "summary": f"用户消息包含高敏感关键词 [{kw}]，建议立即升级处理",
                    "auto_resolvable": False,
                    "escalation_triggered": True,
                    "escalation_reason": f"关键词触发: {kw}",
                }

        result = self.llm.chat_json(SYSTEM_PROMPT, message)
        if result.get("intent") not in INTENT_LABELS:
            result["intent"] = "general_question"
        return result
