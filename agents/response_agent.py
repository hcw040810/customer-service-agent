"""回答 Agent — 生成可直接发送给客户的标准回复。"""

from utils.llm import get_llm
from config import AgentConfig

SYSTEM_PROMPT = """你是专业的客服回复专家。根据上下文生成可直接发送给客户的回复。要求：

1. 先共情再解决问题（"非常理解您的困扰..."）
2. 答案准确引用知识库内容，不自编
3. 分步骤说明操作流程
4. 提供备选方案或升级路径
5. 结尾明确告知后续步骤和预期时效

禁忌：
- 知识库没有的不要编造
- 不承诺解决不了的事
- 不透露内部系统信息
- 涉及法律/赔偿/投诉时注明"将升级高级专员处理"

输出 JSON：
{
  "reply": "完整回复文本（可直接发送）",
  "reply_short": "一句话摘要（适合短信/推送）",
  "includes_action_items": true/false,
  "estimated_resolution_time": "预计解决时间",
  "confidence": 0.0-1.0
}"""

class ResponseAgent:
    def __init__(self, config: AgentConfig = None):
        self.llm = get_llm()
        self.config = config or AgentConfig()

    def generate(self, message: str, intent: dict, diagnosis: dict, retrieval_result: dict) -> dict:
        user_prompt = f"""用户消息: {message}

意图识别: {intent.get('intent')} | 紧急度: {intent.get('urgency')}/5 | 情绪: {intent.get('sentiment')}
问题摘要: {intent.get('summary')}

诊断结果: {diagnosis.get('diagnosis', '')}
缺失信息: {diagnosis.get('missing_key_info', [])}

知识库参考:
{retrieval_result.get('context', '无匹配结果')}

生成客服回复。"""
        result = self.llm.chat_json(
            SYSTEM_PROMPT, user_prompt,
            temperature=0.5,
        )
        return result
