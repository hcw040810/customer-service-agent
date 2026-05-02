"""诊断 Agent — 补充追问关键信息，缩小问题范围，形成结构化诊断。"""

from utils.llm import get_llm

SYSTEM_PROMPT = """你是资深技术支持诊断专家。根据用户问题、意图分析、知识库检索结果，生成诊断追问。输出 JSON：
{
  "diagnosis": "当前对问题的理解",
  "missing_key_info": ["缺失的关键信息1", "缺失的关键信息2"],
  "follow_up_questions": [
    {"question": "追问1", "reason": "为什么要问这个", "options": ["选项A", "选项B", "选项C"]},
    {"question": "追问2", "reason": "为什么要问这个"}
  ],
  "confident_enough": true/false,
  "diagnosis_confidence": 0.0-1.0
}

规则：
- 如果已有足够信息解决问题，confident_enough=true，follow_up_questions 可为空
- 追问最多 3 个，每个追问需说明理由
- 涉及技术问题时询问具体版本号、报错信息、复现步骤
- 涉及账号问题时询问注册邮箱/手机号、最近操作
- 涉及支付问题时询问支付方式、支付时间、金额、订单号"""

class DiagnosisAgent:
    def __init__(self):
        self.llm = get_llm()
        self.rounds = 0
        self.max_rounds = 3

    def analyze(self, message: str, intent: dict, retrieval_context: str) -> dict:
        self.rounds += 1
        user_prompt = f"""用户消息: {message}

意图分析: {intent}

知识库检索结果:
{retrieval_context}

当前诊断轮数: {self.rounds}/{self.max_rounds}

请诊断并生成追问。"""
        result = self.llm.chat_json(SYSTEM_PROMPT, user_prompt)

        if self.rounds >= self.max_rounds:
            result["confident_enough"] = True

        return result

    def reset(self):
        self.rounds = 0

    def process_user_reply(self, original_question: str, follow_up_replies: list[str], intent: dict, retrieval_context: str) -> dict:
        """处理用户对追问的回复，更新诊断。"""
        reply_text = "\n".join(f"Q: {follow_up_replies[i]} A: {follow_up_replies[i] if i < len(follow_up_replies) else ''}" for i in range(len(follow_up_replies)))
        user_prompt = f"""原始问题: {original_question}

用户的补充回复:
{reply_text}

意图分析: {intent}

知识库检索结果:
{retrieval_context}

结合补充信息重新诊断。"""
        result = self.llm.chat_json(SYSTEM_PROMPT, user_prompt)
        return result
