"""LLM 调用封装 — 统一接口，支持 OpenAI / DeepSeek / Qwen / Claude API。"""

from openai import OpenAI
from config import LLMConfig
import json

class LLMClient:
    def __init__(self, config: LLMConfig = None):
        self.config = config or LLMConfig()
        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )

    def chat(self, system: str, user: str, temperature: float = None, max_tokens: int = None, response_format: dict = None) -> str:
        kwargs = dict(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature or self.config.temperature,
            max_tokens=max_tokens or self.config.max_tokens,
        )
        if response_format:
            kwargs["response_format"] = response_format

        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content.strip()

    def chat_json(self, system: str, user: str, temperature: float = 0.1) -> dict:
        text = self.chat(
            system=system,
            user=user,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return json.loads(text)

# 全局单例
_llm: LLMClient = None

def get_llm() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient()
    return _llm
