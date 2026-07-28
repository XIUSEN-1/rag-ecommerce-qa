import json
import time
from typing import AsyncGenerator, Optional
from openai import OpenAI
from .config import settings
from .database import get_db


class Generator:
    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = OpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url
            )
        return self._client

    def build_prompt(self, query: str, contexts: list[dict],
                     history: list[dict]) -> str:
        """构建生成 Prompt（含句级溯源规则）"""
        # 格式化知识库内容
        context_str = ""
        for i, ctx in enumerate(contexts):
            context_str += f"\n[{i+1}] {ctx['content']}\n"

        # 格式化对话历史（最近4轮）
        history_str = ""
        for msg in history[-4:]:
            role = "用户" if msg["role"] == "user" else "助手"
            history_str += f"{role}：{msg['content']}\n"

        prompt = f"""你是一个专业的电商客服助手。
请基于以下知识库内容，回答用户的问题。

要求：
1. 如果知识库内容充分，请用客服口吻给出准确回答
2. 如果知识库内容不足以回答问题，请说"这个问题我无法确定"
3. 如果用户问题超出知识范围，请建议转人工
4. 不要编造知识库中没有的信息
5. 【溯源规则】回答中每个事实性结论必须标注对应的知识库来源编号，格式为[数字]，编号与下方知识库内容序号一一对应
6. 禁止输出知识库中没有依据的信息，无依据内容不得作答

对话历史：
{history_str}

知识库相关内容：
{context_str}

用户问题：{query}"""
        return prompt

    async def stream_chat(self, prompt: str) -> AsyncGenerator[str, None]:
        """流式调用 DeepSeek API，逐 chunk 输出"""
        stream = self._get_client().chat.completions.create(
            model=settings.deepseek_model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            temperature=0.3,
            max_tokens=1024
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def generate(self, query: str, contexts: list[dict],
                       history: list[dict]) -> AsyncGenerator[str, None]:
        """完整生成流程"""
        prompt = self.build_prompt(query, contexts, history)
        async for text in self.stream_chat(prompt):
            yield text
