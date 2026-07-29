"""DeepSeek 生成模块

构建 Prompt 并调用 DeepSeek API 流式生成回答。
支持对话历史注入和活动促销信息插入。
"""
import json
import os
import logging
from typing import AsyncGenerator
import httpx
from openai import AsyncOpenAI
from .config import settings

logger = logging.getLogger(__name__)


def _get_active_promotion() -> str:
    """合并知识库中的完整活动列表 + 管理员设置的当前活动"""
    parts = []

    # 1. 从知识库文件读取完整 50 条活动
    try:
        kb_promo = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "..", "data", "knowledge_base", "promotions.md"
        )
        # 也检查 RAG_DATA_DIR 路径
        alt_path = os.path.join(settings.rag_data_dir, "knowledge_base", "promotions.md")
        for path in [kb_promo, alt_path]:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                    # 去掉标题行 "促销活动大全"，只留活动列表
                    lines = content.split("\n")
                    body = "\n".join(line for line in lines if not line.startswith("#"))
                    if body.strip():
                        parts.append("【知识库活动列表】\n" + body.strip())
                break
    except Exception as e:
        logger.warning("Failed to read promotions.md: %s", e)

    # 2. 管理员设置的当前主推活动
    try:
        from .database import get_db
        with get_db() as db:
            row = db.execute(
                "SELECT value FROM settings WHERE key='active_promotion'"
            ).fetchone()
            if row and row["value"]:
                parts.append("【📢 当前主推活动】\n" + row["value"])
    except Exception as e:
        logger.warning("Failed to read active promotion: %s", e)

    return "\n\n".join(parts)


class Generator:
    """DeepSeek 生成器"""

    def __init__(self):
        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        """获取或初始化异步 OpenAI 客户端（不读取系统代理）"""
        if self._client is None:
            if not settings.deepseek_api_key:
                logger.warning("DeepSeek API key not set")
            http_client = httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(retries=2),
                timeout=httpx.Timeout(30.0, connect=10.0),
                trust_env=False,
            )
            self._client = AsyncOpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                http_client=http_client,
            )
        return self._client

    def build_prompt(self, query: str, contexts: list[dict],
                     history: list[dict]) -> str:
        """构建生成 Prompt

        当 contexts 为空时（检索无结果），使用无知识库的友好客服提示词。
        当 contexts 有内容时，使用标准 RAG 提示词。
        自动注入当前有效活动文案到提示词中。
        """
        history_str = ""
        for msg in history[-4:]:
            role = "用户" if msg["role"] == "user" else "助手"
            history_str += f"{role}：{msg['content']}\n"

        # 读取当前活动文案
        promotion = _get_active_promotion()

        if not contexts:
            prompt = (
                "你是一个友好的电商客服助手。请根据对话历史自然地回应用户。"
                "如果用户是在确认或同意（如'好的'、'知道了'），"
                "表示确认并询问是否还有其他问题。"
                "如果用户没有指明具体商品类别，请用'商品'等通用说法。"
                "如果用户提到了知识范围内的问题但不在已有知识中，"
                "建议用户提供更多信息或转人工。\n\n"
                f"{'【📢 当前活动】\n' + promotion + '\n\n' if promotion else ''}"
                f"对话历史：\n{history_str}\n"
                f"用户：{query}"
            )
        else:
            context_str = ""
            for i, ctx in enumerate(contexts):
                context_str += f"\n[{i + 1}] {ctx['content']}\n"

            prompt = (
                "你是一个专业的电商客服助手。\n"
                "请基于以下知识库内容，回答用户的问题。\n\n"
                "要求：\n"
                "1. 如果知识库内容充分，请用客服口吻给出准确回答\n"
                "2. 如果知识库内容不足以回答问题，请说'这个问题我无法确定'\n"
                "3. 如果用户问题超出知识范围，请建议转人工\n"
                "4. 不要编造知识库中没有的信息\n"
                "5. 【重要】知识库中的退货条件（如'没拆吊牌''没有穿过'）是针对服装品类举例的。"
                "如果用户没有指明具体商品品类，请将条件转换为通用说法（如'未使用''包装完好''不影响二次销售'），"
                "不要照搬服装行业的特定术语\n"
                "6. 禁止输出知识库中没有依据的信息，无依据内容不得作答\n"
                f"{'7. 注意以下当前活动信息，优先向用户推荐\n\n【📢 当前活动】\n' + promotion + '\n' if promotion else ''}\n"
                f"对话历史：\n{history_str}\n"
                f"知识库相关内容：\n{context_str}\n"
                f"用户问题：{query}"
            )
        return prompt

    async def stream_chat(self, prompt: str) -> AsyncGenerator[str, None]:
        """流式调用 DeepSeek API"""
        try:
            stream = await self._get_client().chat.completions.create(
                model=settings.deepseek_model,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
                temperature=0.3,
                max_tokens=1024,
            )

            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error("DeepSeek API call failed: %s", e)
            yield f"\n\n[抱歉，AI 服务暂时不可用，请稍后再试。错误：{e}]"

    async def generate(self, query: str, contexts: list[dict],
                       history: list[dict]) -> AsyncGenerator[str, None]:
        """完整生成流程"""
        prompt = self.build_prompt(query, contexts, history)
        async for text in self.stream_chat(prompt):
            yield text
