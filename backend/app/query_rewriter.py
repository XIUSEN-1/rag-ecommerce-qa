"""查询改写模块

将用户的口语化问题改写为标准知识库查询语句，提升检索命中率。
使用 DeepSeek API，异步调用避免阻塞事件循环。
"""
import os
import logging
import httpx
from openai import AsyncOpenAI
from .config import settings

logger = logging.getLogger(__name__)


class QueryRewriter:
    """查询改写器

    将"退货运费谁出"这种口语化问题改写为"退货运费由谁承担"等标准查询。
    """

    def __init__(self):
        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        """获取或初始化异步 OpenAI 客户端"""
        if self._client is None:
            if not settings.deepseek_api_key:
                logger.warning("DeepSeek API key not set")
            # 创建不读代理环境变量的 httpx 客户端
            http_client = httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(retries=2),
                timeout=httpx.Timeout(30.0, connect=10.0),
                trust_env=False,  # 不读取环境代理
            )
            self._client = AsyncOpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                http_client=http_client,
            )
        return self._client

    async def rewrite(self, query: str) -> str:
        """将口语化问题改写为标准查询

        参数:
            query: 用户原始口语化问题

        返回:
            改写后的标准查询语句，失败时返回原文
        """
        if not query.strip():
            return query

        prompt = (
            "你是电商客服查询优化助手。请将用户的口语化问题改写为1句标准、"
            "完整的知识库查询语句，补充电商场景默认语义，"
            "保持核心语义不变，不添加额外信息。\n\n"
            f"用户问题：{query}\n标准查询语句："
        )

        try:
            resp = await self._get_client().chat.completions.create(
                model=settings.deepseek_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=100,
            )
            rewritten = resp.choices[0].message.content.strip()
            return rewritten if rewritten else query
        except Exception as e:
            logger.warning("Query rewrite failed: %s, using original query", e)
            return query
