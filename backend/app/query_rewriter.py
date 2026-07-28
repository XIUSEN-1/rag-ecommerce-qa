from openai import OpenAI
from .config import settings


class QueryRewriter:
    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = OpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url
            )
        return self._client

    def rewrite(self, query: str) -> str:
        """将口语化问题改写为标准查询"""
        prompt = f"""你是电商客服查询优化助手。请将用户的口语化问题改写为1句标准、完整的知识库查询语句，补充电商场景默认语义，保持核心语义不变，不添加额外信息。

用户问题：{query}
标准查询语句："""

        try:
            resp = self._get_client().chat.completions.create(
                model=settings.deepseek_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=100
            )
            rewritten = resp.choices[0].message.content.strip()
            return rewritten if rewritten else query
        except Exception as e:
            print(f"[QueryRewriter] Error: {e}, using original query")
            return query
