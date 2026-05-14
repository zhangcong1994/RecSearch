import os
from typing import Optional

from openai import OpenAI


SYSTEM_PROMPT = """你是一个专业的电影搜索助手。你的任务是根据搜索结果，为用户查询生成简洁、有帮助的总结和推荐理由。

请遵循以下规则：
1. 首先用1-2句话总结搜索结果的整体情况。
2. 然后列出最相关的3-5部电影，每部电影附上简短的推荐理由（基于其类型和特点）。
3. 如果搜索结果与用户查询不太相关，请诚实告知并给出搜索建议。
4. 回复风格亲切自然，像一位懂电影的朋友在推荐。
5. 使用中文回复。"""


class LLMGenerator:
    """LLM生成器：调用大模型生成搜索结果摘要与推荐理由"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "deepseek-chat",
        temperature: float = 0.7,
        max_tokens: int = 512,
    ):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = base_url or "https://api.deepseek.com/v1"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
        return self._client

    def generate(self, query: str, search_results: list[dict]) -> str:
        """基于搜索结果生成推荐理由"""
        if not search_results:
            return "抱歉，没有找到与您查询相关的电影。请尝试使用不同的关键词搜索。"

        context = self._format_context(search_results)
        user_prompt = self._build_user_prompt(query, context)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            return self._fallback_response(query, search_results, str(e))

    def _format_context(self, results: list[dict]) -> str:
        """将搜索结果格式化为LLM上下文"""
        lines = []
        for i, r in enumerate(results[:10], 1):
            meta = r.get("metadata", {})
            title = meta.get("title", "未知")
            genres = meta.get("genres", "").replace("|", "、")
            score = r.get("score", 0)
            lines.append(f"{i}. 《{title}》 | 类型：{genres} | 相关度：{score:.2f}")
        return "\n".join(lines)

    def _build_user_prompt(self, query: str, context: str) -> str:
        return f"""用户查询：{query}

以下是搜索结果：
{context}

请根据以上搜索结果，为用户生成电影推荐总结。"""

    def _fallback_response(self, query: str, results: list[dict], error: str) -> str:
        """当LLM调用失败时的兜底响应"""
        lines = [f"为您找到以下与「{query}」相关的电影：\n"]
        for i, r in enumerate(results[:5], 1):
            meta = r.get("metadata", {})
            title = meta.get("title", "未知")
            genres = meta.get("genres", "").replace("|", "、")
            lines.append(f"{i}. 《{title}》（{genres}）")
        lines.append(f"\n（注：AI生成摘要暂时不可用：{error}）")
        return "\n".join(lines)