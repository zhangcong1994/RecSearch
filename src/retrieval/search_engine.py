from typing import Optional

from src.indexing.indexer import DocumentIndexer
from src.intent.classifier import IntentResult


class SearchEngine:
    """基础检索引擎（V0：纯语义检索）"""

    def __init__(self, indexer: DocumentIndexer):
        self.indexer = indexer

    def search(
        self,
        query: str,
        intent: Optional[IntentResult] = None,
        top_k: int = 10,
    ) -> list[dict]:
        """执行搜索，返回Top-K结果"""
        search_query = intent.rewritten_query if intent else query
        results = self.indexer.search(search_query, top_k=top_k)
        return self._deduplicate_by_movie(results)

    def _deduplicate_by_movie(self, results: list[dict]) -> list[dict]:
        """按movie_id去重，保留得分最高的chunk"""
        seen = {}
        for r in results:
            movie_id = r["metadata"].get("movie_id")
            if movie_id is None:
                continue
            if movie_id not in seen or r["score"] > seen[movie_id]["score"]:
                seen[movie_id] = r
        deduped = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        return deduped