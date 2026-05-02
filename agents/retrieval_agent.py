"""检索 Agent — 从 FAQ 和工单历史中召回最匹配的答案。"""

from knowledge_base.store import KnowledgeStore

SYSTEM_RELEVANCE = """判断以下检索结果与用户问题的相关度。输出 JSON：
{
  "relevant": [索引号列表],
  "best_index": 最匹配的索引号,
  "best_score_reason": "一句话说明为什么最匹配",
  "missing_info": "知识库中缺失的关键信息（如有）"
}"""

class RetrievalAgent:
    def __init__(self, store: KnowledgeStore = None):
        self.store = store or KnowledgeStore()

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """语义搜索主通道。"""
        results = self.store.search(query, top_k)
        # 语义结果不足时补关键词兜底
        if len(results) < 2:
            kw_results = self.store.keyword_search(query)
            existing_ids = {r["id"] for r in results}
            for kr in kw_results:
                if kr["id"] not in existing_ids:
                    results.append(kr)
        return results

    def format_context(self, results: list[dict]) -> str:
        """将检索结果格式化为 LLM 可读的上下文字符串。"""
        if not results:
            return "【知识库中未找到直接匹配的答案】"

        lines = []
        for i, r in enumerate(results, 1):
            meta = r["metadata"]
            source_label = "FAQ" if r["source"] == "faq" else "历史工单"
            lines.append(f"--- 答案 #{i} ({source_label}, 相关度: {r['score']:.2%}) ---")
            if r["source"] == "faq":
                lines.append(f"问题: {r['content']}")
                lines.append(f"答案: {meta.get('answer', '')}")
            else:
                lines.append(f"标题: {meta.get('title', r['content'])}")
                lines.append(f"解决方案: {meta.get('resolution', '')}")
                lines.append(f"状态: {meta.get('status', '')}")
            lines.append("")
        return "\n".join(lines)

    def retrieve(self, query: str) -> dict:
        """检索并返回结构化结果。"""
        results = self.search(query)
        context = self.format_context(results)
        has_match = len(results) > 0
        return {
            "results": results,
            "context": context,
            "has_match": has_match,
            "best_match": results[0] if has_match else None,
            "source_summary": f"FAQ 命中 {sum(1 for r in results if r['source']=='faq')} 条, 历史工单命中 {sum(1 for r in results if r['source']=='tickets')} 条",
        }
