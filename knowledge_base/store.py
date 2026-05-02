"""知识库向量存储 — 基于 ChromaDB + sentence-transformers 的混合检索。"""

import json
import os
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from config import KnowledgeBaseConfig, AgentConfig

class KnowledgeStore:
    def __init__(self, kb_config: KnowledgeBaseConfig = None, agent_config: AgentConfig = None):
        self.kb_config = kb_config or KnowledgeBaseConfig()
        self.agent_config = agent_config or AgentConfig()
        self.embedding_model = SentenceTransformer(self.kb_config.embedding_model)
        self._init_chroma()

    def _init_chroma(self):
        os.makedirs(self.kb_config.persist_dir, exist_ok=True)
        self.chroma = chromadb.PersistentClient(
            path=self.kb_config.persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

    def _get_or_create_collection(self, name: str):
        try:
            return self.chroma.get_collection(name)
        except Exception:
            return self.chroma.create_collection(name)

    def load_faq(self) -> list[dict]:
        """加载 FAQ 数据。"""
        path = self.kb_config.faq_path
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_tickets(self) -> list[dict]:
        """加载历史工单数据。"""
        path = self.kb_config.tickets_path
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def index_all(self):
        """将 FAQ 和工单向量化并存入 ChromaDB。"""
        faq = self.load_faq()
        tickets = self.load_tickets()

        # FAQ 集合
        if faq:
            coll_faq = self._get_or_create_collection("faq")
            texts = [item["question"] for item in faq]
            embeddings = self.embedding_model.encode(texts).tolist()
            ids = [f"faq_{i}" for i in range(len(faq))]
            metadatas = [{"type": "faq", "answer": item["answer"], "category": item.get("category", "")} for item in faq]
            coll_faq.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

        # 工单集合
        if tickets:
            coll_tickets = self._get_or_create_collection("tickets")
            texts = [f"{t['title']} | {t.get('description', '')}" for t in tickets]
            embeddings = self.embedding_model.encode(texts).tolist()
            ids = [f"ticket_{i}" for i in range(len(tickets))]
            metadatas = [{
                "type": "ticket",
                "title": t["title"],
                "resolution": t.get("resolution", ""),
                "category": t.get("category", ""),
                "status": t.get("status", "resolved"),
            } for t in tickets]
            coll_tickets.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

        return {"faq_count": len(faq), "tickets_count": len(tickets)}

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """语义搜索 FAQ + 历史工单。"""
        top_k = top_k or self.agent_config.retrieval_top_k
        threshold = self.agent_config.retrieval_score_threshold
        query_embedding = self.embedding_model.encode([query]).tolist()
        results = []

        for coll_name in ["faq", "tickets"]:
            try:
                coll = self.chroma.get_collection(coll_name)
                r = coll.query(query_embeddings=query_embedding, n_results=top_k)
                for i, doc_id in enumerate(r["ids"][0]):
                    dist = r["distances"][0][i]
                    score = 1.0 - (dist / 2.0)  # cosine distance -> similarity
                    if score >= threshold:
                        results.append({
                            "id": doc_id,
                            "score": round(score, 4),
                            "source": coll_name,
                            "content": r["documents"][0][i],
                            "metadata": r["metadatas"][0][i],
                        })
            except Exception:
                continue

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def keyword_search(self, query: str) -> list[dict]:
        """关键词匹配 — 兜底方案。"""
        faq = self.load_faq()
        tickets_data = self.load_tickets()
        results = []
        keywords = set(query.lower().split())

        for item in faq:
            q_lower = item["question"].lower()
            hits = sum(1 for kw in keywords if kw in q_lower)
            if hits > 0:
                results.append({
                    "id": f"kw_faq_{item['question'][:20]}",
                    "score": min(hits / len(keywords), 1.0),
                    "source": "faq",
                    "content": item["question"],
                    "metadata": {"answer": item["answer"], "category": item.get("category", "")},
                })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:3]
