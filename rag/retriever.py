"""사용자 쿼리와 유사한 청크를 Pinecone에서 검색."""
import os
from typing import List, Dict, Any, Optional
from pinecone import Pinecone
from pipeline.embedder import embed_query
from dotenv import load_dotenv

load_dotenv()

# 카테고리 → 소스 파일명 매핑
CATEGORY_SOURCES = {
    "korean_terms": [
        "★2025_AI_동향과_이슈로_살펴보는_AI_시대에_꼭_알아야_할_핵심용어",
    ],
    "tech_guide": [
        "a-practical-guide-to-building-agents",
        "startup_technical_guide_ai_agents_final",
        "구글_Agent",
    ],
    "business_report": [
        "ai_report_2025",
        "google_cloud_ai_agent_trends_2026_report",
        "google_cloud_future_of_ai_perspectives_for_startups_2025",
    ],
}


class PineconeRetriever:
    def __init__(self):
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index = pc.Index(os.getenv("PINECONE_INDEX_NAME", "ai-terms-index"))
        self.top_k = int(os.getenv("TOP_K", 5))

    def retrieve(self, query: str, top_k: int = None, category: str = "all") -> List[Dict[str, Any]]:
        """
        쿼리 임베딩 후 Pinecone에서 유사 청크 검색.
        category: all | korean_terms | tech_guide | business_report
        반환: [{"text": str, "score": float, "metadata": dict}, ...]
        """
        k = top_k or self.top_k
        query_vector = embed_query(query)

        # 카테고리 필터 구성
        pinecone_filter = None
        if category and category != "all" and category in CATEGORY_SOURCES:
            pinecone_filter = {"source": {"$in": CATEGORY_SOURCES[category]}}

        results = self.index.query(
            vector=query_vector,
            top_k=k,
            include_metadata=True,
            filter=pinecone_filter,
        )

        retrieved = []
        for match in results["matches"]:
            retrieved.append({
                "text": match["metadata"].get("text", ""),
                "score": round(match["score"], 4),
                "metadata": {
                    "source": match["metadata"].get("source", "unknown"),
                    "chunk_index": match["metadata"].get("chunk_index", 0),
                }
            })

        return retrieved
