"""LangChain을 활용한 RAG 파이프라인 통합 체인."""
from typing import Dict, Any
from rag.retriever import PineconeRetriever
from rag.generator import GeminiGenerator


class RAGChain:
    """검색(Retrieve) → 보강(Augment) → 생성(Generate) 통합 파이프라인."""

    def __init__(self):
        self.retriever = PineconeRetriever()
        self.generator = GeminiGenerator()

    def invoke(self, query: str, top_k: int = None, category: str = "all") -> Dict[str, Any]:
        """
        RAG 전체 파이프라인 실행.
        반환:
            answer: str          — Gemini 생성 답변
            sources: list        — 출처 문서 목록
            contexts: list       — 검색된 컨텍스트 청크 목록
            query: str           — 원본 질문
        """
        contexts = self.retriever.retrieve(query, top_k=top_k, category=category)
        result = self.generator.generate(query, contexts)

        return {
            "query": query,
            "answer": result["answer"],
            "sources": result["sources"],
            "contexts": [
                {
                    "text": ctx["text"],
                    "score": ctx["score"],
                    "source": ctx["metadata"]["source"],
                }
                for ctx in contexts
            ],
        }


if __name__ == "__main__":
    chain = RAGChain()
    result = chain.invoke("RAG(Retrieval-Augmented Generation)란 무엇인가요?")
    print("=== 답변 ===")
    print(result["answer"])
    print("\n=== 출처 ===")
    print(result["sources"])
    print("\n=== 검색된 청크 수 ===")
    print(len(result["contexts"]))
