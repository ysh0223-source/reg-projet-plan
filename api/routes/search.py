"""POST /api/search 엔드포인트."""
from fastapi import APIRouter, HTTPException
from api.schemas import SearchRequest, SearchResponse
from rag.chain import RAGChain

router = APIRouter()
_chain: RAGChain = None


def get_chain() -> RAGChain:
    global _chain
    if _chain is None:
        _chain = RAGChain()
    return _chain


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """RAG 검색 실행. 쿼리를 받아 AI 답변 반환."""
    try:
        chain = get_chain()
        result = chain.invoke(request.query, top_k=request.top_k, category=request.category)
        return SearchResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"검색 중 오류 발생: {str(e)}")
