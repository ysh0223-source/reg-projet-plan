"""FastAPI 애플리케이션 진입점."""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pinecone import Pinecone
from api.routes.search import router as search_router
from api.routes.upload import router as upload_router
from api.schemas import HealthResponse
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="AI 용어 & 트렌드 검색",
    description="RAG 기반 AI 문서 검색 서비스 (Powered by Gemini + Pinecone)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(search_router, prefix="/api")
app.include_router(upload_router, prefix="/api")

app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/", response_class=FileResponse)
async def root():
    return FileResponse("frontend/index.html")


@app.get("/api/health", response_model=HealthResponse)
async def health():
    """서버 상태 및 인덱스 통계 반환."""
    try:
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        index = pc.Index(os.getenv("PINECONE_INDEX_NAME", "ai-terms-index"))
        stats = index.describe_index_stats()
        return HealthResponse(
            status="ok",
            index_vector_count=stats["total_vector_count"]
        )
    except Exception as e:
        return HealthResponse(status=f"error: {str(e)}", index_vector_count=0)
