"""POST /api/upload 엔드포인트 — PDF 업로드 후 즉시 색인."""
import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException
from api.schemas import UploadResponse
from pipeline.pdf_loader import extract_text_from_pdf, chunk_text
from pipeline.embedder import embed_chunks
from pipeline.indexer import upsert_chunks

router = APIRouter()
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB


@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """PDF 파일 업로드 → 청킹 → 임베딩 → Pinecone 색인."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="PDF 파일만 업로드 가능합니다.")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="파일 크기가 50MB를 초과합니다.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        text = extract_text_from_pdf(tmp_path)
        chunks = chunk_text(text, file.filename)
        enriched = embed_chunks(chunks)
        upsert_chunks(enriched)

        return UploadResponse(
            filename=file.filename,
            chunks_created=len(enriched),
            status="success"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"처리 중 오류: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
