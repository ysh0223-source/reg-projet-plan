# RAG 기반 AI 용어 & 트렌드 검색 서비스 — 구현 계획서

> **Claude Code 전용 실행 계획서**
> 이 문서를 Claude Code에 붙여넣으면 전체 프로젝트를 단계별로 구현할 수 있습니다.
> 각 Phase는 독립적으로 실행 가능하며, 순서대로 진행하는 것을 권장합니다.

---

## 목차

1. [개요 / 기술 스택 / 디렉토리 구조](#1-개요--기술-스택--디렉토리-구조)
2. [환경 설정](#2-환경-설정)
3. [데이터 파이프라인](#3-데이터-파이프라인)
4. [RAG 검색 엔진](#4-rag-검색-엔진)
5. [API 서버 및 웹 UI](#5-api-서버-및-웹-ui)
6. [품질 검증 (RAGAS)](#6-품질-검증-ragas)

---

## 1. 개요 / 기술 스택 / 디렉토리 구조

### 서비스 개요

- **목적**: AI 관련 PDF 문서를 벡터 DB에 색인하고, 사용자 질문에 대해 관련 문서를 검색해 Gemini가 한국어로 답변하는 RAG 서비스
- **핵심 흐름**: PDF 업로드 → 청킹 & 임베딩 → Pinecone 저장 → 사용자 질문 → 유사 청크 검색 → Gemini 답변 생성 → 웹 UI 출력

### 기술 스택

| 레이어 | 기술 | 역할 |
|---|---|---|
| Embedding & Vector DB | Pinecone | 벡터 저장 / 유사도 검색 |
| LLM | Gemini 1.5 Flash (gemini-1.5-flash) | 답변 생성 |
| Embedding 모델 | `models/text-embedding-004` (Google) | 텍스트 → 벡터 변환 |
| 오케스트레이션 | LangChain | RAG 파이프라인 구성 |
| 백엔드 | FastAPI + Uvicorn | REST API 서버 |
| 프론트엔드 | Vanilla JS + HTML/CSS | 웹 UI |
| 품질 평가 | RAGAS | RAG 검색 품질 측정 |
| PDF 처리 | PyMuPDF (fitz) | PDF 텍스트 추출 |

### 디렉토리 구조

```
rag-ai-search/
├── .env                          # API 키 (git ignore)
├── .gitignore
├── requirements.txt
├── README.md
│
├── data/
│   └── pdfs/                     # 원본 PDF 파일 저장 위치
│
├── pipeline/
│   ├── __init__.py
│   ├── pdf_loader.py             # PDF 텍스트 추출 및 청킹
│   ├── embedder.py               # 텍스트 임베딩 생성
│   └── indexer.py                # Pinecone 업서트 (색인)
│
├── rag/
│   ├── __init__.py
│   ├── retriever.py              # Pinecone 유사도 검색
│   ├── generator.py              # Gemini 답변 생성
│   └── chain.py                  # LangChain RAG 파이프라인
│
├── api/
│   ├── __init__.py
│   ├── main.py                   # FastAPI 앱 진입점
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── search.py             # POST /search 엔드포인트
│   │   └── upload.py             # POST /upload 엔드포인트
│   └── schemas.py                # Pydantic 요청/응답 모델
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── evaluation/
│   ├── __init__.py
│   ├── test_dataset.py           # 평가용 QA 데이터셋 생성
│   └── ragas_eval.py             # RAGAS 평가 실행
│
└── scripts/
    ├── run_pipeline.py           # 파이프라인 일괄 실행 스크립트
    └── run_eval.py               # 평가 실행 스크립트
```

---

## 2. 환경 설정

### Phase 2-1: 프로젝트 초기화

```bash
# 프로젝트 디렉토리 생성
mkdir rag-ai-search && cd rag-ai-search

# 디렉토리 구조 생성
mkdir -p data/pdfs pipeline rag api/routes frontend evaluation scripts

# Python 가상환경 생성 및 활성화
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# touch __init__.py 파일 생성
touch pipeline/__init__.py rag/__init__.py api/__init__.py api/routes/__init__.py evaluation/__init__.py
```

### Phase 2-2: 의존성 설치

```bash
# requirements.txt 생성
cat > requirements.txt << 'EOF'
# Core
fastapi==0.111.0
uvicorn[standard]==0.30.1
python-multipart==0.0.9
python-dotenv==1.0.1

# LangChain & Pinecone
langchain==0.2.6
langchain-google-genai==1.0.6
langchain-pinecone==0.1.1
pinecone-client==4.1.0

# Gemini
google-generativeai==0.7.2

# PDF 처리
PyMuPDF==1.24.5

# 평가
ragas==0.1.14
datasets==2.20.0

# 유틸리티
tqdm==4.66.4
pandas==2.2.2
EOF

pip install -r requirements.txt
```

### Phase 2-3: 환경변수 설정

```bash
# .env 파일 생성
cat > .env << 'EOF'
# Pinecone
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=ai-terms-index
PINECONE_ENVIRONMENT=us-east-1

# Google Gemini
GOOGLE_API_KEY=your_google_api_key_here

# 앱 설정
CHUNK_SIZE=800
CHUNK_OVERLAP=100
TOP_K=5
MAX_TOKENS=2048
EOF

# .gitignore 생성
cat > .gitignore << 'EOF'
.env
.venv/
__pycache__/
*.pyc
*.pyo
data/pdfs/*.pdf
evaluation/results/
EOF
```

**API 키 발급 안내:**
- **Pinecone**: https://app.pinecone.io → Projects → API Keys → Free 플랜으로 시작
  - Index 생성: Dimension=768 (text-embedding-004 기준), Metric=cosine
- **Google AI Studio**: https://aistudio.google.com/app/apikey → "Create API key"

### Phase 2-4: Pinecone 인덱스 초기화 코드

```python
# scripts/init_pinecone.py
"""Pinecone 인덱스를 초기 생성하는 스크립트. 최초 1회만 실행."""
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

def init_index():
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = os.getenv("PINECONE_INDEX_NAME", "ai-terms-index")

    existing = [idx.name for idx in pc.list_indexes()]
    if index_name in existing:
        print(f"[INFO] 인덱스 '{index_name}' 이미 존재함. 스킵.")
        return

    pc.create_index(
        name=index_name,
        dimension=768,                      # text-embedding-004 출력 차원
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region=os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
        )
    )
    print(f"[OK] 인덱스 '{index_name}' 생성 완료.")

if __name__ == "__main__":
    init_index()
```

```bash
# 인덱스 초기화 실행 (최초 1회)
python scripts/init_pinecone.py
```

---

## 3. 데이터 파이프라인

### Phase 3-1: PDF 로더 & 청킹

```python
# pipeline/pdf_loader.py
"""PDF에서 텍스트를 추출하고, 청크로 분할합니다."""
import os
import re
from pathlib import Path
from typing import List, Dict, Any
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()


def extract_text_from_pdf(pdf_path: str) -> str:
    """PyMuPDF로 PDF에서 텍스트 추출. 빈 페이지와 헤더/푸터 노이즈 제거."""
    doc = fitz.open(pdf_path)
    pages_text = []

    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        # 빈 줄 3개 이상 → 2개로 압축
        text = re.sub(r'\n{3,}', '\n\n', text)
        # 페이지 번호 단독 줄 제거 (예: "\n42\n")
        text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
        if text.strip():
            pages_text.append(f"[Page {page_num + 1}]\n{text.strip()}")

    doc.close()
    return "\n\n".join(pages_text)


def chunk_text(text: str, source: str) -> List[Dict[str, Any]]:
    """텍스트를 청크로 분할하고 메타데이터 첨부."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(os.getenv("CHUNK_SIZE", 800)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 100)),
        separators=["\n\n", "\n", "。", ".", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_text(text)
    filename = Path(source).stem

    return [
        {
            "text": chunk,
            "metadata": {
                "source": filename,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "char_count": len(chunk),
            }
        }
        for i, chunk in enumerate(chunks)
        if chunk.strip()
    ]


def load_pdfs_from_dir(pdf_dir: str = "data/pdfs") -> List[Dict[str, Any]]:
    """디렉토리의 모든 PDF를 로드하고 청킹."""
    pdf_files = list(Path(pdf_dir).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"[ERROR] {pdf_dir} 에 PDF 파일이 없습니다.")

    all_chunks = []
    for pdf_path in pdf_files:
        print(f"[LOAD] {pdf_path.name} 처리 중...")
        text = extract_text_from_pdf(str(pdf_path))
        chunks = chunk_text(text, str(pdf_path))
        all_chunks.extend(chunks)
        print(f"  → {len(chunks)}개 청크 생성")

    print(f"[DONE] 총 {len(all_chunks)}개 청크 / {len(pdf_files)}개 PDF")
    return all_chunks


if __name__ == "__main__":
    chunks = load_pdfs_from_dir()
    print(chunks[0])  # 첫 번째 청크 확인
```

### Phase 3-2: 임베딩 생성

```python
# pipeline/embedder.py
"""Google text-embedding-004 모델로 텍스트 임베딩 생성."""
import os
import time
from typing import List, Dict, Any
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

EMBEDDING_MODEL = "models/text-embedding-004"
BATCH_SIZE = 50  # API 제한 고려


def embed_single(text: str) -> List[float]:
    """단일 텍스트 임베딩."""
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
        task_type="retrieval_document",
    )
    return result["embedding"]


def embed_query(query: str) -> List[float]:
    """검색 쿼리 임베딩 (task_type 다름)."""
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=query,
        task_type="retrieval_query",
    )
    return result["embedding"]


def embed_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """청크 리스트에 임베딩 추가. API rate limit 방지를 위해 배치 처리."""
    enriched = []

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        print(f"[EMBED] 배치 {i // BATCH_SIZE + 1} ({len(batch)}개) 임베딩 중...")

        for chunk in batch:
            try:
                embedding = embed_single(chunk["text"])
                enriched.append({**chunk, "embedding": embedding})
            except Exception as e:
                print(f"  [WARN] 임베딩 실패: {e} — 스킵")

        # Rate limit 방지: 배치마다 1초 대기
        if i + BATCH_SIZE < len(chunks):
            time.sleep(1)

    print(f"[DONE] {len(enriched)}/{len(chunks)}개 임베딩 완료")
    return enriched
```

### Phase 3-3: Pinecone 색인(업서트)

```python
# pipeline/indexer.py
"""임베딩된 청크를 Pinecone에 업서트합니다."""
import os
import hashlib
from typing import List, Dict, Any
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()


def get_pinecone_index():
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    return pc.Index(os.getenv("PINECONE_INDEX_NAME", "ai-terms-index"))


def make_vector_id(source: str, chunk_index: int) -> str:
    """소스 파일명 + 청크 인덱스로 결정적(deterministic) ID 생성."""
    raw = f"{source}_{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()


def upsert_chunks(enriched_chunks: List[Dict[str, Any]], batch_size: int = 100):
    """Pinecone에 벡터 업서트. 중복 ID는 자동으로 덮어씀."""
    index = get_pinecone_index()

    vectors = []
    for chunk in enriched_chunks:
        vec_id = make_vector_id(
            chunk["metadata"]["source"],
            chunk["metadata"]["chunk_index"]
        )
        vectors.append({
            "id": vec_id,
            "values": chunk["embedding"],
            "metadata": {
                **chunk["metadata"],
                "text": chunk["text"],  # 검색 결과에서 원문 반환을 위해 저장
            }
        })

    # 배치 업서트
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i: i + batch_size]
        index.upsert(vectors=batch)
        print(f"[UPSERT] {i + len(batch)}/{len(vectors)} 업서트 완료")

    stats = index.describe_index_stats()
    print(f"[DONE] 인덱스 총 벡터 수: {stats['total_vector_count']}")


def clear_index():
    """인덱스 전체 초기화 (재색인 시 사용)."""
    index = get_pinecone_index()
    index.delete(delete_all=True)
    print("[WARN] 인덱스 전체 삭제 완료.")
```

### Phase 3-4: 파이프라인 통합 실행 스크립트

```python
# scripts/run_pipeline.py
"""PDF 로드 → 임베딩 → Pinecone 색인 전체 파이프라인 실행."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import argparse
from pipeline.pdf_loader import load_pdfs_from_dir
from pipeline.embedder import embed_chunks
from pipeline.indexer import upsert_chunks, clear_index


def main():
    parser = argparse.ArgumentParser(description="RAG 데이터 파이프라인 실행")
    parser.add_argument("--pdf-dir", default="data/pdfs", help="PDF 디렉토리 경로")
    parser.add_argument("--clear", action="store_true", help="색인 전 Pinecone 인덱스 초기화")
    args = parser.parse_args()

    if args.clear:
        confirm = input("[WARN] 인덱스를 초기화합니다. 계속하시겠습니까? (yes/no): ")
        if confirm.lower() == "yes":
            clear_index()

    print("\n=== STEP 1: PDF 로드 및 청킹 ===")
    chunks = load_pdfs_from_dir(args.pdf_dir)

    print("\n=== STEP 2: 임베딩 생성 ===")
    enriched = embed_chunks(chunks)

    print("\n=== STEP 3: Pinecone 업서트 ===")
    upsert_chunks(enriched)

    print("\n=== 파이프라인 완료 ===")


if __name__ == "__main__":
    main()
```

```bash
# PDF를 data/pdfs/ 디렉토리에 복사한 후 실행
cp /path/to/your/*.pdf data/pdfs/

# 파이프라인 실행
python scripts/run_pipeline.py

# 인덱스 초기화 후 재색인
python scripts/run_pipeline.py --clear
```

---

## 4. RAG 검색 엔진

### Phase 4-1: Retriever (Pinecone 검색)

```python
# rag/retriever.py
"""사용자 쿼리와 유사한 청크를 Pinecone에서 검색."""
import os
from typing import List, Dict, Any
from pinecone import Pinecone
from pipeline.embedder import embed_query
from dotenv import load_dotenv

load_dotenv()


class PineconeRetriever:
    def __init__(self):
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index = pc.Index(os.getenv("PINECONE_INDEX_NAME", "ai-terms-index"))
        self.top_k = int(os.getenv("TOP_K", 5))

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        쿼리 임베딩 후 Pinecone에서 유사 청크 검색.
        반환: [{"text": str, "score": float, "metadata": dict}, ...]
        """
        k = top_k or self.top_k
        query_vector = embed_query(query)

        results = self.index.query(
            vector=query_vector,
            top_k=k,
            include_metadata=True,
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


# 모듈 단독 테스트
if __name__ == "__main__":
    retriever = PineconeRetriever()
    results = retriever.retrieve("트랜스포머 어텐션 메커니즘이란?")
    for r in results:
        print(f"[{r['score']}] {r['metadata']['source']} — {r['text'][:100]}...")
```

### Phase 4-2: Generator (Gemini 답변 생성)

```python
# rag/generator.py
"""검색된 컨텍스트를 기반으로 Gemini가 한국어 답변 생성."""
import os
import google.generativeai as genai
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

SYSTEM_PROMPT = """당신은 AI 기술 전문가입니다. 
제공된 참고 문서를 바탕으로 사용자의 질문에 한국어로 명확하고 정확하게 답변하세요.

답변 규칙:
1. 반드시 제공된 참고 문서의 내용을 근거로 답변하세요.
2. 문서에 없는 내용은 "제공된 문서에서 해당 내용을 찾을 수 없습니다."라고 명시하세요.
3. 전문 용어는 한국어로 먼저 설명하고 필요시 영문 병기하세요.
4. 답변은 명확한 구조(개념 설명 → 핵심 내용 → 활용 예시 순)로 작성하세요.
5. 출처 문서명을 답변 마지막에 [출처: ...] 형식으로 표기하세요."""


class GeminiGenerator:
    def __init__(self):
        self.model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            system_instruction=SYSTEM_PROMPT,
            generation_config=genai.GenerationConfig(
                max_output_tokens=int(os.getenv("MAX_TOKENS", 2048)),
                temperature=0.2,       # 사실 기반 답변 → 낮은 temperature
                top_p=0.8,
            )
        )

    def generate(self, query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        컨텍스트와 쿼리를 결합해 Gemini 답변 생성.
        반환: {"answer": str, "sources": list}
        """
        if not contexts:
            return {
                "answer": "관련 문서를 찾을 수 없습니다. 다른 검색어를 시도해보세요.",
                "sources": []
            }

        # 컨텍스트 포맷팅
        context_text = "\n\n---\n\n".join([
            f"[문서: {ctx['metadata']['source']}]\n{ctx['text']}"
            for ctx in contexts
        ])

        prompt = f"""## 참고 문서
{context_text}

## 질문
{query}

위 참고 문서를 기반으로 질문에 답변해주세요."""

        response = self.model.generate_content(prompt)
        sources = list({ctx["metadata"]["source"] for ctx in contexts})

        return {
            "answer": response.text,
            "sources": sources,
        }
```

### Phase 4-3: LangChain RAG 체인 통합

```python
# rag/chain.py
"""LangChain을 활용한 RAG 파이프라인 통합 체인."""
from typing import Dict, Any
from rag.retriever import PineconeRetriever
from rag.generator import GeminiGenerator


class RAGChain:
    """검색(Retrieve) → 보강(Augment) → 생성(Generate) 통합 파이프라인."""

    def __init__(self):
        self.retriever = PineconeRetriever()
        self.generator = GeminiGenerator()

    def invoke(self, query: str, top_k: int = None) -> Dict[str, Any]:
        """
        RAG 전체 파이프라인 실행.
        반환:
            answer: str          — Gemini 생성 답변
            sources: list        — 출처 문서 목록
            contexts: list       — 검색된 컨텍스트 청크 목록
            query: str           — 원본 질문
        """
        # 1. 관련 청크 검색
        contexts = self.retriever.retrieve(query, top_k=top_k)

        # 2. LLM 답변 생성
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


# 단독 테스트
if __name__ == "__main__":
    chain = RAGChain()
    result = chain.invoke("RAG(Retrieval-Augmented Generation)란 무엇인가요?")
    print("=== 답변 ===")
    print(result["answer"])
    print("\n=== 출처 ===")
    print(result["sources"])
    print("\n=== 검색된 청크 수 ===")
    print(len(result["contexts"]))
```

---

## 5. API 서버 및 웹 UI

### Phase 5-1: Pydantic 스키마 정의

```python
# api/schemas.py
"""FastAPI 요청/응답 Pydantic 모델."""
from pydantic import BaseModel, Field
from typing import List, Optional


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500, description="검색 질문")
    top_k: Optional[int] = Field(default=5, ge=1, le=20, description="검색 결과 수")


class ContextItem(BaseModel):
    text: str
    score: float
    source: str


class SearchResponse(BaseModel):
    query: str
    answer: str
    sources: List[str]
    contexts: List[ContextItem]


class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    status: str


class HealthResponse(BaseModel):
    status: str
    index_vector_count: int
```

### Phase 5-2: 검색 라우터

```python
# api/routes/search.py
"""POST /api/search 엔드포인트."""
from fastapi import APIRouter, HTTPException
from api.schemas import SearchRequest, SearchResponse
from rag.chain import RAGChain

router = APIRouter()
_chain: RAGChain = None  # 앱 시작 시 초기화 (싱글턴)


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
        result = chain.invoke(request.query, top_k=request.top_k)
        return SearchResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"검색 중 오류 발생: {str(e)}")
```

### Phase 5-3: 파일 업로드 라우터

```python
# api/routes/upload.py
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

    try:
        # 임시 파일에 저장 후 처리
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
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
```

### Phase 5-4: FastAPI 메인 앱

```python
# api/main.py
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

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 운영 환경에서는 도메인 제한 필요
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# API 라우터 등록
app.include_router(search_router, prefix="/api")
app.include_router(upload_router, prefix="/api")

# 정적 파일 서빙 (프론트엔드)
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
```

### Phase 5-5: 웹 UI (프론트엔드)

```html
<!-- frontend/index.html -->
<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI 용어 & 트렌드 검색</title>
  <link rel="stylesheet" href="/static/style.css" />
</head>
<body>
  <div id="app">
    <header>
      <h1>🤖 AI 용어 &amp; 트렌드 검색</h1>
      <p class="subtitle">PDF 문서 기반 RAG 검색 서비스 · Powered by Gemini + Pinecone</p>
      <div id="health-badge">연결 확인 중...</div>
    </header>

    <main>
      <!-- 검색 섹션 -->
      <section class="search-section">
        <div class="search-box">
          <input
            type="text"
            id="query-input"
            placeholder="AI 용어나 개념을 질문하세요 (예: 트랜스포머 어텐션 메커니즘이란?)"
            autocomplete="off"
          />
          <div class="search-controls">
            <label>
              검색 결과 수:
              <select id="top-k-select">
                <option value="3">3개</option>
                <option value="5" selected>5개</option>
                <option value="10">10개</option>
              </select>
            </label>
            <button id="search-btn">검색</button>
          </div>
        </div>
        <div class="example-queries">
          <span>예시 질문:</span>
          <button class="ex-btn">RAG란 무엇인가요?</button>
          <button class="ex-btn">파인튜닝과 RAG의 차이점</button>
          <button class="ex-btn">멀티모달 AI 최신 트렌드</button>
          <button class="ex-btn">벡터 데이터베이스 동작 원리</button>
        </div>
      </section>

      <!-- PDF 업로드 섹션 -->
      <section class="upload-section">
        <label for="pdf-upload" class="upload-label">
          📄 PDF 추가 색인
          <input type="file" id="pdf-upload" accept=".pdf" hidden />
        </label>
        <span id="upload-status"></span>
      </section>

      <!-- 결과 섹션 -->
      <section id="result-section" class="result-section hidden">
        <div id="loading" class="loading hidden">
          <div class="spinner"></div>
          <span>검색 및 답변 생성 중...</span>
        </div>

        <div id="answer-card" class="answer-card hidden">
          <div class="answer-header">
            <h2>💡 답변</h2>
            <span id="query-echo" class="query-echo"></span>
          </div>
          <div id="answer-text" class="answer-text"></div>
          <div id="sources-list" class="sources-list"></div>
        </div>

        <div id="contexts-section" class="contexts-section hidden">
          <button id="toggle-contexts" class="toggle-btn">▼ 검색된 원문 컨텍스트 보기</button>
          <div id="contexts-list" class="contexts-list hidden"></div>
        </div>
      </section>
    </main>
  </div>
  <script src="/static/app.js"></script>
</body>
</html>
```

```css
/* frontend/style.css */
:root {
  --primary: #4f46e5;
  --primary-light: #818cf8;
  --bg: #0f172a;
  --surface: #1e293b;
  --surface-2: #334155;
  --text: #f1f5f9;
  --text-muted: #94a3b8;
  --border: #334155;
  --success: #22c55e;
  --error: #ef4444;
  --radius: 12px;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

body {
  font-family: 'Segoe UI', 'Noto Sans KR', sans-serif;
  background: var(--bg);
  color: var(--text);
  min-height: 100vh;
  padding: 24px 16px;
}

#app { max-width: 860px; margin: 0 auto; }

header {
  text-align: center;
  margin-bottom: 32px;
}
header h1 { font-size: 2rem; font-weight: 700; margin-bottom: 8px; }
.subtitle { color: var(--text-muted); font-size: 0.9rem; margin-bottom: 12px; }

#health-badge {
  display: inline-block;
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 0.8rem;
  background: var(--surface-2);
  color: var(--text-muted);
}
#health-badge.ok { background: #14532d; color: var(--success); }
#health-badge.error { background: #450a0a; color: var(--error); }

.search-section { margin-bottom: 16px; }

.search-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px;
}

#query-input {
  width: 100%;
  background: transparent;
  border: none;
  outline: none;
  color: var(--text);
  font-size: 1rem;
  padding: 8px 0;
  margin-bottom: 12px;
}
#query-input::placeholder { color: var(--text-muted); }

.search-controls {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 12px;
}

.search-controls label {
  color: var(--text-muted);
  font-size: 0.85rem;
  display: flex;
  align-items: center;
  gap: 6px;
}

select {
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text);
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 0.85rem;
}

button#search-btn {
  background: var(--primary);
  color: white;
  border: none;
  border-radius: 8px;
  padding: 8px 24px;
  font-size: 0.95rem;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.2s;
}
button#search-btn:hover { background: #4338ca; }
button#search-btn:disabled { opacity: 0.5; cursor: not-allowed; }

.example-queries {
  margin-top: 12px;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  font-size: 0.8rem;
  color: var(--text-muted);
}
.ex-btn {
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--primary-light);
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 0.8rem;
  cursor: pointer;
  transition: all 0.2s;
}
.ex-btn:hover { background: var(--surface-2); border-color: var(--primary-light); }

.upload-section {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 24px;
}
.upload-label {
  background: var(--surface);
  border: 1px dashed var(--border);
  border-radius: 8px;
  padding: 8px 20px;
  cursor: pointer;
  font-size: 0.85rem;
  color: var(--text-muted);
  transition: all 0.2s;
}
.upload-label:hover { border-color: var(--primary-light); color: var(--primary-light); }
#upload-status { font-size: 0.85rem; color: var(--text-muted); }

.result-section { margin-top: 8px; }

.loading {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 24px;
  color: var(--text-muted);
}
.spinner {
  width: 24px; height: 24px;
  border: 3px solid var(--surface-2);
  border-top-color: var(--primary);
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }

.answer-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 24px;
  margin-bottom: 16px;
}
.answer-header {
  display: flex;
  align-items: baseline;
  gap: 12px;
  margin-bottom: 16px;
  flex-wrap: wrap;
}
.answer-header h2 { font-size: 1.1rem; }
.query-echo {
  font-size: 0.85rem;
  color: var(--text-muted);
  background: var(--surface-2);
  padding: 2px 10px;
  border-radius: 999px;
}
.answer-text {
  line-height: 1.8;
  white-space: pre-wrap;
  font-size: 0.95rem;
}
.sources-list {
  margin-top: 16px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
  font-size: 0.8rem;
  color: var(--text-muted);
}
.source-tag {
  display: inline-block;
  background: var(--surface-2);
  border-radius: 4px;
  padding: 2px 8px;
  margin: 2px 4px 2px 0;
}

.toggle-btn {
  background: transparent;
  border: 1px solid var(--border);
  color: var(--text-muted);
  border-radius: 8px;
  padding: 8px 16px;
  cursor: pointer;
  font-size: 0.85rem;
  width: 100%;
  text-align: left;
  transition: all 0.2s;
}
.toggle-btn:hover { border-color: var(--primary-light); color: var(--primary-light); }

.contexts-list { margin-top: 12px; display: flex; flex-direction: column; gap: 10px; }

.context-item {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px;
  font-size: 0.82rem;
}
.context-meta {
  display: flex;
  justify-content: space-between;
  margin-bottom: 8px;
  color: var(--text-muted);
  font-size: 0.75rem;
}
.score-badge {
  background: var(--surface-2);
  padding: 1px 8px;
  border-radius: 4px;
}
.score-badge.high { color: var(--success); }
.score-badge.mid  { color: #facc15; }
.score-badge.low  { color: var(--text-muted); }

.context-text { line-height: 1.6; color: #cbd5e1; }

.hidden { display: none !important; }
```

```javascript
// frontend/app.js
const API_BASE = '/api';

// ── 초기화 ──────────────────────────────────────────────
async function checkHealth() {
  const badge = document.getElementById('health-badge');
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();
    if (data.status === 'ok') {
      badge.textContent = `✅ 연결됨 · 벡터 ${data.index_vector_count.toLocaleString()}개`;
      badge.className = 'ok';
    } else {
      badge.textContent = `⚠️ ${data.status}`;
      badge.className = 'error';
    }
  } catch {
    badge.textContent = '❌ 서버 연결 실패';
    badge.className = 'error';
  }
}

// ── 검색 ────────────────────────────────────────────────
async function runSearch(query) {
  const topK = parseInt(document.getElementById('top-k-select').value, 10);
  const btn = document.getElementById('search-btn');
  const resultSection = document.getElementById('result-section');
  const loading = document.getElementById('loading');
  const answerCard = document.getElementById('answer-card');
  const contextsSection = document.getElementById('contexts-section');

  if (!query.trim()) return;

  // UI 상태 전환
  btn.disabled = true;
  resultSection.classList.remove('hidden');
  loading.classList.remove('hidden');
  answerCard.classList.add('hidden');
  contextsSection.classList.add('hidden');

  try {
    const res = await fetch(`${API_BASE}/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, top_k: topK }),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || '검색 실패');
    }

    const data = await res.json();
    renderResult(data);
  } catch (e) {
    document.getElementById('answer-text').textContent = `오류: ${e.message}`;
    answerCard.classList.remove('hidden');
  } finally {
    loading.classList.add('hidden');
    btn.disabled = false;
  }
}

function renderResult(data) {
  // 답변
  document.getElementById('query-echo').textContent = `"${data.query}"`;
  document.getElementById('answer-text').textContent = data.answer;

  // 출처
  const srcEl = document.getElementById('sources-list');
  if (data.sources.length) {
    srcEl.innerHTML = '📚 출처: ' + data.sources
      .map(s => `<span class="source-tag">${s}</span>`)
      .join('');
  } else {
    srcEl.innerHTML = '';
  }

  document.getElementById('answer-card').classList.remove('hidden');

  // 컨텍스트
  if (data.contexts.length) {
    renderContexts(data.contexts);
    document.getElementById('contexts-section').classList.remove('hidden');
  }
}

function renderContexts(contexts) {
  const list = document.getElementById('contexts-list');
  list.innerHTML = contexts.map((ctx, i) => {
    const scoreClass = ctx.score >= 0.8 ? 'high' : ctx.score >= 0.6 ? 'mid' : 'low';
    return `
      <div class="context-item">
        <div class="context-meta">
          <span>📄 ${ctx.source}</span>
          <span class="score-badge ${scoreClass}">유사도 ${(ctx.score * 100).toFixed(1)}%</span>
        </div>
        <div class="context-text">${escapeHtml(ctx.text)}</div>
      </div>`;
  }).join('');
}

// ── PDF 업로드 ───────────────────────────────────────────
async function uploadPdf(file) {
  const status = document.getElementById('upload-status');
  status.textContent = '⏳ 업로드 및 색인 중...';

  const form = new FormData();
  form.append('file', file);

  try {
    const res = await fetch(`${API_BASE}/upload`, { method: 'POST', body: form });
    const data = await res.json();
    if (data.status === 'success') {
      status.textContent = `✅ ${data.filename} — ${data.chunks_created}개 청크 색인 완료`;
      checkHealth();  // 벡터 수 갱신
    } else {
      status.textContent = '❌ 업로드 실패';
    }
  } catch (e) {
    status.textContent = `❌ 오류: ${e.message}`;
  }
}

// ── 이벤트 바인딩 ────────────────────────────────────────
document.getElementById('search-btn').addEventListener('click', () => {
  runSearch(document.getElementById('query-input').value);
});

document.getElementById('query-input').addEventListener('keydown', e => {
  if (e.key === 'Enter') runSearch(e.target.value);
});

document.querySelectorAll('.ex-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const q = btn.textContent;
    document.getElementById('query-input').value = q;
    runSearch(q);
  });
});

document.getElementById('pdf-upload').addEventListener('change', e => {
  const file = e.target.files[0];
  if (file) uploadPdf(file);
});

document.getElementById('toggle-contexts').addEventListener('click', function () {
  const list = document.getElementById('contexts-list');
  list.classList.toggle('hidden');
  this.textContent = list.classList.contains('hidden')
    ? '▼ 검색된 원문 컨텍스트 보기'
    : '▲ 컨텍스트 접기';
});

// ── 유틸 ────────────────────────────────────────────────
function escapeHtml(str) {
  return str
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// 페이지 로드 시 헬스체크
checkHealth();
```

### Phase 5-6: 서버 실행

```bash
# 개발 서버 실행 (핫 리로드)
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# 브라우저에서 접속
# http://localhost:8000

# API 문서 (Swagger UI)
# http://localhost:8000/docs
```

---

## 6. 품질 검증 (RAGAS)

### Phase 6-1: 평가 데이터셋 생성

```python
# evaluation/test_dataset.py
"""RAGAS 평가용 QA 테스트 데이터셋 생성 및 관리."""
from typing import List, Dict

# ──────────────────────────────────────────────────────────
# 평가 데이터셋 (실제 PDF 내용에 맞게 수정 필요)
# 각 항목: question, ground_truth (정답), relevant_contexts (관련 문서 내용)
# ──────────────────────────────────────────────────────────
TEST_QUESTIONS: List[Dict] = [
    {
        "question": "RAG(Retrieval-Augmented Generation)란 무엇인가요?",
        "ground_truth": (
            "RAG는 대규모 언어 모델(LLM)이 응답을 생성할 때 외부 지식 베이스에서 "
            "관련 문서를 검색하여 이를 프롬프트에 포함시키는 기법입니다. "
            "이를 통해 모델의 지식 한계를 극복하고 최신 정보를 반영할 수 있습니다."
        ),
    },
    {
        "question": "트랜스포머(Transformer) 아키텍처의 어텐션 메커니즘이란?",
        "ground_truth": (
            "어텐션 메커니즘은 입력 시퀀스의 각 토큰이 다른 토큰과의 관계를 "
            "동적으로 가중치를 부여하며 처리하는 방식입니다. "
            "셀프 어텐션(Self-Attention)을 통해 문맥 전체를 병렬로 처리할 수 있습니다."
        ),
    },
    {
        "question": "파인튜닝(Fine-tuning)과 RAG의 차이점은 무엇인가요?",
        "ground_truth": (
            "파인튜닝은 사전 학습된 모델을 특정 도메인 데이터로 재훈련하여 가중치를 업데이트하는 방식입니다. "
            "반면 RAG는 모델 가중치를 변경하지 않고 검색을 통해 실시간으로 외부 지식을 활용합니다. "
            "RAG는 지식 업데이트가 용이하고 환각(hallucination)을 줄이는 데 효과적입니다."
        ),
    },
    {
        "question": "벡터 데이터베이스의 동작 원리는?",
        "ground_truth": (
            "벡터 데이터베이스는 텍스트, 이미지 등을 고차원 벡터(임베딩)로 변환하여 저장하고, "
            "코사인 유사도나 내적 등의 수학적 거리 측도로 유사한 벡터를 빠르게 검색합니다. "
            "ANN(Approximate Nearest Neighbor) 알고리즘을 사용해 대규모 벡터를 효율적으로 검색합니다."
        ),
    },
    {
        "question": "LLM의 환각(Hallucination) 문제란?",
        "ground_truth": (
            "환각은 LLM이 사실에 근거하지 않은 그럴듯한 내용을 생성하는 현상입니다. "
            "모델이 학습 데이터에서 패턴을 학습하지만 실제 사실 관계를 검증하지 않아 발생합니다. "
            "RAG, 사실 검증, RLHF 등이 환각 감소에 활용됩니다."
        ),
    },
]


def get_test_dataset() -> List[Dict]:
    """테스트 데이터셋 반환."""
    return TEST_QUESTIONS
```

### Phase 6-2: RAGAS 평가 실행

```python
# evaluation/ragas_eval.py
"""RAGAS 기반 RAG 파이프라인 품질 평가."""
import os
import json
import datetime
from typing import List, Dict
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,           # 답변이 컨텍스트에 충실한가
    answer_relevancy,       # 답변이 질문과 관련 있는가
    context_recall,         # 필요한 컨텍스트가 검색됐는가
    context_precision,      # 검색된 컨텍스트가 적절한가
)
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from rag.chain import RAGChain
from evaluation.test_dataset import get_test_dataset
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = "evaluation/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_rag_on_dataset(test_data: List[Dict]) -> List[Dict]:
    """테스트 데이터셋에 RAG 파이프라인 실행."""
    chain = RAGChain()
    results = []

    print(f"[EVAL] {len(test_data)}개 질문으로 RAG 실행 중...")
    for i, item in enumerate(test_data):
        print(f"  [{i+1}/{len(test_data)}] {item['question'][:50]}...")
        result = chain.invoke(item["question"])
        results.append({
            "question": item["question"],
            "answer": result["answer"],
            "contexts": [ctx["text"] for ctx in result["contexts"]],
            "ground_truth": item["ground_truth"],
        })

    return results


def build_ragas_dataset(results: List[Dict]) -> Dataset:
    """RAGAS 평가용 HuggingFace Dataset 구성."""
    return Dataset.from_dict({
        "question":     [r["question"] for r in results],
        "answer":       [r["answer"] for r in results],
        "contexts":     [r["contexts"] for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    })


def run_evaluation() -> Dict:
    """RAGAS 평가 실행 및 결과 저장."""
    test_data = get_test_dataset()
    rag_results = run_rag_on_dataset(test_data)

    # RAGAS LLM / Embeddings 설정 (Gemini 사용)
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    dataset = build_ragas_dataset(rag_results)

    print("\n[EVAL] RAGAS 평가 실행 중 (수 분 소요될 수 있습니다)...")
    score = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=llm,
        embeddings=embeddings,
    )

    # 결과 정리
    score_dict = score.to_pandas().mean(numeric_only=True).to_dict()
    report = {
        "timestamp": datetime.datetime.now().isoformat(),
        "num_questions": len(test_data),
        "metrics": {
            "faithfulness":       round(score_dict.get("faithfulness", 0), 4),
            "answer_relevancy":   round(score_dict.get("answer_relevancy", 0), 4),
            "context_recall":     round(score_dict.get("context_recall", 0), 4),
            "context_precision":  round(score_dict.get("context_precision", 0), 4),
        },
        "details": rag_results,
    }

    # JSON 저장
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUTPUT_DIR, f"ragas_result_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report, out_path


def print_report(report: Dict):
    """평가 결과 콘솔 출력."""
    print("\n" + "=" * 60)
    print("  RAGAS 평가 결과")
    print("=" * 60)
    m = report["metrics"]
    items = [
        ("Faithfulness (충실도)",    m["faithfulness"],      "답변이 컨텍스트에 근거하는 정도"),
        ("Answer Relevancy (관련성)", m["answer_relevancy"],  "답변이 질문에 적합한 정도"),
        ("Context Recall (재현율)",  m["context_recall"],    "필요한 컨텍스트가 검색된 정도"),
        ("Context Precision (정밀도)",m["context_precision"], "검색 컨텍스트의 정확도"),
    ]
    for name, val, desc in items:
        bar = "█" * int(val * 20)
        print(f"  {name:<28} {val:.4f}  {bar:<20} {desc}")
    avg = sum(m.values()) / len(m)
    print(f"  {'평균 점수':<28} {avg:.4f}")
    print("=" * 60)

    print("\n📋 질문별 상세 결과:")
    for i, detail in enumerate(report["details"]):
        print(f"\n  [{i+1}] {detail['question']}")
        print(f"  💬 {detail['answer'][:120]}...")
        print(f"  📄 컨텍스트 {len(detail['contexts'])}개 검색됨")
```

### Phase 6-3: 평가 실행 스크립트

```python
# scripts/run_eval.py
"""RAGAS 평가 실행 스크립트."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluation.ragas_eval import run_evaluation, print_report

if __name__ == "__main__":
    report, out_path = run_evaluation()
    print_report(report)
    print(f"\n💾 결과 저장: {out_path}")
```

```bash
# 평가 실행
python scripts/run_eval.py
```

### Phase 6-4: 평가 지표 해석 기준

```
RAGAS 지표 해석 가이드
──────────────────────────────────────────────────────
지표                  | 0.8 이상 | 0.6~0.8  | 0.6 미만
──────────────────────────────────────────────────────
Faithfulness          | 우수     | 보통     | 환각 의심
Answer Relevancy      | 우수     | 보통     | 주제 이탈
Context Recall        | 우수     | 보통     | top_k 증가 고려
Context Precision     | 우수     | 보통     | 청크 크기 조정
──────────────────────────────────────────────────────

점수 개선 방법:
- Faithfulness ↓  → temperature 낮춤 (0.1), 시스템 프롬프트 강화
- Answer Relevancy ↓  → 프롬프트 개선, 쿼리 리라이팅 추가
- Context Recall ↓  → TOP_K 값 증가 (5→10), 청크 크기 축소
- Context Precision ↓  → 청크 크기 증가, 청크 오버랩 조정
```

---

## 전체 실행 순서 요약

```bash
# 1. 환경 설정
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# .env 파일에 PINECONE_API_KEY, GOOGLE_API_KEY 입력

# 2. Pinecone 인덱스 생성 (최초 1회)
python scripts/init_pinecone.py

# 3. PDF 배치 및 파이프라인 실행
cp /your/pdfs/*.pdf data/pdfs/
python scripts/run_pipeline.py

# 4. API 서버 실행
uvicorn api.main:app --reload --port 8000

# 5. 브라우저에서 확인
# http://localhost:8000

# 6. 품질 평가 (선택)
python scripts/run_eval.py
```

---

## 트러블슈팅

| 증상 | 원인 | 해결 방법 |
|------|------|-----------|
| `PINECONE_API_KEY not found` | .env 미로드 | `load_dotenv()` 호출 확인 |
| `ResourceExhausted: 429` | Gemini API Rate limit | `time.sleep(1)` 배치 사이 적용 |
| 임베딩 차원 불일치 | 인덱스 dimension 오설정 | Pinecone 인덱스 `dimension=768` 확인 |
| 검색 결과 score 낮음 | 청크 크기 부적절 | CHUNK_SIZE 400~600으로 조정 |
| PDF 텍스트 추출 실패 | 스캔 PDF (이미지) | OCR 툴 추가 (pytesseract) 필요 |
| CORS 오류 | 프론트-백엔드 포트 불일치 | `allow_origins=["*"]` 또는 포트 통일 |
