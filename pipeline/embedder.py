"""Google gemini-embedding-001 모델로 텍스트 임베딩 생성."""
import os
import time
from typing import List, Dict, Any
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

EMBEDDING_MODEL = "gemini-embedding-001"
OUTPUT_DIM = 768  # Pinecone 인덱스 차원과 일치
BATCH_SIZE = 50


def embed_single(text: str) -> List[float]:
    """단일 텍스트 임베딩 (retrieval_document)."""
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=OUTPUT_DIM,
        ),
    )
    return result.embeddings[0].values


def embed_query(query: str) -> List[float]:
    """검색 쿼리 임베딩 (retrieval_query)."""
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=OUTPUT_DIM,
        ),
    )
    return result.embeddings[0].values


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
                print(f"  [WARN] 임베딩 실패: {e} - 스킵")

        if i + BATCH_SIZE < len(chunks):
            time.sleep(1)

    print(f"[DONE] {len(enriched)}/{len(chunks)}개 임베딩 완료")
    return enriched
