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
                "text": chunk["text"],
            }
        })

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
