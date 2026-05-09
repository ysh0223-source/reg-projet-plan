"""Pinecone 인덱스를 초기 생성하는 스크립트. 최초 1회만 실행."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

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
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region=os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
        )
    )
    print(f"[OK] 인덱스 '{index_name}' 생성 완료.")


if __name__ == "__main__":
    init_index()
