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
