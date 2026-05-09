"""PDF에서 텍스트를 추출하고, 청크로 분할합니다."""
import os
import re
from pathlib import Path
from typing import List, Dict, Any
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()


def extract_text_from_pdf(pdf_path: str) -> str:
    """PyMuPDF로 PDF에서 텍스트 추출. 빈 페이지와 헤더/푸터 노이즈 제거."""
    doc = fitz.open(pdf_path)
    pages_text = []

    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        text = re.sub(r'\n{3,}', '\n\n', text)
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
    print(chunks[0])
