# AI 용어 & 트렌드 검색 서비스

PDF 문서 기반 RAG(Retrieval-Augmented Generation) 검색 서비스입니다.  
Pinecone 벡터 DB와 Google Gemini를 결합하여 AI 관련 문서에서 정확한 답변을 생성합니다.

---

## 주요 기능

- **자연어 검색**: AI 용어나 개념을 질문하면 관련 문서를 검색해 Gemini가 답변 생성
- **카테고리 필터**: 전체 / 한글 용어 / 기술 가이드 / 비즈니스 리포트 탭으로 검색 범위 제한
- **PDF 추가 색인**: 웹 UI에서 새 PDF를 업로드하면 실시간으로 벡터 인덱스에 추가
- **출처 표시**: 답변에 사용된 문서명과 검색된 원문 컨텍스트 함께 제공

---

## 시스템 구조

```
사용자 질문
    ↓
[FastAPI 서버]
    ↓
[RAG Chain]
  ├─ Retriever: 질문 임베딩 → Pinecone 유사도 검색 → 상위 5개 청크 반환
  └─ Generator: 청크 + 질문 → Gemini → 한국어 답변 생성
    ↓
웹 UI (Vanilla JS)
```

---

## 기술 스택

| 영역 | 기술 |
|------|------|
| LLM | Google Gemini (`gemini-3-flash-preview`) |
| 임베딩 | `gemini-embedding-001` (dimension=768) |
| 벡터 DB | Pinecone (Serverless, cosine similarity) |
| 백엔드 | FastAPI + Python 3.14 |
| PDF 처리 | PyMuPDF + LangChain Text Splitter |
| 프론트엔드 | Vanilla JS / HTML / CSS |
| 품질 평가 | 자체 구현 (evaluate-rag 방법론, Gemini Judge) |

---

## 디렉토리 구조

```
RAG Project/
├── pipeline/           # PDF 처리 파이프라인
│   ├── pdf_loader.py   # PyMuPDF 텍스트 추출 + 청킹
│   ├── embedder.py     # Gemini 임베딩 생성
│   └── indexer.py      # Pinecone 업서트
├── rag/                # RAG 검색 엔진
│   ├── retriever.py    # 벡터 검색 (카테고리 필터 지원)
│   ├── generator.py    # Gemini 답변 생성
│   └── chain.py        # 파이프라인 통합
├── api/                # FastAPI 서버
│   ├── main.py
│   ├── schemas.py
│   └── routes/
│       ├── search.py   # POST /api/search
│       └── upload.py   # POST /api/upload
├── frontend/           # 웹 UI
│   ├── index.html
│   ├── style.css
│   └── app.js
├── evaluation/         # 품질 평가
│   └── rag_eval.py
├── scripts/            # 실행 스크립트
│   ├── init_pinecone.py
│   ├── run_pipeline.py
│   └── run_rag_eval.py
├── data/
│   ├── pdfs/           # PDF 원본 (gitignore)
│   └── reg_project_plan.md
├── .env.example        # 환경변수 템플릿
├── requirements.txt
├── PROJECT_REPORT.md   # 프로젝트 상세 보고서
└── rag_eval_agent_report.md  # 품질 평가 리포트
```

---

## 시작하기

### 1. 사전 준비

- [Pinecone](https://www.pinecone.io/) API 키 및 계정
- [Google AI Studio](https://aistudio.google.com/) API 키
- Python 3.10 이상

### 2. 설치

```bash
# 저장소 클론
git clone https://github.com/ysh0223-source/reg-projet-plan.git
cd reg-projet-plan

# 가상환경 생성 및 활성화
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Mac/Linux

# 패키지 설치
pip install -r requirements.txt
```

### 3. 환경변수 설정

```bash
cp .env.example .env
```

`.env` 파일을 열어 API 키를 입력합니다:

```env
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=ai-terms-index
PINECONE_ENVIRONMENT=us-east-1
GOOGLE_API_KEY=your_google_api_key_here
```

### 4. Pinecone 인덱스 생성

```bash
python scripts/init_pinecone.py
```

### 5. PDF 파이프라인 실행

`data/pdfs/` 폴더에 PDF 파일을 넣고 실행합니다:

```bash
python scripts/run_pipeline.py
```

### 6. 서버 실행

```bash
uvicorn api.main:app --reload --port 8000
```

브라우저에서 `http://localhost:8000` 접속

---

## API 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| `GET` | `/api/health` | 서버 상태 및 벡터 수 확인 |
| `POST` | `/api/search` | RAG 검색 및 답변 생성 |
| `POST` | `/api/upload` | PDF 업로드 및 실시간 색인 |

### 검색 요청 예시

```json
POST /api/search
{
  "query": "RAG란 무엇인가요?",
  "top_k": 5,
  "category": "all"
}
```

**category 옵션**: `all` | `korean_terms` | `tech_guide` | `business_report`

---

## 품질 평가

[evaluate-rag 방법론](https://github.com/hamelsmu/evals-skills/tree/main/skills/evaluate-rag) 기반으로 검색/생성 품질을 자동 평가합니다.

```bash
python scripts/run_rag_eval.py
```

### 최신 평가 결과 (개선 후)

| 지표 | 점수 | 수준 |
|------|------|------|
| Recall@5 | 0.9000 | 매우 우수 |
| MRR | 0.8167 | 우수 |
| NDCG@5 | 0.8381 | 우수 |
| Faithfulness | 0.2000 | 개선 중 |
| Relevance | 1.0000 | 완벽 |

상세 결과는 [rag_eval_agent_report.md](rag_eval_agent_report.md)를 참고하세요.

---

## 색인된 문서

| 카테고리 | 문서 |
|----------|------|
| 한글 용어 | 2025 AI 동향과 이슈로 살펴보는 AI 시대에 꼭 알아야 할 핵심용어 |
| 기술 가이드 | A Practical Guide to Building Agents |
| 기술 가이드 | Startup Technical Guide: AI Agents |
| 기술 가이드 | Google Agent 가이드 |
| 비즈니스 리포트 | AI Report 2025 |
| 비즈니스 리포트 | Google Cloud AI Agent Trends 2026 |
| 비즈니스 리포트 | Google Cloud Future of AI for Startups 2025 |

총 **1,261개** 청크 색인 완료 (chunk_size=800, overlap=100)

---

## 라이선스

본 프로젝트는 학습 및 포트폴리오 목적으로 제작되었습니다.  
색인에 사용된 PDF 문서의 저작권은 각 원저작자에게 있습니다.
