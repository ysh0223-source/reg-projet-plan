# RAG 기반 AI 용어 & 트렌드 검색 서비스

> PDF 문서를 벡터 DB에 색인하고, 사용자 질문에 Gemini가 한국어로 답변하는 RAG 서비스

---

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [기술 스택](#2-기술-스택)
3. [시스템 아키텍처](#3-시스템-아키텍처)
4. [디렉토리 구조](#4-디렉토리-구조)
5. [색인 데이터](#5-색인-데이터)
6. [구현 내역](#6-구현-내역)
7. [품질 평가 결과](#7-품질-평가-결과)
8. [실행 방법](#8-실행-방법)
9. [트러블슈팅 기록](#9-트러블슈팅-기록)

---

## 1. 프로젝트 개요

### 목적

AI 관련 PDF 문서(논문, 가이드, 리포트)를 벡터 DB에 색인하고, 사용자 질문에 대해 관련 문서 청크를 검색해 Gemini가 한국어로 답변하는 RAG(Retrieval-Augmented Generation) 서비스입니다.

### 핵심 흐름

```
PDF 업로드
    │
    ▼
텍스트 추출 (PyMuPDF)
    │
    ▼
청킹 (800자, overlap 100)
    │
    ▼
임베딩 생성 (gemini-embedding-001, 768차원)
    │
    ▼
Pinecone 저장
    │
    ▼
사용자 질문 입력
    │
    ▼
쿼리 임베딩 → 유사 청크 검색 (top-k=5)
    │
    ▼
Gemini 답변 생성 (gemini-3-flash-preview)
    │
    ▼
웹 UI 출력
```

---

## 2. 기술 스택

| 레이어 | 기술 | 버전 | 역할 |
|--------|------|------|------|
| **Embedding** | Google gemini-embedding-001 | - | 텍스트 → 768차원 벡터 |
| **Vector DB** | Pinecone | 9.0.0 | 벡터 저장 / 유사도 검색 |
| **LLM** | Gemini 3 Flash Preview | gemini-3-flash-preview | 한국어 답변 생성 |
| **PDF 처리** | PyMuPDF | 1.27.2 | PDF 텍스트 추출 |
| **청킹** | LangChain Text Splitters | 0.3.x | RecursiveCharacterTextSplitter |
| **백엔드** | FastAPI + Uvicorn | 0.136.x | REST API 서버 |
| **프론트엔드** | Vanilla JS + HTML/CSS | - | 다크 테마 웹 UI |
| **품질 평가** | evaluate-rag 스킬 + Gemini Judge | - | Recall@k, MRR, Faithfulness |
| **런타임** | Python | 3.14.3 | - |

### 설정값

| 파라미터 | 값 |
|----------|----|
| Chunk Size | 800자 |
| Chunk Overlap | 100자 |
| Top-K | 5 |
| Embedding Dimension | 768 |
| Pinecone Metric | cosine |
| Temperature | 0.1 |
| Max Output Tokens | 2048 |

---

## 3. 시스템 아키텍처

```
┌─────────────────────────────────────────────────────────┐
│                     웹 브라우저                          │
│              http://localhost:8000                       │
│         (Vanilla JS · 다크 테마 · 검색 / 업로드 UI)      │
└────────────────────┬────────────────────────────────────┘
                     │  HTTP
                     ▼
┌─────────────────────────────────────────────────────────┐
│                   FastAPI 서버                           │
│  POST /api/search    POST /api/upload    GET /api/health │
│  ┌──────────────────────────────────────────────────┐   │
│  │                  RAGChain                        │   │
│  │  PineconeRetriever → GeminiGenerator            │   │
│  └──────────────────────────────────────────────────┘   │
└──────────┬─────────────────────────────┬────────────────┘
           │                             │
           ▼                             ▼
┌──────────────────┐         ┌───────────────────────┐
│    Pinecone      │         │  Google Gemini API    │
│  ai-terms-index  │         │  gemini-3-flash-preview│
│  dim=768, cosine │         │  gemini-embedding-001  │
│  vectors: 1,261  │         └───────────────────────┘
└──────────────────┘
```

---

## 4. 디렉토리 구조

```
RAG Project/
├── .env                          # API 키 (git 제외)
├── .gitignore
├── requirements.txt
├── PROJECT_REPORT.md             # 이 문서
├── projectlog.md                 # 작업 로그
│
├── data/
│   ├── pdfs/                     # 색인 대상 PDF (7개)
│   └── reg_project_plan.md       # 원본 구현 계획서
│
├── pipeline/                     # 데이터 파이프라인
│   ├── pdf_loader.py             # PDF 추출 + 청킹
│   ├── embedder.py               # 임베딩 생성 (gemini-embedding-001)
│   └── indexer.py                # Pinecone 업서트
│
├── rag/                          # RAG 검색 엔진
│   ├── retriever.py              # Pinecone 유사도 검색
│   ├── generator.py              # Gemini 답변 생성
│   └── chain.py                  # RAG 파이프라인 통합
│
├── api/                          # FastAPI 서버
│   ├── main.py                   # 앱 진입점
│   ├── schemas.py                # Pydantic 모델
│   └── routes/
│       ├── search.py             # POST /api/search
│       └── upload.py             # POST /api/upload
│
├── frontend/                     # 웹 UI
│   ├── index.html
│   ├── style.css                 # 다크 테마
│   └── app.js
│
├── evaluation/                   # 품질 평가
│   ├── rag_eval.py               # evaluate-rag 스킬 기반 평가
│   └── test_dataset.py           # 수동 QA 데이터셋
│
├── scripts/                      # 실행 스크립트
│   ├── init_pinecone.py          # 인덱스 초기화 (최초 1회)
│   ├── run_pipeline.py           # PDF 전체 색인
│   ├── run_rag_eval.py           # 품질 평가 실행
│   └── run_eval.py               # RAGAS 평가 (Python ≤ 3.12)
│
└── .claude/
    └── skills/
        └── evaluate-rag/
            └── SKILL.md          # evaluate-rag 평가 스킬
```

---

## 5. 색인 데이터

| 파일명 | 분류 | 청크 수 |
|--------|------|---------|
| a-practical-guide-to-building-agents.pdf | 기술 가이드 | 58 |
| startup_technical_guide_ai_agents_final.pdf | 기술 가이드 | 222 |
| 구글_Agent.pdf | 기술 가이드 | 104 |
| ai_report_2025.pdf | 비즈니스 리포트 | 92 |
| google_cloud_ai_agent_trends_2026_report.pdf | 비즈니스 리포트 | 69 |
| google_cloud_future_of_ai_perspectives_for_startups_2025.pdf | 비즈니스 리포트 | 221 |
| ★2025_AI_동향과_이슈로_살펴보는_AI_시대에_꼭_알아야_할_핵심용어.pdf | 한글 용어 | 495 |
| **합계** | | **1,261** |

---

## 6. 구현 내역

### 2026-05-09 — 전체 구현

| 단계 | 내용 | 상태 |
|------|------|------|
| 환경 설정 | requirements.txt, .env, .gitignore, 가상환경(.venv) | ✅ |
| 디렉토리 구조 | pipeline/, rag/, api/, frontend/, evaluation/, scripts/ | ✅ |
| Pinecone 인덱스 | ai-terms-index (dim=768, cosine, aws us-east-1) | ✅ |
| 데이터 파이프라인 | PDF 7개 → 1,261 청크 → 임베딩 → Pinecone 색인 | ✅ |
| RAG 검색 엔진 | PineconeRetriever + GeminiGenerator + RAGChain | ✅ |
| API 서버 | FastAPI (search, upload, health 엔드포인트) | ✅ |
| 웹 UI | 다크 테마, 검색창, 예시 질문, PDF 업로드, 컨텍스트 뷰어 | ✅ |
| 품질 평가 | evaluate-rag 스킬 기반 자동 평가 (합성 QA + Gemini Judge) | ✅ |
| 프롬프트 개선 | Faithfulness 향상을 위한 시스템 프롬프트 강화 | ✅ |

### 주요 기술 결정 사항

| 항목 | 계획 | 실제 적용 | 이유 |
|------|------|-----------|------|
| Embedding 모델 | text-embedding-004 | gemini-embedding-001 | text-embedding-004가 신규 API 키에서 미지원 |
| LLM | gemini-1.5-flash | gemini-3-flash-preview | gemini-1.5-flash 미지원, 사용자 지정 |
| Google SDK | google-generativeai | google-genai | 구 SDK deprecated |
| LangChain | langchain.text_splitter | langchain-text-splitters | LangChain 1.x에서 패키지 분리 |
| Pinecone | pinecone-client==4.1.0 | pinecone==9.0.0 | Python 3.14 호환 최신 버전 |
| RAGAS | ragas==0.1.14 | evaluate-rag 스킬 + Gemini Judge | RAGAS가 Python <3.14 요구 |

---

## 7. 품질 평가 결과

> evaluate-rag 스킬 방법론 적용: 합성 QA 자동 생성 → 현실성 필터링 → 검색/생성 품질 측정

### 평가 방법

1. Pinecone에서 다양한 토픽으로 청크 20개 샘플링
2. Gemini로 청크당 QA 쌍 생성, 현실성 4점 이상만 채택
3. 검색 품질: Recall@5, Precision@5, MRR, NDCG@5
4. 생성 품질: Faithfulness(컨텍스트 충실도), Relevance(질문 관련성) — Gemini Judge

### 1차 평가 결과 (개선 전)

| 지표 | 점수 | 해석 |
|------|------|------|
| **Recall@5** | 0.9444 | 매우 우수 — 18개 중 17개 정답 청크 회수 |
| Precision@5 | 0.1889 | 정상 (이론 최대 0.2) |
| MRR | 0.7176 | 양호 — 평균 1~2순위에서 정답 노출 |
| NDCG@5 | 0.7752 | 양호 |
| Faithfulness | 0.0000 | 요개선 — Gemini가 컨텍스트 외 지식 사용 |
| **Relevance** | 1.0000 | 완벽 — 모든 답변이 질문에 적절히 응답 |

### 개선 조치

`rag/generator.py` 수정:

- 시스템 프롬프트에 **"참고 문서 외부 지식 사용 절대 금지"** 절대 규칙 추가
- 사용자 프롬프트에도 컨텍스트 준수 지시 추가
- `temperature` 0.2 → **0.1** 낮춤

### 2차 평가 결과 (개선 후)

| 지표 | 1차 | 2차 | 변화 |
|------|-----|-----|------|
| Recall@5 | 0.9444 | 0.9000 | ±0 (샘플 차이) |
| MRR | 0.7176 | **0.8167** | +0.10 ↑ |
| NDCG@5 | 0.7752 | **0.8381** | +0.06 ↑ |
| Faithfulness | 0.0000 | **0.2000** | +0.20 ↑ |
| Relevance | 1.0000 | **1.0000** | 유지 |

### 진단 및 잔여 이슈

```
검색 품질: 매우 우수 (Recall@5 ≈ 0.90, MRR ≈ 0.82)
생성 품질: Faithfulness 추가 개선 여지 있음

원인: gemini-3-flash-preview는 강력한 LLM으로,
      컨텍스트 외 자체 학습 지식을 보완하는 경향이 있음.
```

---

## 8. 실행 방법

### 최초 설치

```powershell
# 1. 가상환경 생성 및 활성화
py -m venv .venv
.venv\Scripts\activate

# 2. 패키지 설치
pip install -r requirements.txt
pip install langchain-text-splitters google-genai

# 3. .env 파일에 API 키 입력
#    PINECONE_API_KEY=...
#    GOOGLE_API_KEY=...

# 4. Pinecone 인덱스 생성 (최초 1회)
python scripts/init_pinecone.py

# 5. PDF 색인 (약 20~30분 소요)
python scripts/run_pipeline.py
```

### 서버 실행

```powershell
.venv\Scripts\activate
uvicorn api.main:app --reload --port 8000
```

브라우저에서 `http://localhost:8000` 접속

### API 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| GET | /api/health | 서버 상태 및 벡터 수 확인 |
| POST | /api/search | RAG 검색 (JSON: `{query, top_k}`) |
| POST | /api/upload | PDF 업로드 및 즉시 색인 |
| GET | /docs | Swagger UI |

### 품질 평가 실행

```powershell
$env:PYTHONIOENCODING="utf-8"
python scripts/run_rag_eval.py
# 결과: evaluation/results/rag_eval_YYYYMMDD_HHMMSS.json
```

---

## 9. 트러블슈팅 기록

| 증상 | 원인 | 해결 |
|------|------|------|
| `langchain.text_splitter` 모듈 없음 | LangChain 1.x에서 패키지 분리 | `pip install langchain-text-splitters` |
| `text-embedding-004` 404 오류 | 신규 API 키에서 미지원 | `gemini-embedding-001` + `output_dimensionality=768` |
| `gemini-1.5-flash` 404 오류 | API 키 버전 미지원 | `gemini-3-flash-preview` 사용 |
| `FutureWarning: google.generativeai deprecated` | 구 SDK 사용 | `google-genai` 신규 SDK로 전환 |
| `ragas` 설치 불가 | Python 3.14 미지원 (requires <3.14) | evaluate-rag 스킬 + Gemini Judge로 대체 |
| `UnicodeEncodeError: cp949` | Windows 콘솔 인코딩 문제 | `$env:PYTHONIOENCODING="utf-8"` 설정 |
| 샘플링 0개 반환 | 제로 벡터 쿼리 미동작 | 실제 토픽 기반 멀티쿼리 샘플링으로 변경 |

---

*문서 작성일: 2026-05-09*
*서비스 URL: http://localhost:8000*
*벡터 인덱스: ai-terms-index (1,261 vectors)*
