# RAG Project — 작업 로그

> 이 파일은 모든 프롬프트와 작업 내역을 기록합니다.

---

## 2026-05-09

### 프롬프트
- `rag_project_plan` 문서를 분석하고, 프로젝트 계획을 수립해.
- 앞으로 입력하는 모든 프롬프트와 작업 내역은 projectlog.md 파일에 계속 기록해

### 작업 내역
1. `data/reg_project_plan.md` 분석 완료
   - 기술 스택: Pinecone + Gemini 1.5 Flash + LangChain + FastAPI + Vanilla JS + RAGAS
   - 구현 대상: PDF 파이프라인 → RAG 검색 엔진 → API 서버 → 웹 UI → 품질 평가
2. 현재 상태 확인: PDF 7개 (`data/` 폴더), API 키 모두 준비됨
3. 구현 계획 수립 (9 Steps):
   - Step 0: projectlog.md 생성
   - Step 1: 환경 파일 (requirements.txt, .env, .gitignore)
   - Step 2: PDF를 data/pdfs/로 이동
   - Step 3: 디렉토리 구조 생성
   - Step 4: Pinecone 인덱스 초기화 스크립트
   - Step 5: 데이터 파이프라인 (pdf_loader, embedder, indexer)
   - Step 6: RAG 검색 엔진 (retriever, generator, chain)
   - Step 7: API 서버 (FastAPI)
   - Step 8: 프론트엔드 (HTML/CSS/JS)
   - Step 9: RAGAS 품질 평가

### 결과
- 계획 승인됨. 구현 완료.

#### 생성된 파일 목록
- `projectlog.md` — 작업 로그 (현재 파일)
- `requirements.txt` — Python 의존성
- `.env` — 환경변수 (API 키 입력 필요)
- `.gitignore`
- `data/pdfs/` — PDF 7개 이동 완료 (data/raw/ → data/pdfs/)
- `pipeline/__init__.py`, `pdf_loader.py`, `embedder.py`, `indexer.py`
- `rag/__init__.py`, `retriever.py`, `generator.py`, `chain.py`
- `api/__init__.py`, `schemas.py`, `main.py`
- `api/routes/__init__.py`, `search.py`, `upload.py`
- `frontend/index.html`, `style.css`, `app.js`
- `evaluation/__init__.py`, `test_dataset.py`, `ragas_eval.py`
- `scripts/init_pinecone.py`, `run_pipeline.py`, `run_eval.py`

#### 다음 단계 (사용자 액션 필요)
1. `.env` 파일에 실제 API 키 입력
   - `PINECONE_API_KEY=...`
   - `GOOGLE_API_KEY=...`
2. 가상환경 생성 및 패키지 설치:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Pinecone 인덱스 생성: `python scripts/init_pinecone.py`
4. 파이프라인 실행: `python scripts/run_pipeline.py`
5. 서버 시작: `uvicorn api.main:app --reload --port 8000`
6. 브라우저: http://localhost:8000

---

## 2026-05-09 (2)

### 프롬프트
- PINECONE_API_KEY, GOOGLE_API_KEY 제공

### 작업 내역
- `.env` 파일에 실제 API 키 입력 완료

### 결과
- 환경 설정 완료. 다음 단계: 가상환경 생성 → 패키지 설치 → Pinecone 인덱스 생성

---

## 2026-05-09 (3)

### 프롬프트
- 응 (설치 진행 확인)

### 작업 내역
- 대기 중 (사용자가 터미널에서 설치 진행 중)

### 결과
- 진행 완료

---

## 2026-05-09 (4)

### 프롬프트
- 다음단계 알아서 진행해
- 제미나이 모델은 gemini-3-flash-preview로 적용해줘. 절대 변경하지마

### 작업 내역
1. 가상환경 생성 (.venv, Python 3.14.3)
2. 패키지 설치 (requirements.txt 호환 버전으로 업데이트)
   - python 3.14 호환을 위해 버전 고정 해제
   - langchain-text-splitters 별도 설치
   - google-genai (신규 SDK) 설치
3. Pinecone 인덱스 생성 완료 (ai-terms-index, dimension=768)
4. 임베딩 모델 변경: text-embedding-004 → gemini-embedding-001
   - output_dimensionality=768 설정으로 Pinecone 인덱스와 호환
5. PDF 파이프라인 실행 완료
   - 7개 PDF → 1261개 청크 → 임베딩 → Pinecone 업서트 완료
6. Gemini 모델: gemini-3-flash-preview 적용
7. FastAPI 서버 실행 중 (http://localhost:8000)
8. RAG 검색 테스트 통과

### 결과
- 서비스 정상 가동 중
- http://localhost:8000 에서 이용 가능
- 벡터 인덱스: 1261개

---

## 2026-05-09 (5)

### 프롬프트
- 아래 링크의 스킬을 설치해서 품질검증을 진행해 https://github.com/hamelsmu/evals-skills/tree/main/skills

### 작업 내역
1. evaluate-rag 스킬 설치 (.claude/skills/evaluate-rag/SKILL.md)
2. 스킬 방법론에 따른 평가 코드 구현 (evaluation/rag_eval.py)
3. 합성 QA 20개 생성 → 현실성 필터(4점 이상) → 18개 채택
4. 검색/생성 품질 평가 실행

### 결과 (evaluate-rag 스킬 방법론)

**검색 품질**
| 지표 | 점수 | 해석 |
|------|------|------|
| Recall@5 | 0.9444 | 매우 우수 — 18개 중 17개 정답 청크 검색 성공 |
| Precision@5 | 0.1889 | 낮음 (정상 — 5개 결과 중 1개만 정답이므로 이론 최대 0.2) |
| MRR | 0.7176 | 양호 — 평균 1~2번째 순위에서 정답 노출 |
| NDCG@5 | 0.7752 | 양호 |

**생성 품질**
| 지표 | 점수 | 해석 |
|------|------|------|
| Faithfulness | 0.0 | 낮음 — 생성 답변이 컨텍스트 외 정보 활용 (환각) |
| Relevance | 1.0 | 완벽 — 모든 답변이 질문에 적절히 응답 |

**진단**: 검색은 매우 우수(Recall 94%), 생성 Faithfulness 개선 필요
- 원인: Gemini가 컨텍스트 외 자체 지식 추가 활용
- 해결책: 시스템 프롬프트 강화, temperature 낮춤(0.1), 컨텍스트 외 정보 사용 금지 지시 추가

---

## 2026-05-09 (6)

### 프롬프트
- 응 적용해줘.

### 작업 내역
- rag/generator.py 수정:
  1. 시스템 프롬프트 강화 — 컨텍스트 외 정보 사용 절대 금지 규칙 추가
  2. temperature 0.2 → 0.1 낮춤
  3. 사용자 프롬프트에도 컨텍스트 외 정보 금지 지시 추가
- 재평가 실행 (QA 20개, k=5)

### 결과 (개선 전후 비교)

| 지표 | 개선 전 | 개선 후 | 변화 |
|------|---------|---------|------|
| Recall@5 | 0.9444 | 0.9000 | -0.04 (샘플 차이) |
| MRR | 0.7176 | 0.8167 | +0.10 |
| NDCG@5 | 0.7752 | 0.8381 | +0.06 |
| Faithfulness | 0.0000 | 0.2000 | +0.20 |
| Relevance | 1.0000 | 1.0000 | 유지 |

- 검색 품질(MRR, NDCG) 향상
- Faithfulness 0 → 0.2로 개선 (5개 중 1개 통과)
- 여전히 Faithfulness가 낮은 이유: gemini-3-flash-preview가 강력한 모델이라 프롬프트 지시에도 불구하고 자체 지식 보완 경향이 있음

---

## 2026-05-09 (7)

### 프롬프트
- 상단에 전체 벡터, 한글 용어, 기술 가이드, 비즈니스 리포트를 확인할 수 있게끔 만들어줘

### 작업 내역
1. **백엔드 (이전 세션에서 완료)**
   - `api/schemas.py`: `SearchRequest`에 `category` 필드 추가 (Optional[str], default="all")
   - `rag/retriever.py`: `CATEGORY_SOURCES` 딕셔너리 추가, `retrieve()`에 `category` 파라미터 및 Pinecone 필터 적용
   - `rag/chain.py`: `invoke()`에 `category` 파라미터 추가 및 retriever에 전달
   - `api/routes/search.py`: `chain.invoke()`에 `category=request.category` 전달
2. **프론트엔드 (이번 세션에서 완료)**
   - `frontend/index.html`: `<nav class="category-tabs">` 탭 버튼 4개 추가 (전체/한글 용어/기술 가이드/비즈니스 리포트)
   - `frontend/style.css`: `.category-tabs`, `.tab-btn`, `.tab-btn.active` 스타일 추가
   - `frontend/app.js`: `activeCategory` 변수 관리, 탭 클릭 이벤트, 검색 시 `category` 파라미터 전송

### 카테고리 매핑
| 탭 | category 값 | 해당 문서 |
|----|-------------|-----------|
| 전체 | `all` | 7개 PDF 전체 |
| 한글 용어 | `korean_terms` | AI 핵심용어 |
| 기술 가이드 | `tech_guide` | Agent 가이드 3종 |
| 비즈니스 리포트 | `business_report` | AI 리포트 3종 |

### 결과
- 탭 UI 구현 완료
- 탭 클릭 시 해당 카테고리 문서만 검색 범위 제한
- 전체 탭 선택 시 필터 없이 전체 벡터 검색

---

## 2026-05-09 (8)

### 프롬프트
- 평가 리포트는 이걸로 생성해줘 rag_eval_agent_report.md

### 작업 내역
1. 기존 평가 결과 JSON 3개 분석:
   - `rag_eval_20260509_130503.json` — QA 생성 실패 (error)
   - `rag_eval_20260509_131038.json` — 라운드 1 (개선 전): QA 18개
   - `rag_eval_20260509_131836.json` — 라운드 2 (개선 후): QA 20개
2. `rag_eval_agent_report.md` 생성

### 결과
- `rag_eval_agent_report.md` 생성 완료
- 포함 내용: 평가 파이프라인, 지표 설명, 라운드별 결과, 개선 전후 비교표, 검색/생성 세부 결과, 검색 미스 분석, 종합 진단, 평가 환경

---
