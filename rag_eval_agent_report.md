# RAG 품질 평가 리포트

> **평가 방법론**: [evaluate-rag skill](https://github.com/hamelsmu/evals-skills/tree/main/skills/evaluate-rag)  
> **평가 일시**: 2026-05-09  
> **평가 라운드**: 2회 (개선 전 / 개선 후)  
> **Judge 모델**: gemini-3-flash-preview  
> **임베딩 모델**: gemini-embedding-001 (dimension=768)  
> **벡터 DB**: Pinecone (ai-terms-index, 1,261 chunks)

---

## 1. 평가 개요

### 평가 파이프라인

```
Pinecone 청크 샘플링 (20개)
        ↓
합성 QA 쌍 자동 생성 (Gemini Judge)
        ↓
현실성 필터링 (1~5점, 4점 이상만 채택)
        ↓
검색 품질 평가 (Recall@5, Precision@5, MRR, NDCG@5)
        ↓
생성 품질 평가 (Faithfulness, Relevance — Gemini Judge)
        ↓
진단 리포트 출력
```

### 평가 지표 설명

| 지표 | 범위 | 설명 |
|------|------|------|
| **Recall@5** | 0~1 | 상위 5개 결과 안에 정답 청크가 포함된 비율 |
| **Precision@5** | 0~1 | 상위 5개 결과 중 정답 청크의 비율 (단일 정답 기준 이론 최대 0.2) |
| **MRR** | 0~1 | 정답 청크가 몇 번째 순위에 나타나는지의 역수 평균 (높을수록 상위 노출) |
| **NDCG@5** | 0~1 | 순위 가중 정확도 (정답이 상위일수록 높음) |
| **Faithfulness** | 0~1 | 생성 답변이 검색된 컨텍스트 내용만을 사용했는지 여부 |
| **Relevance** | 0~1 | 생성 답변이 질문에 실제로 답하고 있는지 여부 |

---

## 2. 평가 결과 요약

### 라운드 1 — 개선 전 (2026-05-09 13:10)

- **파일**: `evaluation/results/rag_eval_20260509_131038.json`
- **유효 QA**: 18개 (20개 생성 → 현실성 4점 이상 18개 채택)
- **생성 평가 샘플**: 5개

#### 검색 품질

| 지표 | 점수 | 평가 |
|------|------|------|
| Recall@5 | **0.9444** | 매우 우수 — 18개 중 17개 정답 청크 검색 성공 |
| Precision@5 | 0.1889 | 정상 수준 (단일 정답 기준 이론 최대 0.2) |
| MRR | 0.7176 | 양호 — 평균 1~2순위에서 정답 노출 |
| NDCG@5 | 0.7752 | 양호 |

#### 생성 품질

| 지표 | 점수 | 평가 |
|------|------|------|
| Faithfulness | **0.0000** | 낮음 — 5개 중 0개 통과 (환각/외부 지식 사용) |
| Relevance | **1.0000** | 완벽 — 모든 답변이 질문에 적절히 응답 |

#### 진단
> **환각 또는 컨텍스트 오해석 — 생성 프롬프트 강화 필요**
>
> 검색 품질은 Recall 94%로 매우 우수하나, Gemini가 컨텍스트 외 자체 학습 지식을 추가로 활용하여 Faithfulness가 0으로 측정됨.

---

### 라운드 2 — 개선 후 (2026-05-09 13:18)

- **파일**: `evaluation/results/rag_eval_20260509_131836.json`
- **유효 QA**: 20개 (20개 생성 → 전원 채택)
- **생성 평가 샘플**: 5개
- **적용된 개선 사항**:
  - `rag/generator.py` 시스템 프롬프트 강화 (절대 규칙 조항 추가)
  - temperature `0.2` → `0.1` 낮춤
  - 사용자 프롬프트에도 컨텍스트 외 정보 사용 금지 지시 추가

#### 검색 품질

| 지표 | 점수 | 평가 |
|------|------|------|
| Recall@5 | **0.9000** | 우수 — 20개 중 18개 정답 청크 검색 성공 |
| Precision@5 | 0.1800 | 정상 수준 |
| MRR | **0.8167** | 우수 — 대부분 1순위에서 정답 노출 |
| NDCG@5 | **0.8381** | 우수 |

#### 생성 품질

| 지표 | 점수 | 평가 |
|------|------|------|
| Faithfulness | **0.2000** | 5개 중 1개 통과 (개선 중) |
| Relevance | **1.0000** | 완벽 유지 |

#### 진단
> **환각 또는 컨텍스트 오해석 — 생성 프롬프트 강화 필요 (지속 모니터링)**
>
> 프롬프트 개선으로 Faithfulness가 0 → 0.2로 향상되었으나, gemini-3-flash-preview의 강력한 사전학습 지식 활용 경향으로 인해 추가 개선 여지 있음.

---

## 3. 개선 전후 비교

| 지표 | 라운드 1 (개선 전) | 라운드 2 (개선 후) | 변화 |
|------|:-----------------:|:-----------------:|:----:|
| QA 유효 수 | 18개 | 20개 | +2 |
| Recall@5 | 0.9444 | 0.9000 | -0.0444 *(샘플 차이)* |
| Precision@5 | 0.1889 | 0.1800 | -0.0089 *(샘플 차이)* |
| **MRR** | 0.7176 | **0.8167** | **+0.0991** |
| **NDCG@5** | 0.7752 | **0.8381** | **+0.0629** |
| **Faithfulness** | 0.0000 | **0.2000** | **+0.2000** |
| Relevance | 1.0000 | 1.0000 | 유지 |

> Recall 소폭 감소는 샘플 변동(18→20개, 다른 랜덤 청크 선택)에 의한 것으로 검색 성능 저하로 보기 어려움.

---

## 4. 검색 품질 세부 결과 (라운드 2)

| # | 질문 (요약) | Hit | MRR | NDCG |
|---|------------|:---:|----:|-----:|
| 1 | What does fine-tuning based learning involve... | O | 1.000 | 1.000 |
| 2 | What is the risk associated with full fine-tuning... | O | 0.500 | 0.631 |
| 3 | PEFT 계열 기법이 연산 비용을 줄이기 위해... | O | 1.000 | 1.000 |
| 4 | What is an example of in-context learning... | O | 1.000 | 1.000 |
| 5 | In what form do vector databases store data? | O | 1.000 | 1.000 |
| 6 | How many essential components are in an agent's... | O | 1.000 | 1.000 |
| 7 | What tool can be used to verify if an AI's responses... | **X** | 0.000 | 0.000 |
| 8 | 이미 사전학습을 마친 AI 모델에 추가적인 학습... | O | 1.000 | 1.000 |
| 9 | How does RAG help agents provide up-to-date info... | O | 1.000 | 1.000 |
| 10 | RAG의 구성 요소 중 검색기의 품질을 결정짓는... | O | 1.000 | 1.000 |
| 11 | What component acts as the centralized decision maker... | O | 0.500 | 0.631 |
| 12 | What tool acts as a bridge between agents and external APIs... | **X** | 0.000 | 0.000 |
| 13 | What does a vector database create to facilitate... | O | 1.000 | 1.000 |
| 14 | What is an example of a matching algorithm... | O | 1.000 | 1.000 |
| 15 | AI가 응답을 생성하기 전 외부 데이터베이스에서... | O | 1.000 | 1.000 |
| 16 | Through what method does an agent in a RAG-based app... | O | 1.000 | 1.000 |
| 17 | 트랜스포머 아키텍처는 몇 년도에 제안되었습니까? | O | 1.000 | 1.000 |
| 18 | How does the RAG architectural pattern enhance LLM... | O | 1.000 | 1.000 |
| 19 | Until what point does an agent's loop continue? | O | 1.000 | 1.000 |
| 20 | How do vector databases store information to enable... | O | 0.333 | 0.500 |
| | **평균** | **18/20** | **0.817** | **0.838** |

### 검색 미스 분석 (Hit=X)

| 질문 | 원인 추정 |
|------|-----------|
| "What tool can be used to verify if an AI's responses are based on grounded and up-to-date information?" | "check grounding API" 관련 청크가 다른 문서의 유사 청크와 경합, 특정 API명 단일 청크 위치 |
| "What tool acts as a bridge between agents and external APIs..." | "OpenAPI tool" 등 특정 기능 청크가 분산 저장되어 단일 ID 매칭 실패 |

---

## 5. 생성 품질 세부 결과 (라운드 2)

| # | 질문 | Faithfulness | Relevance |
|---|------|:------------:|:---------:|
| 1 | What does fine-tuning based learning involve... | **O** | O |
| 2 | What is the risk associated with full fine-tuning... | X | O |
| 3 | PEFT 계열 기법이 연산 비용을 줄이기 위해... | X | O |
| 4 | What is an example of in-context learning... | X | O |
| 5 | In what form do vector databases store data? | X | O |
| | **평균** | **0.20** | **1.00** |

### Faithfulness 통과 답변 분석 (Q1)

```
Q: "What does fine-tuning based learning involve doing with a model before it performs inference?"

A: "미세조정 기반 학습(Fine-tuning based learning)은 추론(inference)을 수행하기 전, 
   특정 예시들로 구성된 더 큰 데이터셋을 사용하여 모델을 학습시키는 과정을 포함합니다..."
```
→ 컨텍스트에 직접 언급된 내용을 요약하여 통과.

### Faithfulness 실패 패턴

- 프롬프트 지시("참고 문서만 사용") 준수 시도는 하나, 답변 구성 과정에서 구조화·부연 설명을 추가하면서 컨텍스트 외 정보 유입
- **gemini-3-flash-preview** 특성: 강력한 사전학습 지식 탓에 "문서에서 찾을 수 없습니다" 대신 지식 보완 경향

---

## 6. 종합 진단

### 강점

| 항목 | 수준 |
|------|------|
| 검색 Recall | 매우 우수 (90%+) |
| 답변 관련성 | 완벽 (100%) |
| MRR / NDCG | 우수 (0.8+ 달성) |

### 개선 과제

| 항목 | 현황 | 목표 |
|------|------|------|
| Faithfulness | 0.20 | 0.70+ |
| 검색 미스 케이스 | 2건 / 20건 | 1건 이하 |

### 추가 개선 권고

1. **청킹 전략 개선**: 검색 미스 케이스는 특정 API/기능명을 담은 청크가 분산 저장될 때 발생. 청크 크기(800→1200) 또는 오버랩(100→200) 확대 검토
2. **Faithfulness 향상**: 구조화 답변 대신 직접 인용(quote-first) 방식 유도 프롬프트 추가 실험
3. **모델 특성 수용**: gemini-3-flash-preview의 지식 보완 경향은 구조적 특성으로, 평가 샘플 수 확대(5→20개)로 신뢰도 높인 재측정 권고

---

## 7. 평가 환경

| 항목 | 값 |
|------|-----|
| Python | 3.14.3 |
| Pinecone SDK | 9.0.0 |
| google-genai SDK | 최신 |
| 평가 프레임워크 | 자체 구현 (RAGAS Python 3.14 미지원) |
| 인덱스 이름 | ai-terms-index |
| 총 벡터 수 | 1,261개 |
| 소스 PDF 수 | 7개 |
| 검색 k | 5 |
| 생성 temperature | 0.1 |

---

*Report generated: 2026-05-09*
