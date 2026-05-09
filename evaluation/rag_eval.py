"""
evaluate-rag 스킬 방법론 기반 RAG 품질 평가.

단계:
  1. 색인된 청크에서 합성 QA 쌍 자동 생성
  2. 검색 품질: Recall@k, Precision@k, MRR
  3. 생성 품질: Faithfulness, Relevance (Gemini Judge)
  4. 진단 리포트 출력
"""
import os
import json
import math
import datetime
import random
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from pinecone import Pinecone
from google import genai
from google.genai import types

load_dotenv()

_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
_pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
_index = _pc.Index(os.getenv("PINECONE_INDEX_NAME", "ai-terms-index"))

JUDGE_MODEL = "gemini-3-flash-preview"
EMBED_MODEL = "gemini-embedding-001"
OUTPUT_DIM = 768


# ── 1. 청크 샘플링 ──────────────────────────────────────────────────────────

def sample_chunks(n: int = 20) -> List[Dict]:
    """다양한 토픽으로 Pinecone을 쿼리해 청크 n개 샘플링."""
    topics = [
        "AI agent architecture", "RAG retrieval", "LLM fine-tuning",
        "vector database", "transformer attention", "multi-modal AI",
        "business strategy", "AI trends 2025", "prompt engineering",
        "AI startup guide",
    ]
    seen_ids = set()
    chunks = []
    per_topic = max(1, n // len(topics) + 1)

    for topic in topics:
        if len(chunks) >= n:
            break
        vec = embed_query_vec(topic)
        res = _index.query(vector=vec, top_k=per_topic + 2, include_metadata=True)
        for m in res["matches"]:
            if m["id"] in seen_ids:
                continue
            text = (m["metadata"].get("text") or "").strip()
            source = m["metadata"].get("source", "unknown")
            if len(text) > 150:
                chunks.append({"id": m["id"], "text": text, "source": source})
                seen_ids.add(m["id"])
            if len(chunks) >= n:
                break

    random.shuffle(chunks)
    return chunks[:n]


# ── 2. 합성 QA 생성 ─────────────────────────────────────────────────────────

SYNTH_PROMPT = """Given a chunk of text, extract a specific, self-contained fact from it.
Then write a question that is directly and unambiguously answered by that fact alone.

Return ONLY valid JSON (no markdown):
{{"fact": "...", "question": "..."}}

Chunk: "{text}"
"""

def generate_qa(chunk: Dict) -> Dict | None:
    """청크 하나에서 QA 쌍 생성."""
    try:
        resp = _client.models.generate_content(
            model=JUDGE_MODEL,
            contents=SYNTH_PROMPT.format(text=chunk["text"][:1200]),
            config=types.GenerateContentConfig(temperature=0.2),
        )
        raw = resp.text.strip().lstrip("```json").rstrip("```").strip()
        data = json.loads(raw)
        return {
            "question": data["question"],
            "fact": data["fact"],
            "ground_truth_chunk_id": chunk["id"],
            "ground_truth_source": chunk["source"],
        }
    except Exception as e:
        return None


REALISM_PROMPT = """Rate how realistic this question is as an actual user query on a 1-5 scale.
1=nonsensical/too specific, 5=natural/realistic.
Return ONLY the integer score.

Question: "{question}"
"""

def rate_realism(question: str) -> int:
    """질문 현실성 평가 (1-5). 4 이상만 사용."""
    try:
        resp = _client.models.generate_content(
            model=JUDGE_MODEL,
            contents=REALISM_PROMPT.format(question=question),
            config=types.GenerateContentConfig(temperature=0),
        )
        return int(resp.text.strip()[0])
    except Exception:
        return 3


# ── 3. 검색 평가 ─────────────────────────────────────────────────────────────

def embed_query_vec(text: str) -> List[float]:
    result = _client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=OUTPUT_DIM),
    )
    return result.embeddings[0].values


def retrieve_top_k(question: str, k: int = 5) -> List[str]:
    """질문으로 Pinecone 검색 → 상위 k개 chunk id 반환."""
    vec = embed_query_vec(question)
    res = _index.query(vector=vec, top_k=k, include_metadata=False)
    return [m["id"] for m in res["matches"]]


def recall_at_k(retrieved_ids: List[str], relevant_id: str) -> float:
    return 1.0 if relevant_id in retrieved_ids else 0.0


def precision_at_k(retrieved_ids: List[str], relevant_id: str) -> float:
    hits = sum(1 for rid in retrieved_ids if rid == relevant_id)
    return hits / len(retrieved_ids) if retrieved_ids else 0.0


def mrr(retrieved_ids: List[str], relevant_id: str) -> float:
    for rank, rid in enumerate(retrieved_ids, 1):
        if rid == relevant_id:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: List[str], relevant_id: str) -> float:
    dcg = 0.0
    for i, rid in enumerate(retrieved_ids, 1):
        if rid == relevant_id:
            dcg += 1.0 / math.log2(i + 1)
    idcg = 1.0  # single relevant doc: ideal DCG = 1/log2(2) = 1
    return dcg / idcg if idcg > 0 else 0.0


# ── 4. 생성 평가 (Gemini Judge) ──────────────────────────────────────────────

FAITHFULNESS_PROMPT = """You are evaluating an AI answer for faithfulness.
Context (retrieved documents):
{context}

Question: {question}
Answer: {answer}

Does the answer contain ONLY information that is directly supported by the context above?
Reply with ONLY "yes" or "no"."""

RELEVANCE_PROMPT = """You are evaluating an AI answer for relevance.
Question: {question}
Answer: {answer}

Does the answer actually address what the user asked?
Reply with ONLY "yes" or "no"."""

def generate_answer(question: str, contexts: List[str]) -> str:
    """RAG 답변 생성."""
    from rag.chain import RAGChain
    chain = RAGChain()
    result = chain.invoke(question, top_k=5)
    return result["answer"]


def judge_faithfulness(question: str, answer: str, contexts: List[str]) -> int:
    context_text = "\n---\n".join(contexts[:3])
    resp = _client.models.generate_content(
        model=JUDGE_MODEL,
        contents=FAITHFULNESS_PROMPT.format(context=context_text, question=question, answer=answer),
        config=types.GenerateContentConfig(temperature=0),
    )
    return 1 if "yes" in resp.text.strip().lower() else 0


def judge_relevance(question: str, answer: str) -> int:
    resp = _client.models.generate_content(
        model=JUDGE_MODEL,
        contents=RELEVANCE_PROMPT.format(question=question, answer=answer),
        config=types.GenerateContentConfig(temperature=0),
    )
    return 1 if "yes" in resp.text.strip().lower() else 0


# ── 5. 전체 평가 실행 ────────────────────────────────────────────────────────

def run_evaluation(n_chunks: int = 20, k: int = 5) -> Dict:
    print(f"\n[STEP 1] 청크 {n_chunks}개 샘플링...")
    chunks = sample_chunks(n_chunks)
    print(f"  → {len(chunks)}개 청크 확보")

    print("\n[STEP 2] 합성 QA 생성 및 현실성 필터링...")
    qa_pairs = []
    for i, chunk in enumerate(chunks):
        qa = generate_qa(chunk)
        if qa is None:
            continue
        score = rate_realism(qa["question"])
        qa["realism_score"] = score
        if score >= 4:
            qa_pairs.append(qa)
            print(f"  [{i+1}/{len(chunks)}] O 채택 (점수={score}): {qa['question'][:60]}...")
        else:
            print(f"  [{i+1}/{len(chunks)}] X 제외 (점수={score}): {qa['question'][:60]}...")

    print(f"\n  → QA {len(qa_pairs)}개 확보 (현실성 4점 이상)")

    if not qa_pairs:
        return {"error": "QA 쌍 생성 실패"}

    print(f"\n[STEP 3] 검색 품질 평가 (k={k})...")
    retrieval_results = []
    for qa in qa_pairs:
        retrieved = retrieve_top_k(qa["question"], k=k)
        gt_id = qa["ground_truth_chunk_id"]
        r = {
            "question": qa["question"],
            "ground_truth_id": gt_id,
            "retrieved_ids": retrieved,
            "recall": recall_at_k(retrieved, gt_id),
            "precision": precision_at_k(retrieved, gt_id),
            "mrr": mrr(retrieved, gt_id),
            "ndcg": ndcg_at_k(retrieved, gt_id),
            "hit": gt_id in retrieved,
        }
        retrieval_results.append(r)
        hit_mark = "O" if r["hit"] else "X"
        print(f"  {hit_mark} Recall={r['recall']:.1f} MRR={r['mrr']:.3f} | {qa['question'][:50]}...")

    avg_recall = sum(r["recall"] for r in retrieval_results) / len(retrieval_results)
    avg_precision = sum(r["precision"] for r in retrieval_results) / len(retrieval_results)
    avg_mrr = sum(r["mrr"] for r in retrieval_results) / len(retrieval_results)
    avg_ndcg = sum(r["ndcg"] for r in retrieval_results) / len(retrieval_results)

    print(f"\n[STEP 4] 생성 품질 평가 (Gemini Judge)...")
    gen_results = []
    for qa in qa_pairs[:min(5, len(qa_pairs))]:  # 생성 평가는 최대 5개 (API 비용)
        retrieved = retrieve_top_k(qa["question"], k=3)
        # 컨텍스트 텍스트 조회
        ctx_texts = []
        if retrieved:
            ctx_res = _index.fetch(ids=retrieved[:3])
            for vid, vdata in ctx_res.vectors.items():
                ctx_texts.append(vdata.metadata.get("text", ""))
        answer = generate_answer(qa["question"], ctx_texts)
        faith = judge_faithfulness(qa["question"], answer, ctx_texts)
        rel = judge_relevance(qa["question"], answer)
        gen_results.append({
            "question": qa["question"],
            "answer": answer[:200],
            "faithfulness": faith,
            "relevance": rel,
        })
        print(f"  Faithful={'O' if faith else 'X'} Relevant={'O' if rel else 'X'} | {qa['question'][:50]}...")

    avg_faith = sum(r["faithfulness"] for r in gen_results) / len(gen_results) if gen_results else 0
    avg_rel = sum(r["relevance"] for r in gen_results) / len(gen_results) if gen_results else 0

    # 진단
    if avg_recall >= 0.8 and avg_faith >= 0.8 and avg_rel < 0.7:
        diagnosis = "생성기가 올바른 문서의 잘못된 섹션에 주목 — 프롬프트 개선 필요"
    elif avg_recall >= 0.8 and avg_faith < 0.7:
        diagnosis = "환각 또는 컨텍스트 오해석 — 생성 프롬프트 강화 필요"
    elif avg_recall < 0.6:
        diagnosis = "검색 문제 — 청킹 크기, 임베딩 모델 재검토 필요"
    else:
        diagnosis = "전체적으로 양호"

    report = {
        "timestamp": datetime.datetime.now().isoformat(),
        "config": {"n_chunks": n_chunks, "k": k, "qa_pairs": len(qa_pairs)},
        "retrieval": {
            "Recall@k": round(avg_recall, 4),
            "Precision@k": round(avg_precision, 4),
            "MRR": round(avg_mrr, 4),
            "NDCG@k": round(avg_ndcg, 4),
        },
        "generation": {
            "Faithfulness": round(avg_faith, 4),
            "Relevance": round(avg_rel, 4),
            "evaluated_count": len(gen_results),
        },
        "diagnosis": diagnosis,
        "retrieval_details": retrieval_results,
        "generation_details": gen_results,
    }

    return report


def print_report(report: Dict):
    if "error" in report:
        print(f"[ERROR] {report['error']}")
        return

    r = report["retrieval"]
    g = report["generation"]

    print("\n" + "=" * 65)
    print("  RAG 품질 평가 결과  (evaluate-rag 스킬 방법론)")
    print("=" * 65)
    print(f"  평가 QA 수: {report['config']['qa_pairs']}개  |  k={report['config']['k']}")
    print()
    print("  [검색 품질]")
    for name, val in r.items():
        bar = "#" * int(val * 20)
        print(f"    {name:<14} {val:.4f}  {bar}")
    print()
    print("  [생성 품질]  (평가 샘플: {}개)".format(g["evaluated_count"]))
    for name in ["Faithfulness", "Relevance"]:
        val = g[name]
        bar = "#" * int(val * 20)
        print(f"    {name:<14} {val:.4f}  {bar}")
    print()
    print(f"  [진단] {report['diagnosis']}")
    print("=" * 65)

    # 개별 결과
    print("\n  [검색 상세]")
    for r_item in report["retrieval_details"]:
        hit = "O" if r_item["hit"] else "X"
        print(f"  {hit} MRR={r_item['mrr']:.2f} | {r_item['question'][:55]}")

    print("\n  [생성 상세]")
    for g_item in report["generation_details"]:
        f_mark = "O" if g_item["faithfulness"] else "X"
        r_mark = "O" if g_item["relevance"] else "X"
        print(f"  F={f_mark} R={r_mark} | {g_item['question'][:55]}")
