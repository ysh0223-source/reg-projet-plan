"""RAGAS 기반 RAG 파이프라인 품질 평가."""
import os
import json
import datetime
from typing import List, Dict
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from rag.chain import RAGChain
from evaluation.test_dataset import get_test_dataset
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = "evaluation/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_rag_on_dataset(test_data: List[Dict]) -> List[Dict]:
    """테스트 데이터셋에 RAG 파이프라인 실행."""
    chain = RAGChain()
    results = []

    print(f"[EVAL] {len(test_data)}개 질문으로 RAG 실행 중...")
    for i, item in enumerate(test_data):
        print(f"  [{i+1}/{len(test_data)}] {item['question'][:50]}...")
        result = chain.invoke(item["question"])
        results.append({
            "question": item["question"],
            "answer": result["answer"],
            "contexts": [ctx["text"] for ctx in result["contexts"]],
            "ground_truth": item["ground_truth"],
        })

    return results


def build_ragas_dataset(results: List[Dict]) -> Dataset:
    """RAGAS 평가용 HuggingFace Dataset 구성."""
    return Dataset.from_dict({
        "question":     [r["question"] for r in results],
        "answer":       [r["answer"] for r in results],
        "contexts":     [r["contexts"] for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    })


def run_evaluation() -> Dict:
    """RAGAS 평가 실행 및 결과 저장."""
    test_data = get_test_dataset()
    rag_results = run_rag_on_dataset(test_data)

    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    dataset = build_ragas_dataset(rag_results)

    print("\n[EVAL] RAGAS 평가 실행 중 (수 분 소요될 수 있습니다)...")
    score = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=llm,
        embeddings=embeddings,
    )

    score_dict = score.to_pandas().mean(numeric_only=True).to_dict()
    report = {
        "timestamp": datetime.datetime.now().isoformat(),
        "num_questions": len(test_data),
        "metrics": {
            "faithfulness":       round(score_dict.get("faithfulness", 0), 4),
            "answer_relevancy":   round(score_dict.get("answer_relevancy", 0), 4),
            "context_recall":     round(score_dict.get("context_recall", 0), 4),
            "context_precision":  round(score_dict.get("context_precision", 0), 4),
        },
        "details": rag_results,
    }

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUTPUT_DIR, f"ragas_result_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report, out_path


def print_report(report: Dict):
    """평가 결과 콘솔 출력."""
    print("\n" + "=" * 60)
    print("  RAGAS 평가 결과")
    print("=" * 60)
    m = report["metrics"]
    items = [
        ("Faithfulness (충실도)",     m["faithfulness"],      "답변이 컨텍스트에 근거하는 정도"),
        ("Answer Relevancy (관련성)", m["answer_relevancy"],  "답변이 질문에 적합한 정도"),
        ("Context Recall (재현율)",   m["context_recall"],    "필요한 컨텍스트가 검색된 정도"),
        ("Context Precision (정밀도)", m["context_precision"], "검색 컨텍스트의 정확도"),
    ]
    for name, val, desc in items:
        bar = "█" * int(val * 20)
        print(f"  {name:<28} {val:.4f}  {bar:<20} {desc}")
    avg = sum(m.values()) / len(m)
    print(f"  {'평균 점수':<28} {avg:.4f}")
    print("=" * 60)

    print("\n질문별 상세 결과:")
    for i, detail in enumerate(report["details"]):
        print(f"\n  [{i+1}] {detail['question']}")
        print(f"  💬 {detail['answer'][:120]}...")
        print(f"  📄 컨텍스트 {len(detail['contexts'])}개 검색됨")
