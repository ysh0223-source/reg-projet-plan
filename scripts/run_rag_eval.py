"""evaluate-rag 스킬 기반 RAG 품질 평가 실행 스크립트."""
import sys
import os
import json
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluation.rag_eval import run_evaluation, print_report

if __name__ == "__main__":
    report = run_evaluation(n_chunks=20, k=5)
    print_report(report)

    # 결과 저장
    os.makedirs("evaluation/results", exist_ok=True)
    import datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = f"evaluation/results/rag_eval_{ts}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  결과 저장: {out}")
