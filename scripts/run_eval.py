"""RAGAS 평가 실행 스크립트."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluation.ragas_eval import run_evaluation, print_report

if __name__ == "__main__":
    report, out_path = run_evaluation()
    print_report(report)
    print(f"\n결과 저장: {out_path}")
