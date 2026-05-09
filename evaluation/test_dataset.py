"""RAGAS 평가용 QA 테스트 데이터셋 생성 및 관리."""
from typing import List, Dict

TEST_QUESTIONS: List[Dict] = [
    {
        "question": "RAG(Retrieval-Augmented Generation)란 무엇인가요?",
        "ground_truth": (
            "RAG는 대규모 언어 모델(LLM)이 응답을 생성할 때 외부 지식 베이스에서 "
            "관련 문서를 검색하여 이를 프롬프트에 포함시키는 기법입니다. "
            "이를 통해 모델의 지식 한계를 극복하고 최신 정보를 반영할 수 있습니다."
        ),
    },
    {
        "question": "트랜스포머(Transformer) 아키텍처의 어텐션 메커니즘이란?",
        "ground_truth": (
            "어텐션 메커니즘은 입력 시퀀스의 각 토큰이 다른 토큰과의 관계를 "
            "동적으로 가중치를 부여하며 처리하는 방식입니다. "
            "셀프 어텐션(Self-Attention)을 통해 문맥 전체를 병렬로 처리할 수 있습니다."
        ),
    },
    {
        "question": "파인튜닝(Fine-tuning)과 RAG의 차이점은 무엇인가요?",
        "ground_truth": (
            "파인튜닝은 사전 학습된 모델을 특정 도메인 데이터로 재훈련하여 가중치를 업데이트하는 방식입니다. "
            "반면 RAG는 모델 가중치를 변경하지 않고 검색을 통해 실시간으로 외부 지식을 활용합니다. "
            "RAG는 지식 업데이트가 용이하고 환각(hallucination)을 줄이는 데 효과적입니다."
        ),
    },
    {
        "question": "벡터 데이터베이스의 동작 원리는?",
        "ground_truth": (
            "벡터 데이터베이스는 텍스트, 이미지 등을 고차원 벡터(임베딩)로 변환하여 저장하고, "
            "코사인 유사도나 내적 등의 수학적 거리 측도로 유사한 벡터를 빠르게 검색합니다. "
            "ANN(Approximate Nearest Neighbor) 알고리즘을 사용해 대규모 벡터를 효율적으로 검색합니다."
        ),
    },
    {
        "question": "LLM의 환각(Hallucination) 문제란?",
        "ground_truth": (
            "환각은 LLM이 사실에 근거하지 않은 그럴듯한 내용을 생성하는 현상입니다. "
            "모델이 학습 데이터에서 패턴을 학습하지만 실제 사실 관계를 검증하지 않아 발생합니다. "
            "RAG, 사실 검증, RLHF 등이 환각 감소에 활용됩니다."
        ),
    },
]


def get_test_dataset() -> List[Dict]:
    return TEST_QUESTIONS
