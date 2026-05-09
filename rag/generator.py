"""검색된 컨텍스트를 기반으로 Gemini가 한국어 답변 생성."""
import os
from typing import List, Dict, Any
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

SYSTEM_PROMPT = """당신은 AI 기술 전문가입니다.
반드시 아래에 제공된 [참고 문서] 안의 내용만을 사용하여 답변하세요.

[절대 규칙 — 위반 시 답변 무효]
- 참고 문서에 없는 사실, 수치, 개념을 절대 추가하지 마세요.
- 참고 문서 외부의 사전 학습 지식을 사용하지 마세요.
- 문서에서 찾을 수 없는 내용은 반드시 "제공된 문서에서 해당 내용을 찾을 수 없습니다."라고만 답하세요.
- 추측하거나 일반적인 지식으로 빈칸을 채우지 마세요.

[답변 형식]
1. 참고 문서의 문장을 직접 인용하거나 가깝게 요약하세요.
2. 전문 용어는 한국어로 설명하고 필요 시 영문 병기하세요.
3. 답변 마지막에 [출처: 문서명] 형식으로 출처를 표기하세요."""


class GeminiGenerator:
    def __init__(self):
        self.model = "gemini-3-flash-preview"
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=int(os.getenv("MAX_TOKENS", 2048)),
            temperature=0.1,
            top_p=0.8,
        )

    def generate(self, query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        컨텍스트와 쿼리를 결합해 Gemini 답변 생성.
        반환: {"answer": str, "sources": list}
        """
        if not contexts:
            return {
                "answer": "관련 문서를 찾을 수 없습니다. 다른 검색어를 시도해보세요.",
                "sources": []
            }

        context_text = "\n\n---\n\n".join([
            f"[문서: {ctx['metadata']['source']}]\n{ctx['text']}"
            for ctx in contexts
        ])

        prompt = f"""## 참고 문서 (이 내용만 사용할 것)
{context_text}

## 질문
{query}

[중요] 위 참고 문서에 있는 내용만 사용하여 답변하세요.
문서에 없는 내용은 절대 추가하지 말고 "제공된 문서에서 해당 내용을 찾을 수 없습니다."라고 답하세요."""

        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self.config,
        )
        sources = list({ctx["metadata"]["source"] for ctx in contexts})

        return {
            "answer": response.text,
            "sources": sources,
        }
