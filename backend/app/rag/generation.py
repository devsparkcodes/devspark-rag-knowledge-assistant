import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from app.rag.retrieval import RAGRetriever


BASE_DIR = Path(__file__).resolve().parents[3]
load_dotenv(BASE_DIR / ".env")


class SenseNovaGenerator:
    """Generate grounded answers using retrieved document chunks."""

    def __init__(self):
        self.api_key = os.getenv("SENSENOVA_API_KEY")
        self.base_url = os.getenv("SENSENOVA_BASE_URL")
        self.model = os.getenv("SENSENOVA_MODEL")

        if not self.api_key:
            raise ValueError("SENSENOVA_API_KEY not found in .env")
        if not self.base_url:
            raise ValueError("SENSENOVA_BASE_URL not found in .env")
        if not self.model:
            raise ValueError("SENSENOVA_MODEL not found in .env")

        self.endpoint = (
            f"{self.base_url.rstrip('/')}/chat/completions"
        )

    @staticmethod
    def format_context(retrieved_chunks: list[dict]) -> str:
        context_parts = []

        for number, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk.get("metadata", {})
            source = metadata.get("source", "Unknown source")
            page = metadata.get("page_number", "Unknown page")
            content = chunk.get("content", "").strip()

            context_parts.append(
                f"[Source {number} | {source} | page {page}]\n{content}"
            )

        return "\n\n".join(context_parts)

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict],
    ) -> str:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not retrieved_chunks:
            return "I could not find relevant information in the course outline."

        context = self.format_context(retrieved_chunks)

        payload = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 1000,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer using only the supplied course-outline context. "
                        "Do not add outside facts. If the context does not "
                        "answer the question, say the outline does not provide "
                        "enough information. Cite sources using the labels "
                        "shown in the context, such as [Source 1, page 6]."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Course outline context:\n\n{context}\n\n"
                        f"Question: {question.strip()}"
                    ),
                },
            ],
        }

        request = Request(
            url=self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))

        except HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"SenseNova returned HTTP {error.code}: {details}"
            ) from error

        except URLError as error:
            raise RuntimeError(
                f"Could not connect to SenseNova: {error.reason}"
            ) from error

        choices = result.get("choices", [])
        if not choices:
            raise RuntimeError(f"SenseNova response had no choices: {result}")

        answer = choices[0].get("message", {}).get("content")
        if not answer or not answer.strip():
            raise RuntimeError("SenseNova returned an empty answer.")

        return answer.strip()


if __name__ == "__main__":
    question = "Class 14 mein kaunse topics shamil hain?"

    retriever = RAGRetriever()
    chunks = retriever.retrieve(question, k=4)

    generator = SenseNovaGenerator()
    print(generator.generate_answer(question, chunks))