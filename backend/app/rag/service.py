from app.rag.generation import SenseNovaGenerator
from app.rag.retrieval import RAGRetriever


class RAGService:
    """Connect retrieval and answer generation."""

    def __init__(self):
        self.retriever = RAGRetriever()
        self.generator = SenseNovaGenerator()

    def answer_question(self, question: str, k: int = 4) -> dict:
        chunks = self.retriever.retrieve(question, k=k)
        answer = self.generator.generate_answer(question, chunks)

        sources = []

        for source_id, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})

            sources.append(
                {
                    "source_id": source_id,
                    "source": metadata.get("source", "Unknown source"),
                    "page_number": metadata.get(
                        "page_number",
                        "Unknown page",
                    ),
                    "distance": chunk.get("distance"),
                }
            )

        return {
            "answer": answer,
            "sources": sources,
        }