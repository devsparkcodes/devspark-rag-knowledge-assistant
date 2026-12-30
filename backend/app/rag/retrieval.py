from pathlib import Path

from langchain_community.vectorstores import FAISS

from app.rag.ingestion import GeminiEmbeddings, VECTOR_STORE_PATH


class RAGRetriever:
    """Find relevant document chunks for a user's question."""

    def __init__(self, vector_store_path: Path = VECTOR_STORE_PATH):
        index_file = vector_store_path / "index.faiss"
        metadata_file = vector_store_path / "index.pkl"

        if not index_file.exists() or not metadata_file.exists():
            raise FileNotFoundError(
                f"FAISS index files not found at: {vector_store_path}\n"
                "Run the ingestion module first to create the vector store."
            )

        self.embeddings = GeminiEmbeddings()

        # Only load an index created by this trusted project.
        self.vector_store = FAISS.load_local(
            str(vector_store_path),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def retrieve(self, query: str, k: int = 4) -> list[dict]:
        """Return up to k relevant chunks for the query."""

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if k < 1:
            raise ValueError("k must be at least 1.")

        results = self.vector_store.similarity_search_with_score(
            query.strip(),
            k=k,
        )

        retrieved_chunks = []

        for document, distance in results:
            retrieved_chunks.append(
                {
                    "content": document.page_content,
                    "metadata": document.metadata,
                    "distance": float(distance),
                }
            )

        return retrieved_chunks


if __name__ == "__main__":
    retriever = RAGRetriever()

    question = "Class 14 mein RAG kya hai?"
    chunks = retriever.retrieve(question, k=4)

    print(f"\nQuestion: {question}")
    print(f"Retrieved chunks: {len(chunks)}")

    for number, chunk in enumerate(chunks, start=1):
        metadata = chunk["metadata"]

        print(f"\n--- Result {number} ---")
        print(f"Source: {metadata.get('source', 'Unknown')}")
        print(f"Page: {metadata.get('page_number', 'Unknown')}")
        print(f"Distance: {chunk['distance']:.4f}")
        print(chunk["content"])