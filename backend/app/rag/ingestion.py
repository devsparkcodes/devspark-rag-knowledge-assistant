
import os
import math
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from langchain_core.embeddings import Embeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


# Load environment variables
BASE_DIR = Path(__file__).resolve().parents[3]
load_dotenv(BASE_DIR / ".env")

PDF_PATH = (
    BASE_DIR
    / "data"
    / "source"
    / "DevSpark_Generative_AI_Engineering_Level_01_Course_Outline.pdf"
)

VECTOR_STORE_PATH = BASE_DIR / "data" / "vector_store"

EMBEDDING_MODEL_NAME = "gemini-embedding-001"


class GeminiEmbeddings(Embeddings):
    """Generate text embeddings using Google's Gemini API."""

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env")

        self.client = genai.Client(api_key=api_key)

    @staticmethod
    def normalize_vector(vector):
        magnitude = math.sqrt(sum(value * value for value in vector))

        if magnitude == 0:
            return vector

        return [value / magnitude for value in vector]

    def _embed_batch(self, texts, task_type):
        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL_NAME,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type
            )
        )

        return [
            self.normalize_vector(embedding.values)
            for embedding in response.embeddings
        ]

    def embed_documents(self, texts):
        """Generate embeddings for document chunks."""

        all_embeddings = []
        batch_size = 50

        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            embeddings = self._embed_batch(
                batch,
                task_type="RETRIEVAL_DOCUMENT"
            )

            all_embeddings.extend(embeddings)

            print(
                f"Embedded {min(start + batch_size, len(texts))}"
                f" / {len(texts)} chunks"
            )

        return all_embeddings

    def embed_query(self, text):
        """Generate embedding for a user's question."""

        embeddings = self._embed_batch(
            [text],
            task_type="RETRIEVAL_QUERY"
        )

        return embeddings[0]


def load_pdf(file_path: Path = PDF_PATH):
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    loader = PyMuPDFLoader(str(file_path))
    documents = loader.load()

    for document in documents:
        document.metadata["page_number"] = (
            document.metadata.get("page", 0) + 1
        )
        document.metadata["source"] = file_path.name

    print(f"PDF loaded successfully: {file_path.name}")
    print(f"Total pages extracted: {len(documents)}")

    return documents


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks generated: {len(chunks)}")

    return chunks


def create_vector_store(chunks):
    if not chunks:
        raise ValueError("No document chunks available to embed.")

    print("\nInitializing Gemini embedding model...")

    embeddings = GeminiEmbeddings()

    print("Creating FAISS vector store...")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(str(VECTOR_STORE_PATH))

    print("\nFAISS vector store created successfully!")
    print(f"Total vectors stored: {vector_store.index.ntotal}")
    print(f"Saved at: {VECTOR_STORE_PATH}")

    return vector_store


if __name__ == "__main__":
    documents = load_pdf()
    chunks = split_documents(documents)

    vector_store = create_vector_store(chunks)

    print("\nDocument ingestion completed successfully!")
