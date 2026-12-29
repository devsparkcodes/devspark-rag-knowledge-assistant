
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[3]

# Source PDF path
PDF_PATH = (
    BASE_DIR
    / "data"
    / "source"
    / "DevSpark_Generative_AI_Engineering_Level_01_Course_Outline.pdf"
)


def load_pdf(file_path: Path = PDF_PATH):
    """
    Load PDF and extract text page by page.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {file_path}"
        )

    loader = PyMuPDFLoader(str(file_path))

    documents = loader.load()

    # Add useful metadata
    for document in documents:
        document.metadata["page_number"] = (
            document.metadata.get("page", 0) + 1
        )

        document.metadata["source"] = file_path.name

    print(f"PDF loaded successfully: {file_path.name}")
    print(f"Total pages extracted: {len(documents)}")

    return documents


def split_documents(documents):
    """
    Split extracted documents into smaller text chunks.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks generated: {len(chunks)}")

    return chunks


if __name__ == "__main__":

    # Step 1: Load PDF
    documents = load_pdf()

    # Step 2: Split documents into chunks
    chunks = split_documents(documents)

    # Step 3: Inspect extracted text
    print("\n========== ORIGINAL DOCUMENT ==========")

    print(documents[0].page_content[:1000])

    # Step 4: Inspect generated chunks
    print("\n========== GENERATED CHUNKS ==========")

    for index, chunk in enumerate(chunks[:3], start=1):

        print(f"\n--- CHUNK {index} ---")

        print("Content:")
        print(chunk.page_content)

        print("\nMetadata:")
        print(chunk.metadata)

    print("\nDocument ingestion completed successfully!")
