# DevSpark RAG Knowledge Assistant

A document question-answering application built with Retrieval-Augmented Generation (RAG). It answers questions about the **DevSpark Generative AI Engineering — Level 01 Course Outline** using relevant passages from the PDF and returns source references with page numbers.

## Features

- Extracts text and page metadata from the course outline PDF.
- Splits text into overlapping chunks for retrieval.
- Creates vector embeddings with Google Gemini (`gemini-embedding-001`).
- Stores and searches vectors locally with FAISS.
- Generates grounded answers with SenseNova using only the retrieved context.
- Returns source file names and page numbers with every answer.
- Provides a FastAPI REST backend and a Streamlit chat interface.
- Includes automated API tests with pytest.

## Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11 |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| RAG Utilities | LangChain (document loaders, text splitters, vector store) |
| PDF Processing | PyMuPDF (`PyMuPDFLoader`) |
| Embeddings | Google Gemini (`gemini-embedding-001`) |
| Vector Store | FAISS (local files in `data/vector_store/`) |
| Answer Generation | SenseNova chat completions API |
| Testing | pytest, FastAPI TestClient |

## How It Works

1. **Ingestion** (`ingestion.py`): loads the PDF with PyMuPDF, records the page number and file name in each document's metadata, splits text into 1,000-character chunks with 200-character overlap, generates normalized Gemini embeddings in batches of 50, and saves a FAISS index to `data/vector_store/`.
2. **Retrieval** (`retrieval.py`): embeds the user's question with Gemini using the query task type, then uses FAISS similarity search to find the top `k` relevant chunks (default 4).
3. **Generation** (`generation.py`): builds a context block with source labels and page numbers and instructs SenseNova to answer only from that context, citing sources such as `[Source 1, page 6]`.
4. **Service and API** (`service.py`, `main.py`): combines the answer with a structured list of sources and returns it through `/chat`. The Streamlit app displays the conversation history and a collapsible Sources section for each reply.

## Project Structure

```text
devspark-rag-knowledge-assistant/
├── backend/
│   ├── app/
│   │   ├── rag/
│   │   │   ├── ingestion.py     # PDF loading, chunking, Gemini embeddings, FAISS index
│   │   │   ├── retrieval.py     # Semantic search over the FAISS index
│   │   │   ├── generation.py    # SenseNova answer generation
│   │   │   └── service.py       # Combines retrieval and generation
│   │   ├── main.py              # FastAPI application and endpoints
│   │   └── config.py
│   ├── tests/
│   │   └── test_api.py          # API tests
│   └── requirements.txt
├── data/
│   ├── source/
│   │   └── DevSpark_Generative_AI_Engineering_Level_01_Course_Outline.pdf
│   └── vector_store/
│       ├── index.faiss
│       └── index.pkl
├── frontend/
│   └── app.py                   # Streamlit chat interface
├── .env.example
├── .gitignore
└── README.md
```

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r backend/requirements.txt
```

This single file includes the backend, RAG pipeline, Streamlit frontend, and pytest dependencies.

### 3. Configure environment variables

Copy `.env.example` to `.env` in the project root and add your keys:

| Variable | Description |
| --- | --- |
| `GEMINI_API_KEY` | Google Gemini API key used for embeddings |
| `SENSENOVA_API_KEY` | SenseNova API key used as a bearer token |
| `SENSENOVA_BASE_URL` | SenseNova API base URL (default: `https://token.sensenova.ai/v1`) |
| `SENSENOVA_MODEL` | SenseNova model name (default: `sensenova-6.9-flash`) |

The frontend also accepts an optional `RAG_BACKEND_URL` environment variable (default: `http://127.0.0.1:8000`).

### 4. Build the vector index (optional)

A prebuilt FAISS index is included in `data/vector_store/`, but it is excluded from Git. To rebuild it from the PDF, run:

```bash
cd backend
python -m app.rag.ingestion
```

This step requires `GEMINI_API_KEY` and writes `index.faiss` and `index.pkl` to `data/vector_store/`.

### 5. Start the backend

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### 6. Start the frontend

In a second terminal, from the project root:

```bash
streamlit run frontend/app.py
```

Open `http://localhost:8501` and ask a question about the course outline.

### 7. Run the tests

```bash
cd backend
pytest
```

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Welcome message and running status |
| `GET` | `/health` | Health check |
| `POST` | `/chat` | Retrieve relevant content and generate an answer |

**Request body for `/chat`:**

```json
{
  "question": "What topics are covered in Class 14?",
  "k": 4
}
```

- `question` (required): 1–2000 characters; must not be blank after trimming.
- `k` (optional): number of chunks to retrieve, from 1 to 10; defaults to 4.

**Example response:**

```json
{
  "answer": "Class 14 covers RAG and vector databases [Source 1, page 6].",
  "sources": [
    {
      "source_id": 1,
      "source": "DevSpark_Generative_AI_Engineering_Level_01_Course_Outline.pdf",
      "page_number": 6,
      "distance": 0.42
    }
  ]
}
```

Invalid input returns `422`, and a RAG service failure returns `502`.

## Notes

- Answers are restricted to the course outline PDF. If the retrieved context does not contain the answer, the model states that the outline does not provide enough information.
- `data/vector_store/` is generated data and is ignored by Git; run ingestion after a fresh clone to create the index.
- `.env` contains API keys and is ignored by Git. Do not commit it.

## Author

**Muhammad Umar** · *Founder, DevSpark*

Building practical AI and Generative AI applications.
