# DevSpark RAG Knowledge Assistant

An AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG).

The application allows users to ask questions about the **DevSpark Generative AI Engineering — Level 01 Course Outline** and receive context-based answers using information retrieved from the document.

## Project Overview

This project demonstrates how Retrieval-Augmented Generation works in a practical AI application.

Instead of relying only on an LLM's pre-trained knowledge, the application retrieves relevant information from a custom knowledge source and provides it to the language model as context before generating an answer.

### Version 1 Scope

- Work with one predefined PDF document.
- Extract text from the PDF.
- Split the extracted text into smaller chunks.
- Generate vector embeddings.
- Store embeddings in FAISS.
- Retrieve relevant information using semantic search.
- Generate answers using the SenseNova language model.
- Display answers and relevant source references.

### Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| RAG Framework | LangChain |
| PDF Processing | PyMuPDF |
| Text Embeddings | BAAI/bge-small-en-v1.5 |
| Vector Store | FAISS |
| Language Model | SenseNova |
| Version Control | Git & GitHub |

## RAG Workflow

1. Load the predefined PDF document.
2. Extract its text.
3. Split the text into smaller chunks.
4. Generate embeddings for each chunk.
5. Store embeddings in FAISS.
6. Convert the user's question into an embedding.
7. Retrieve the most relevant chunks.
8. Pass the retrieved context and question to SenseNova.
9. Generate a context-grounded response.
10. Return the answer with source references.

## Project Structure

```text
devspark-rag-knowledge-assistant/
├── backend/
│   ├── app/
│   │   ├── rag/
│   │   │   ├── ingestion.py
│   │   │   ├── retrieval.py
│   │   │   ├── generation.py
│   │   │   └── service.py
│   │   ├── main.py
│   │   └── config.py
│   └── requirements.txt
├── frontend/
│   └── app.py
├── data/
│   ├── source/
│   └── vector_store/
├── .env.example
├── .gitignore
└── README.md
```

## Future Improvements

### Version 2 — Multiple Document Support

- Add document upload functionality.
- Support multiple PDF documents.
- Process uploaded documents dynamically.
- Generate and store embeddings for new documents.
- Retrieve information across multiple documents.
- Display document-specific source references.

## Project Status

Version 1 — Initial development.

## Author

**DevSpark**

Building practical AI and Generative AI applications.