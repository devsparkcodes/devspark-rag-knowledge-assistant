from fastapi import FastAPI

app = FastAPI(
    title="DevSpark RAG Knowledge Assistant",
    description="An AI-powered document question-answering application using RAG.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to DevSpark RAG Knowledge Assistant",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "DevSpark RAG Backend"
    }