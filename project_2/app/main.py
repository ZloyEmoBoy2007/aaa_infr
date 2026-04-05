from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.model import EmbeddingService, MODEL_NAME
from app.schemas import EmbedRequest, EmbedResponse, HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = EmbeddingService(MODEL_NAME)
    service.load()
    app.state.embedding_service = service
    yield


app = FastAPI(
    title="rubert-mini-frida inference service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service = getattr(app.state, "embedding_service", None)
    loaded = service is not None and service.is_loaded

    return HealthResponse(
        status="ok" if loaded else "error",
        model_name=MODEL_NAME,
        loaded=loaded,
    )


@app.post("/embed", response_model=EmbedResponse)
def embed(request: EmbedRequest) -> EmbedResponse:
    service = getattr(app.state, "embedding_service", None)
    if service is None or not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    try:
        embedding = service.embed(request.text)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate embedding: {exc}",
        ) from exc

    return EmbedResponse(embedding=embedding)
