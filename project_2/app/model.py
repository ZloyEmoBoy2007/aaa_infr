from sentence_transformers import SentenceTransformer

MODEL_NAME = "sergeyzh/rubert-mini-frida"


class EmbeddingService:
    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self.model: SentenceTransformer | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def embed(self, text: str) -> list[float]:
        if self.model is None:
            raise RuntimeError("Model is not loaded")

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()
