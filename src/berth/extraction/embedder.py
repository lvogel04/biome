"""very simple embedder for observation embeddings"""

import numpy as np
from numpy.typing import NDArray

DEFAULT_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(
        self,
        model: str = DEFAULT_EMBEDDER,
        batch_size: int = 32,
    ):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.model_name = model
        self.batch_size = batch_size
        self.dimensions = self.model.get_embedding_dimension()

    def embed(self, text: str) -> NDArray[np.float32]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors
