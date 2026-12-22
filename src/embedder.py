"""very simple embedder for behavior embeddings"""

from sentence_transformers import SentenceTransformer
import numpy as np
from numpy.typing import NDArray


class Embedder():
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 32):
        self.model = SentenceTransformer(model)
        self.batch_size = batch_size

    def embed(self, text: str) -> NDArray[np.float32]:
        return self.embed_batch([text])[0]
        

    def embed_batch(self, texts: list[str]) -> NDArray[np.float32]:
        vectors = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vectors

