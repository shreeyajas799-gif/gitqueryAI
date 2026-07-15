from __future__ import annotations

from dataclasses import dataclass

from sentence_transformers import SentenceTransformer

from app.services.parser.repository_loader import SourceDocument


@dataclass(frozen=True)
class SearchResult:
    path: str
    content: str
    score: float


class LocalVectorStore:
    """Semantic vector store using the all-MiniLM-L6-v2 embedding model."""

    def __init__(
        self,
        chunks: list[SourceDocument],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode(
            [f"{chunk.path}\n{chunk.content}" for chunk in chunks],
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def search(self, query: str, limit: int = 4) -> list[SearchResult]:
        query_embedding = self.model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores = (self.embeddings @ query_embedding).cpu().numpy()
        ranked_indices = scores.argsort()[::-1][:limit]
        return [
            SearchResult(
                path=self.chunks[index].path,
                content=self.chunks[index].content,
                score=float(scores[index]),
            )
            for index in ranked_indices
            if scores[index] > 0
        ]
