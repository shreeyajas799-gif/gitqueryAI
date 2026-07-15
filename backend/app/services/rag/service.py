from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from app.services.embeddings.vector_store import LocalVectorStore, SearchResult
from app.services.parser.repository_loader import (
    chunk_documents,
    clone_github_repository,
    load_repository,
)

load_dotenv(Path(__file__).resolve().parents[3] / ".env")


@dataclass(frozen=True)
class RagResponse:
    answer: str
    sources: list[SearchResult]


class RepositoryRagService:
    def __init__(self, repository_url: str) -> None:
        self.workspace, repository_path = clone_github_repository(repository_url)
        try:
            documents = load_repository(str(repository_path))
            self.file_count = len(documents)
            self.store = LocalVectorStore(chunk_documents(documents))
        except Exception:
            self.workspace.cleanup()
            raise
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    def close(self) -> None:
        """Delete the temporary repository clone."""
        self.workspace.cleanup()

    def ask(self, question: str) -> RagResponse:
        sources = self.store.search(question)
        if not sources:
            return RagResponse(
                answer="I could not find a matching code section. Try using function names, file names, or more specific terms.",
                sources=[],
            )

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("Add your GROQ_API_KEY to backend/.env before asking a question.")

        context = "\n\n".join(
            f"--- {source.path} ---\n{source.content[:3_500]}" for source in sources
        )
        completion = Groq(api_key=api_key).chat.completions.create(
            model=self.model,
            temperature=0.2,
            max_completion_tokens=800,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise codebase assistant. Answer only from the supplied "
                        "repository context. If the context is insufficient, say so plainly. "
                        "Mention relevant file paths when useful."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nRepository context:\n{context}",
                },
            ],
        )
        answer = completion.choices[0].message.content or "The model returned no answer."
        return RagResponse(answer=answer, sources=sources)
