from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlparse


SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs",
    ".cpp", ".c", ".h", ".cs", ".rb", ".php", ".swift", ".kt",
    ".sql", ".html", ".css", ".md", ".json", ".yaml", ".yml",
}
IGNORED_DIRECTORIES = {
    ".git", ".idea", ".vscode", "__pycache__", "node_modules", "venv",
    ".venv", "dist", "build", "coverage", ".next",
}
MAX_FILE_SIZE = 500_000


@dataclass(frozen=True)
class SourceDocument:
    path: str
    content: str


def clone_github_repository(repository_url: str) -> tuple[tempfile.TemporaryDirectory, Path]:
    """Shallow-clone a public GitHub repository into a temporary directory."""
    parsed = urlparse(repository_url.strip())
    if parsed.scheme not in {"http", "https"} or parsed.netloc not in {"github.com", "www.github.com"}:
        raise ValueError("Enter a public GitHub repository URL, for example https://github.com/owner/repository.")

    path_parts = [part for part in parsed.path.split("/") if part]
    if len(path_parts) < 2:
        raise ValueError("The GitHub URL must include both an owner and repository name.")

    workspace = tempfile.TemporaryDirectory(prefix="gitquery-")
    destination = Path(workspace.name) / "repository"
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repository_url.strip(), str(destination)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except FileNotFoundError as error:
        workspace.cleanup()
        raise RuntimeError("Git is required to index a repository. Install Git and try again.") from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        workspace.cleanup()
        raise RuntimeError("Unable to clone this repository. Confirm that the URL is public and valid.") from error
    return workspace, destination


def load_repository(repository_path: str) -> list[SourceDocument]:
    """Read supported text files from a local repository directory."""
    root = Path(repository_path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Enter a valid local repository directory.")

    documents: list[SourceDocument] = []
    for path in root.rglob("*"):
        if not path.is_file() or any(part in IGNORED_DIRECTORIES for part in path.parts):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS or path.stat().st_size > MAX_FILE_SIZE:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if content.strip():
            documents.append(SourceDocument(path=str(path.relative_to(root)), content=content))

    if not documents:
        raise ValueError("No supported text files were found in this directory.")
    return documents


def chunk_documents(documents: list[SourceDocument], chunk_size: int = 1_200) -> list[SourceDocument]:
    """Split files into overlapping character chunks while retaining file and line context."""
    chunks: list[SourceDocument] = []
    overlap = 200
    for document in documents:
        for start in range(0, len(document.content), chunk_size - overlap):
            text = document.content[start : start + chunk_size]
            if not text.strip():
                continue
            line_number = document.content.count("\n", 0, start) + 1
            chunks.append(SourceDocument(path=f"{document.path}:{line_number}", content=text))
            if start + chunk_size >= len(document.content):
                break
    return chunks
