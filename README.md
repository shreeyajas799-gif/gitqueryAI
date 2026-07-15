# GitQuery AI

A lightweight local RAG application for asking questions about a code repository.

## Run

```bash
cd backend
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Add your Groq key to `backend/.env` before starting the app:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

In the sidebar, enter a public GitHub repository URL, such as `https://github.com/owner/repository`, and select **Index repository**. The app shallow-clones the repository into a temporary directory for indexing; Git must be installed on your computer.

The app creates semantic embeddings locally with `sentence-transformers/all-MiniLM-L6-v2` and retrieves the most relevant code chunks. The model downloads automatically on its first use. Groq then generates an answer grounded in those retrieved chunks. No database or FastAPI server is required.
