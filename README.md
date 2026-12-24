# RAG-based Knowledge Assistant

A multi-document Streamlit demo. Upload PDF, TXT, and Markdown files, then ask questions across the uploaded knowledge base. The app embeds document chunks, retrieves relevant passages, and generates answers grounded in those passages with source filenames.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
export OPENAI_API_KEY='your-key'  # Windows PowerShell: $env:OPENAI_API_KEY='your-key'
streamlit run app.py
```

Requires an OpenAI API key. Scanned/image-only PDFs need OCR before upload. Do not commit API keys.