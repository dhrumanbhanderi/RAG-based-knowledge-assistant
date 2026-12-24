import os
from pathlib import Path
import streamlit as st
from pypdf import PdfReader
from openai import OpenAI
import numpy as np

st.set_page_config(page_title="Knowledge Assistant", page_icon="🧠")
st.title("🧠 RAG Knowledge Assistant")
st.write("Upload PDF, TXT, or Markdown files and ask questions across your documents.")

api_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
if not api_key:
    st.info("Set OPENAI_API_KEY in your environment or Streamlit secrets.")
    st.stop()
client = OpenAI(api_key=api_key)

def split_chunks(text, size=850, overlap=120):
    words = text.split()
    step = max(1, size - overlap)
    return [" ".join(words[i:i+size]) for i in range(0, len(words), step) if words[i:i+size]]

def read_upload(file):
    suffix = Path(file.name).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return file.getvalue().decode("utf-8", errors="ignore")

uploads = st.file_uploader("Upload knowledge files", type=["pdf", "txt", "md"], accept_multiple_files=True)
if uploads:
    docs = []
    for file in uploads:
        text = read_upload(file)
        docs.extend((file.name, part) for part in split_chunks(text) if part.strip())
    if not docs:
        st.warning("No readable text found in the uploaded files.")
        st.stop()
    with st.spinner("Building your knowledge index..."):
        vectors = client.embeddings.create(model="text-embedding-3-small", input=[part for _, part in docs])
        matrix = np.array([item.embedding for item in vectors.data])
    st.success(f"Indexed {len(docs)} text chunks from {len(uploads)} file(s).")
    question = st.chat_input("Ask across your documents...")
    if question:
        q = np.array(client.embeddings.create(model="text-embedding-3-small", input=[question]).data[0].embedding)
        scores = matrix @ q / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-10)
        indices = np.argsort(scores)[-5:][::-1]
        context = "\n\n".join(f"[Source: {docs[i][0]}]\n{docs[i][1]}" for i in indices)
        result = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a document-grounded assistant. Use only the retrieved excerpts. If they do not contain the answer, say you cannot find it. Mention source filenames."},
                {"role": "user", "content": f"Retrieved excerpts:\n{context}\n\nQuestion: {question}"}
            ]
        )
        st.markdown(result.choices[0].message.content)
        with st.expander("Sources used"):
            for i in indices:
                st.markdown(f"**{docs[i][0]}**")
                st.write(docs[i][1])
