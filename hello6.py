import os
import streamlit as st
import chromadb
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# ---------- Setup ---------- #

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ---------- Cached Resources ---------- #

@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_llm():
    return genai.GenerativeModel(
        model_name="gemini-2.5-flash-lite",
        system_instruction=(
            "Answer using only the context provided. "
            "If the answer is not in the context, say 'I don't have that information.'"
        ),
    )

# ---------- Chunking ---------- #

def overlapping_chunks(text, n=3, overlap=1):
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    step = n - overlap
    chunks = []

    for i in range(0, len(sentences), step):
        group = sentences[i:i + n]
        if group:
            chunks.append(". ".join(group) + ".")

    return chunks

# ---------- Indexing ---------- #

@st.cache_resource
def build_collection(text):
    embed_model = load_embed_model()

    chunks = overlapping_chunks(text)

    client = chromadb.Client()

    try:
        client.delete_collection("rag_collection")
    except:
        pass

    collection = client.create_collection("rag_collection")

    embeddings = embed_model.encode(chunks).tolist()
    ids = [f"c_{i}" for i in range(len(chunks))]

    collection.add(documents=chunks, embeddings=embeddings, ids=ids)

    return collection, len(chunks)

# ---------- Query ---------- #

def ask(question, collection):
    embed_model = load_embed_model()
    llm = load_llm()

    results = collection.query(
        query_embeddings=embed_model.encode([question]).tolist(),
        n_results=3,
    )

    used_chunks = results["documents"][0]
    context = "\n\n".join(f"- {c}" for c in used_chunks)

    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    answer = llm.generate_content(prompt).text.strip()

    return answer, used_chunks

# ---------- UI ---------- #

st.title("📄 Document Q&A")
st.write("Upload a text file and ask questions about it.")

uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])

# Disable input until file uploaded (D)
question = st.text_input(
    "Ask a question about the document:",
    disabled=uploaded_file is None,
    placeholder="Upload a document first..." if uploaded_file is None else "Type your question...",
)

if uploaded_file:
    text = uploaded_file.read().decode("utf-8")

    # A — Document preview
    with st.expander("Document preview"):
        st.text(text[:500] + "..." if len(text) > 500 else text)

    # C — Safe indexing
    try:
        with st.spinner("Indexing document..."):
            collection, chunk_count = build_collection(text)

        st.success(f"Indexed {chunk_count} chunks from {uploaded_file.name}")

        # B — Short document warning
        if chunk_count < 3:
            st.warning("This document is very short. Results may be limited.")

    except Exception as e:
        st.error(f"Failed to index document: {e}")
        st.stop()

    # Ask question
    if question.strip():
        try:
            with st.spinner("Thinking..."):
                answer, sources = ask(question, collection)

            st.markdown("### Answer")
            st.write(answer)

            st.markdown("### Sources")
            for i, source in enumerate(sources, 1):
                st.markdown(f"*[{i}]* {source}")

        except Exception as e:
            st.error(f"Failed to generate answer: {e}")
            st.stop()

else:
    st.info("Upload a document to get started.")