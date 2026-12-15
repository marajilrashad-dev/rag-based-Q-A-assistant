"""
Chat with your PDF - a beginner-friendly RAG (Retrieval-Augmented Generation) app.

How RAG works in this app (the big picture):
  1. READ     : the PDF is read page by page with pypdf.
  2. CHUNK    : each page's text is cut into small overlapping pieces (chunks).
  3. EMBED    : every chunk is turned into numbers (an embedding) that capture its meaning.
  4. INDEX    : the embeddings are stored in FAISS, a very fast similarity-search library.
  5. RETRIEVE : for a question, FAISS finds the 4 chunks closest in meaning.
  6. GENERATE : only those 4 chunks + the question are sent to the Groq LLM,
                which must answer strictly from them and cite [Page X].
"""

import faiss                                   # fast vector similarity search (CPU version)
import numpy as np                             # arrays for the embeddings
import streamlit as st                         # the web UI
from groq import Groq                          # official Groq SDK
from pypdf import PdfReader                    # PDF text extraction
from io import BytesIO                         # lets pypdf read bytes that are in memory
from sentence_transformers import SentenceTransformer  # turns text into embeddings

# ----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION  (must be the first Streamlit command)
# ----------------------------------------------------------------------------
st.set_page_config(page_title="PDF RAG Q&A", page_icon="📄", layout="wide")

# ----------------------------------------------------------------------------
# 2. SETTINGS - change these numbers to experiment in class
# ----------------------------------------------------------------------------
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 100       # characters shared between neighbouring chunks
TOP_K = 4                 # how many chunks to retrieve for each question
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # small and fast: fits in 1 GB RAM
# Models the user can choose from in the sidebar. If Groq retires one, just edit this list.
GROQ_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
AUTO_OPTION = "Auto (try the next model if one fails)"
TEMPERATURE = 0.1         # low = factual, less "creative"

NOT_FOUND_MESSAGE = "I could not find this information in the uploaded document."

# The system prompt is the "rule book" the LLM must follow.
SYSTEM_PROMPT = f"""You are a careful assistant that answers questions about an uploaded PDF.

STRICT RULES:
1. Answer ONLY using the CONTEXT provided below the question. Never use outside knowledge.
2. Every chunk in the context starts with a page label like [Page 3].
   Cite the page(s) you used, for example: "... as stated in [Page 3]."
3. If the answer is not clearly in the context, reply exactly:
   "{NOT_FOUND_MESSAGE}"
4. Keep the answer clear and concise. Do not invent facts."""


# ----------------------------------------------------------------------------
# 3. CACHED HELPERS
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model (first time only)...")
def load_embedding_model():
    """Load the sentence-transformers model once and reuse it for every run.

    @st.cache_resource keeps the object in memory, so the model is NOT
    reloaded each time the user types a question.
    """
    return SentenceTransformer(EMBEDDING_MODEL)


def extract_pages(file_bytes: bytes):
    """Read the PDF page by page.

    Returns:
        pages   : list of (page_number, text) for pages that contain text
        skipped : number of pages skipped (empty or scanned images)
    """
    reader = PdfReader(BytesIO(file_bytes))
    pages, skipped = [], 0

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""   # extract_text() can return None
        except Exception:
            text = ""                          # a broken page must not crash the app

        text = text.strip()
        if not text:                           # scanned/empty page -> skip it
            skipped += 1
            continue
        pages.append((page_number, text))

    return pages, skipped


def split_into_chunks(text: str, chunk_size: int, overlap: int):
    """Cut text into overlapping chunks.

    Overlap matters: if an important sentence sits at the edge of one chunk,
    the next chunk repeats a little of it, so its meaning is not lost.
    """
    chunks = []
    step = chunk_size - overlap                # how far we move forward each time
    for start in range(0, len(text), step):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(piece)
    return chunks


@st.cache_resource(show_spinner="Reading PDF and building the search index...")
def build_index(file_bytes: bytes, file_name: str):
    """Build the chunks + FAISS index for one PDF.

    Streamlit uses the function ARGUMENTS (file bytes and file name) as the
    cache key. Same PDF  -> cached index is reused instantly.
    New PDF (different bytes or name) -> the index is rebuilt.
    """
    pages, skipped = extract_pages(file_bytes)

    # Build chunks and prefix each one with its page number for citations.
    chunks = []
    for page_number, text in pages:
        for piece in split_into_chunks(text, CHUNK_SIZE, CHUNK_OVERLAP):
            chunks.append(f"[Page {page_number}] {piece}")

    if not chunks:                             # e.g. a fully scanned PDF
        return None, [], skipped

    # Turn every chunk into a vector. normalize_embeddings=True makes all vectors
    # length 1, so the inner product (dot product) equals cosine similarity.
    model = load_embedding_model()
    embeddings = model.encode(chunks, normalize_embeddings=True, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")  # FAISS needs float32

    index = faiss.IndexFlatIP(embeddings.shape[1])   # exact inner-product search
    index.add(embeddings)

    return index, chunks, skipped


# ----------------------------------------------------------------------------
# 4. RETRIEVAL + GENERATION
# ----------------------------------------------------------------------------
def retrieve_chunks(question: str, index, chunks, k: int = TOP_K):
    """Find the k chunks whose meaning is closest to the question."""
    model = load_embedding_model()
    query_vector = model.encode([question], normalize_embeddings=True, convert_to_numpy=True)
    query_vector = query_vector.astype("float32")

    k = min(k, len(chunks))                    # never ask for more than we have
    scores, positions = index.search(query_vector, k)

    results = []
    for score, position in zip(scores[0], positions[0]):
        if position == -1:                     # FAISS returns -1 when nothing is found
            continue
        results.append({"text": chunks[position], "score": float(score)})
    return results


def ask_groq(api_key: str, question: str, retrieved, model_choice: str = AUTO_OPTION):
    """Send the retrieved chunks + question to Groq.

    Returns (answer_text, model_that_answered).
    With "Auto" every model is tried in order; otherwise only the chosen one is used.
    """
    context = "\n\n".join(item["text"] for item in retrieved)
    user_message = f"CONTEXT:\n{context}\n\nQUESTION: {question}"

    client = Groq(api_key=api_key)
    models_to_try = GROQ_MODELS if model_choice == AUTO_OPTION else [model_choice]

    last_error = None
    for model_name in models_to_try:
        try:
            response = client.chat.completions.create(
                model=model_name,
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
            )
            text = response.choices[0].message.content
            if text:                      # real answer -> stop here
                return text, model_name
        except Exception as error:        # this model failed -> try the next one
            last_error = error

    raise RuntimeError(f"Model failed ({models_to_try[-1]}): {last_error}")


def show_chunks_expander(retrieved):
    """Classroom feature: show exactly what the LLM was given."""
    with st.expander("View Retrieved RAG Chunks"):
        for rank, item in enumerate(retrieved, start=1):
            st.markdown(f"**Chunk {rank}** (similarity: {item['score']:.3f})")
            st.text(item["text"])
            st.divider()


# ----------------------------------------------------------------------------
# 5. SIDEBAR: PDF upload + API key
# ----------------------------------------------------------------------------
st.title("📄 Chat with your PDF (RAG)")
st.caption("Upload a PDF and ask questions. Answers come only from the document, with page citations.")

with st.sidebar:
    st.header("Settings")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    # Look for the key in Streamlit secrets first (safe for Streamlit Cloud).
    api_key = None
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass  # no secrets file locally - that's fine, we ask in the box below

    if api_key:
        st.success("GROQ_API_KEY loaded from secrets.")
    else:
        api_key = st.text_input("GROQ_API_KEY", type="password",
                                help="Get a free key at console.groq.com")

    # Model choice: if one model does not work, pick another one here.
    model_choice = st.selectbox(
        "Model",
        [AUTO_OPTION] + GROQ_MODELS,
        help="If a model stops working, choose a different one.",
    )

# Stop early with friendly instructions if something is missing.
if uploaded_file is None:
    st.info("👈 Upload a PDF in the sidebar to begin.")
    st.stop()
if not api_key:
    st.warning("👈 Enter your GROQ_API_KEY in the sidebar (or add it to Streamlit secrets).")
    st.stop()

# ----------------------------------------------------------------------------
# 6. BUILD (or reuse) THE INDEX
# ----------------------------------------------------------------------------
file_bytes = uploaded_file.getvalue()
file_name = uploaded_file.name

try:
    index, chunks, skipped_pages = build_index(file_bytes, file_name)
except Exception as error:
    st.error(f"Could not read this PDF: {error}")
    st.stop()

if index is None:
    st.error("No readable text found. This PDF may be scanned images, which this app cannot read.")
    st.stop()

st.sidebar.success(f"Indexed {len(chunks)} chunks from '{file_name}'.")
if skipped_pages:
    st.sidebar.warning(f"Skipped {skipped_pages} empty/scanned page(s).")

# ----------------------------------------------------------------------------
# 7. CHAT HISTORY (kept in st.session_state)
# ----------------------------------------------------------------------------
# A new PDF means a new conversation, so clear the old messages.
file_id = f"{file_name}-{len(file_bytes)}"
if st.session_state.get("file_id") != file_id:
    st.session_state["file_id"] = file_id
    st.session_state["messages"] = []

# Replay the whole conversation (Streamlit re-runs the script on every action).
for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("model"):
            st.caption(f"Answered by: {message['model']}")
        if message["role"] == "assistant" and message.get("chunks"):
            show_chunks_expander(message["chunks"])

# ----------------------------------------------------------------------------
# 8. HANDLE A NEW QUESTION
# ----------------------------------------------------------------------------
question = st.chat_input("Ask a question about your PDF...")

if question:
    # Show and store the user's question.
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Retrieve -> Generate -> Display.
    with st.chat_message("assistant"):
        with st.spinner("Searching the document and thinking..."):
            try:
                retrieved = retrieve_chunks(question, index, chunks, k=TOP_K)
                answer, used_model = ask_groq(api_key, question, retrieved, model_choice)
            except Exception as error:
                retrieved, used_model = [], None
                answer = (f"⚠️ Something went wrong: {error}\n\n"
                          "Check your API key and internet connection, or choose another model in the sidebar.")

        st.markdown(answer)
        if used_model:
            st.caption(f"Answered by: {used_model}")
        if retrieved:
            show_chunks_expander(retrieved)

    # Store the answer together with its chunks so the expander survives reruns.
    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "chunks": retrieved, "model": used_model}
    )
