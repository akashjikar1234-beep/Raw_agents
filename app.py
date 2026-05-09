import streamlit as st
from loader import load_and_chunk_pdf
from vectordb import create_vectorstore, get_retriever
from rag import build_qa_chain, get_answer

# ─── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind AI",
    page_icon="🧠",
    layout="centered"
)

# ─── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Global ── */
* { font-family: 'DM Sans', sans-serif; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0a0a0f;
    color: #e8e8f0;
}

[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 20% 20%, #0d1117 0%, #0a0a0f 60%),
                radial-gradient(ellipse at 80% 80%, #0f0d1a 0%, transparent 60%);
}

/* ── Hide default streamlit elements ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ── Main container ── */
.block-container {
    max-width: 780px;
    padding: 2rem 2rem 4rem;
}

/* ── Hero Header ── */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
    position: relative;
}

.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid #2a2a4a;
    border-radius: 100px;
    padding: 6px 18px;
    font-size: 12px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #7c7cff;
    margin-bottom: 1.5rem;
    font-family: 'DM Sans', sans-serif;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3.2rem;
    font-weight: 800;
    line-height: 1.1;
    margin: 0 0 1rem;
    background: linear-gradient(135deg, #ffffff 0%, #a0a0ff 50%, #6060dd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-size: 1rem;
    color: #6b6b8a;
    font-weight: 300;
    letter-spacing: 0.3px;
}

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: linear-gradient(135deg, #0f0f1a, #13131f) !important;
    border: 1.5px dashed #2a2a4a !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
    transition: border-color 0.3s ease !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: #5050cc !important;
}

[data-testid="stFileUploader"] label {
    color: #8080bb !important;
    font-size: 0.9rem !important;
}

/* ── Text input ── */
[data-testid="stTextInput"] input {
    background: #0f0f1a !important;
    border: 1.5px solid #1e1e35 !important;
    border-radius: 12px !important;
    color: #e8e8f0 !important;
    padding: 0.8rem 1.2rem !important;
    font-size: 0.95rem !important;
    transition: border-color 0.3s ease !important;
}

[data-testid="stTextInput"] input:focus {
    border-color: #5050cc !important;
    box-shadow: 0 0 0 3px rgba(80, 80, 204, 0.15) !important;
}

[data-testid="stTextInput"] input::placeholder {
    color: #3a3a5a !important;
}

/* ── Buttons ── */
[data-testid="stButton"] button {
    background: linear-gradient(135deg, #4040bb, #5050dd) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.6rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.5px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(80, 80, 220, 0.3) !important;
}

[data-testid="stButton"] button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(80, 80, 220, 0.5) !important;
}

/* ── Success / Info alerts ── */
[data-testid="stAlert"] {
    background: #0d1f0d !important;
    border: 1px solid #1a3a1a !important;
    border-radius: 12px !important;
    color: #6abf6a !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] {
    color: #7c7cff !important;
}

/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid #1a1a2e !important;
    margin: 2rem 0 !important;
}

/* ── Chat bubbles ── */
.chat-question {
    background: linear-gradient(135deg, #12122a, #1a1a35);
    border: 1px solid #2a2a4a;
    border-radius: 16px 16px 16px 4px;
    padding: 1rem 1.4rem;
    margin: 1rem 0 0.5rem;
    color: #c0c0e0;
    font-size: 0.95rem;
    position: relative;
}

.chat-question::before {
    content: '🙋';
    position: absolute;
    top: -10px;
    left: 12px;
    font-size: 16px;
}

.chat-answer {
    background: linear-gradient(135deg, #0f1a2a, #0d1520);
    border: 1px solid #1a2a3a;
    border-left: 3px solid #5050cc;
    border-radius: 4px 16px 16px 16px;
    padding: 1rem 1.4rem;
    margin: 0.5rem 0 1.5rem;
    color: #a0c0e0;
    font-size: 0.95rem;
    line-height: 1.6;
    position: relative;
}

.chat-answer::before {
    content: '🤖';
    position: absolute;
    top: -10px;
    right: 12px;
    font-size: 16px;
}

/* ── Section label ── */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.75rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #3a3a6a;
    margin-bottom: 0.8rem;
    margin-top: 1.5rem;
}

/* ── Stats bar ── */
.stats-bar {
    display: flex;
    gap: 1rem;
    background: #0f0f1a;
    border: 1px solid #1a1a2e;
    border-radius: 12px;
    padding: 1rem 1.4rem;
    margin: 1rem 0;
}

.stat-item {
    flex: 1;
    text-align: center;
}

.stat-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: #7c7cff;
}

.stat-label {
    font-size: 0.75rem;
    color: #4a4a6a;
    margin-top: 2px;
}
</style>
""", unsafe_allow_html=True)

# ─── Hero Section ──────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">✦ Powered by OpenAI + FAISS</div>
    <div class="hero-title">DocMind AI</div>
    <div class="hero-sub">Upload any PDF and have an intelligent conversation with it</div>
</div>
""", unsafe_allow_html=True)

# ─── Session State ─────────────────────────────────────────────
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

# ─── PDF Upload ────────────────────────────────────────────────
st.markdown('<div class="section-label">📁 Upload Document</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["pdf"], label_visibility="collapsed")

if uploaded_file and st.session_state.qa_chain is None:
    with st.spinner("🔮 Reading your document..."):
        chunks = load_and_chunk_pdf(uploaded_file)
        vectorstore = create_vectorstore(chunks)
        retriever = get_retriever(vectorstore)
        qa_chain = build_qa_chain(retriever)

        st.session_state.qa_chain = qa_chain
        st.session_state.pdf_name = uploaded_file.name
        st.session_state.chunk_count = len(chunks)

    st.success(f"✅ **{uploaded_file.name}** is ready!")

    # Stats bar
    st.markdown(f"""
    <div class="stats-bar">
        <div class="stat-item">
            <div class="stat-value">{len(chunks)}</div>
            <div class="stat-label">Text Chunks</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">FAISS</div>
            <div class="stat-label">Vector Store</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">GPT</div>
            <div class="stat-label">AI Model</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── Chat Interface ────────────────────────────────────────────
if st.session_state.qa_chain:
    st.markdown('<div class="section-label">💬 Ask Anything</div>', unsafe_allow_html=True)

    user_question = st.text_input(
        "",
        placeholder="What is this document about?",
        label_visibility="collapsed"
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        ask_btn = st.button("Ask →", use_container_width=True)
    with col2:
        reset_btn = st.button("🔁 New PDF", use_container_width=False)

    if ask_btn and user_question.strip():
        with st.spinner("🤔 Thinking..."):
            answer, sources = get_answer(st.session_state.qa_chain, user_question)

        st.session_state.chat_history.append({
            "question": user_question,
            "answer": answer
        })

    if reset_btn:
        st.session_state.qa_chain = None
        st.session_state.chat_history = []
        st.session_state.pdf_name = ""
        st.rerun()

    # ─── Chat History ──────────────────────────────────────────
    if st.session_state.chat_history:
        st.divider()
        st.markdown('<div class="section-label">🗂️ Conversation</div>', unsafe_allow_html=True)

        for chat in reversed(st.session_state.chat_history):
            st.markdown(f"""
            <div class="chat-question">{chat['question']}</div>
            <div class="chat-answer">{chat['answer']}</div>
            """, unsafe_allow_html=True)