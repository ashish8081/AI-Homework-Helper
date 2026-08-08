import streamlit as st
import os

from rag_core import (
    extract_text,
    extract_text_from_image,
    create_chunks,
    create_vector_store,
    retrieve_answer,
)
from homework_core import (
    ask_homework_ai,
    generate_practice_questions,
    check_student_attempt,
)

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="AI Homework Helper",
    page_icon="🧑‍🏫",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main { padding-top: 2rem; }
.chunk-box {
    background: #f8f9fa;
    border-left: 4px solid #4CAF50;
    padding: 10px 15px;
    margin: 8px 0;
    border-radius: 0 8px 8px 0;
    font-size: 0.85rem;
    color: #333;
}
.score-badge {
    background: #4CAF50;
    color: white;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: bold;
}
.mode-badge {
    display: inline-block;
    background: #eef2ff;
    color: #3730a3;
    padding: 4px 12px;
    border-radius: 14px;
    font-size: 0.8rem;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)



# =========================================================
# GROQ API KEY — loaded from the server, never from the user
# =========================================================
# Priority: Streamlit secrets (.streamlit/secrets.toml) -> environment variable
groq_api_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))

if not groq_api_key or groq_api_key == "gsk_paste_your_own_key_here":
    st.error(
        "⚠️ Server is not configured with a Groq API key yet. "
        "Add it to `.streamlit/secrets.toml` as GROQ_API_KEY = \"your-key\" "
        "(see README) and restart the app."
    )
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.header("⚙️ Settings")
    st.success("✅ AI is ready to use — no API key needed from you!")

    st.divider()

    st.markdown("**🎯 Choose Mode**")
    mode = st.radio(
        "How should the AI help?",
        options=["Solve", "Hint", "Tutor"],
        captions=[
            "Full step-by-step solution",
            "Only a nudge — no direct answer",
            "Explained super simply, like class 8 level",
        ],
    )

    st.divider()

    with st.expander("📚 Optional: Upload notes/PDF (RAG mode)"):
        st.caption("Upload your class notes so answers are grounded in YOUR material.")
        chunk_size = st.slider("Chunk Size (characters)", 500, 2000, 1200, 100)
        overlap = st.slider("Chunk Overlap (characters)", 50, 500, 250, 25)
        top_k = st.slider("Top K Results", 1, 15, 5, 1)
        show_chunks = st.toggle("Show Retrieved Chunks", value=False)

    st.divider()
    st.markdown("**Model Information**")
    st.caption("🔍 Embeddings: all-MiniLM-L6-v2 (Local)")
    st.caption("🤖 LLM: llama-3.1-8b-instant (Groq)")
    st.caption("☁️ Inference: Groq Free Tier")


# =========================================================
# HEADER
# =========================================================
st.title("🧑‍🏫 AI Homework Helper")
st.markdown(
    "Type your question, paste it from your notes, upload a photo, or attach your "
    "class PDF — then pick a mode in the sidebar and let the AI help you learn, "
    "not just copy an answer."
)
st.markdown(f'<span class="mode-badge">Current mode: {mode}</span>', unsafe_allow_html=True)
st.divider()


# =========================================================
# SESSION STATE
# =========================================================
defaults = {
    "chunks": None,
    "index": None,
    "pdf_name": None,
    "chat_history": [],
    "last_question": "",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# STEP 1: GET THE QUESTION (text / image / pdf-notes)
# =========================================================
st.subheader("1️⃣ Give your question")

input_tab, notes_tab = st.tabs(["✍️ Type / 📸 Photo", "📄 Upload Notes (optional)"])

question_text = ""

with input_tab:
    typed_question = st.text_area(
        "Type or paste your homework question",
        placeholder="e.g. Explain Newton's Second Law of Motion with an example.",
        height=100,
    )

    image_file = st.file_uploader(
        "...or upload a photo of the question",
        type=["png", "jpg", "jpeg"],
    )

    ocr_text = ""
    if image_file is not None:
        with st.spinner("📸 Reading text from image..."):
            try:
                ocr_text = extract_text_from_image(image_file)
                if ocr_text:
                    st.success("✅ Text extracted from image:")
                    st.info(ocr_text)
                else:
                    st.warning("⚠️ Couldn't find readable text in the image. Try typing the question instead.")
            except Exception as e:
                st.error(f"❌ {e}")

    question_text = (typed_question.strip() + "\n" + ocr_text.strip()).strip()

with notes_tab:
    uploaded_file = st.file_uploader("Upload your class notes / textbook PDF", type=["pdf"])

    if uploaded_file is not None:
        new_upload = st.session_state.pdf_name != uploaded_file.name

        if new_upload:
            with st.spinner("📖 Processing PDF..."):
                try:
                    raw_text = extract_text(uploaded_file)

                    if not raw_text:
                        st.error("❌ No readable text found in the PDF.")
                    else:
                        chunks = create_chunks(raw_text, chunk_size=chunk_size, overlap=overlap)
                        index = create_vector_store(chunks)

                        st.session_state.chunks = chunks
                        st.session_state.index = index
                        st.session_state.pdf_name = uploaded_file.name

                        st.success(f"✅ {uploaded_file.name} loaded ({len(chunks)} chunks)")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
        else:
            st.info(f"📌 {uploaded_file.name} already loaded ({len(st.session_state.chunks)} chunks)")


# =========================================================
# STEP 2: RUN THE SELECTED MODE
# =========================================================
st.divider()
st.subheader("2️⃣ Get help")

col_ask, col_practice = st.columns([2, 1])
ask_clicked = col_ask.button(f"🚀 {mode} this question", use_container_width=True, type="primary")
practice_clicked = col_practice.button("🔄 Practice Qs", use_container_width=True)

# Retrieve notes context if PDF is loaded
def get_notes_context(question):
    if st.session_state.chunks is None or not question:
        return ""

    results = retrieve_answer(
        question=question,
        chunks=st.session_state.chunks,
        index=st.session_state.index,
        top_k=top_k,
    )
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    if show_chunks and results:
        with st.expander("🔍 Retrieved Context Chunks", expanded=False):
            for i, r in enumerate(results, 1):
                st.markdown(
                    f'<div class="chunk-box"><span class="score-badge">'
                    f'#{i} | Score: {r["score"]:.3f}</span><br><br>{r["text"]}</div>',
                    unsafe_allow_html=True,
                )

    return "\n\n".join(f"[Score: {r['score']:.3f}]\n{r['text']}" for r in results)


if ask_clicked:
    if not question_text:
        st.error("❌ Please type a question, upload a photo, or check the extracted text above.")
    else:
        context = get_notes_context(question_text)

        recent_history = ""
        for msg in st.session_state.chat_history[-4:]:
            recent_history += f"{msg['role']}: {msg['content']}\n"

        with st.spinner(f"🤔 {mode} mode: thinking..."):
            answer = ask_homework_ai(
                question=question_text,
                api_key=groq_api_key,
                mode=mode,
                context=context,
                history_text=recent_history,
            )

        st.session_state.last_question = question_text
        st.session_state.chat_history.append({"role": "user", "content": f"[{mode}] {question_text}"})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})

if practice_clicked:
    q = st.session_state.last_question or question_text
    if not q:
        st.error("❌ Ask a question first (or type one above), then generate practice questions.")
    else:
        context = get_notes_context(q)
        with st.spinner("🧠 Generating practice questions..."):
            practice = generate_practice_questions(q, groq_api_key, context)
        st.session_state.chat_history.append({"role": "assistant", "content": f"**📝 Practice Questions:**\n\n{practice}"})


# =========================================================
# CHAT HISTORY DISPLAY
# =========================================================
if st.session_state.chat_history:
    st.divider()
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


# =========================================================
# STEP 3 (OPTIONAL): CHECK MY OWN ATTEMPT
# =========================================================
st.divider()
with st.expander("✅ Already tried it yourself? Get your attempt checked"):
    student_attempt = st.text_area(
        "Paste your own attempt / working here",
        placeholder="e.g. F = ma, so F = 5 x 2 = 10 N",
        height=100,
    )
    if st.button("Check my attempt"):
        q = st.session_state.last_question or question_text
        if not q:
            st.error("❌ First ask/select a question above.")
        elif not student_attempt.strip():
            st.error("❌ Please paste your attempt.")
        else:
            context = get_notes_context(q)
            with st.spinner("🔍 Checking your attempt..."):
                feedback = check_student_attempt(q, student_attempt, groq_api_key, context)
            st.markdown(feedback)


# =========================================================
# HOW IT WORKS (shown when nothing has happened yet)
# =========================================================
if not st.session_state.chat_history:
    st.divider()
    with st.expander("ℹ️ How does this work?"):
        st.markdown("""
| Step | Description |
|------|-------------|
| ✍️ Question | Type it, paste it, or upload a photo (OCR) |
| 📄 Notes (optional) | Upload your class PDF for grounded answers |
| 🎯 Mode | Pick Solve / Hint / Tutor |
| 🤖 Answer | Groq's LLaMA 3.1 responds in that mode's style |
| 🔄 Practice | Generate similar questions to test yourself |
| ✅ Check | Paste your own attempt and get mistake-level feedback |

No API key needed on your end — it's already configured on the server.
""")

st.divider()
st.caption("Built with ❤️ using Streamlit · FAISS · SentenceTransformers · Tesseract OCR · Groq Free Inference")
