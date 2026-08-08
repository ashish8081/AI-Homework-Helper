# 🧑‍🏫 AI Homework Helper

An AI-powered homework assistant built with **Streamlit, FAISS, Sentence Transformers, Tesseract OCR, and Groq LLM**.

Unlike a plain ChatGPT wrapper, this app guides students through **3 distinct modes** instead of just spitting out answers:

- 🧩 **Solve Mode** — full step-by-step solution with a clear final answer
- 💡 **Hint Mode** — gives only a nudge toward the next step, never the answer
- 👩‍🏫 **Tutor Mode** — explains like a patient teacher, class 8-level simple language

Plus:
- 📸 Upload a **photo of the question** (OCR extracts the text automatically)
- 📄 Upload your **class notes/PDF** — answers get grounded in your own material (RAG)
- 🔄 **Practice question generator** — auto-creates similar questions to revise with
- ✅ **Attempt checker** — paste your own working and get mistake-level feedback (not just "wrong")

---

## 🏗️ Architecture

```text
Student
   │
   ├── Types question  ─┐
   ├── Uploads photo    ─┼──► OCR / direct text ──► Question Text
   └── Uploads notes PDF ┘         │
                                   ▼
                         (optional) RAG retrieval
                         from uploaded notes (FAISS)
                                   │
                                   ▼
                    Mode-specific prompt (Solve / Hint / Tutor)
                                   │
                                   ▼
                          Groq LLaMA 3.1 (8B Instant)
                                   │
                                   ▼
                    Answer  +  Practice Questions (optional)
                            +  Attempt Checker (optional)
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|----------|
| Streamlit | Web application UI |
| PyPDF | PDF text extraction |
| Tesseract OCR (pytesseract) | Extract text from homework photos |
| Sentence Transformers | Text embeddings (`all-MiniLM-L6-v2`) |
| FAISS | Vector database for semantic search over notes |
| Groq API | LLM inference |
| LLaMA 3.1 8B Instant | Answer / hint / explanation generation |

---

## 📂 Project Structure

```text
AI-Homework-Helper/
│
├── app.py              # Streamlit UI — all 3 modes, PDF/photo input, practice Qs
├── rag_core.py          # PDF/image text extraction, chunking, FAISS retrieval
├── homework_core.py     # Mode-specific prompts + Groq API calls
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone <your-repo-url>
cd AI-Homework-Helper

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### OCR (photo upload) needs Tesseract installed separately:

- **Linux:** `sudo apt install tesseract-ocr`
- **Mac:** `brew install tesseract`
- **Windows:** https://github.com/UB-Mannheim/tesseract/wiki

(If you skip this, everything still works — just type/paste the question instead of uploading a photo.)

---

## 🔑 Groq API Key (set up once, server-side — users never see it)

Instead of every student needing their own key, **you** (the developer) set
one key on the server. Students just open the app and use it — no key box,
no signup.

1. Get a free key from **https://console.groq.com**
2. Open `.streamlit/secrets.toml` in the project (already created for you)
3. Replace the placeholder with your real key:

```toml
GROQ_API_KEY = "gsk_your_real_key_here"
```

That's it. `app.py` automatically reads this at startup — no sidebar input,
no `.env` needed locally.

**Deploying to Streamlit Community Cloud?** Don't upload `secrets.toml` —
instead paste the same `GROQ_API_KEY = "..."` line into
**App settings → Secrets** in the Streamlit Cloud dashboard. It works the
same way.

⚠️ `.streamlit/secrets.toml` is already in `.gitignore` — never commit your
real key to a public GitHub repo.

---

## ▶️ Run

```bash
streamlit run app.py
```

Open: `http://localhost:8501`

---

## 🎯 Example Questions to Try

```text
Solve mode : Solve for x: 2x + 5 = 17
Hint mode  : Explain how to balance this chemical equation: H2 + O2 -> H2O
Tutor mode : What is Newton's Second Law of Motion?
```

---

## 📈 Future Improvements

- Multiple PDF / multi-subject notes support
- Source citations for RAG answers
- Progress dashboard (topics practiced, streaks)
- Voice input for questions
- Multi-language support (Hindi/Hinglish explanations)

---

## ⭐ If you like this project

Give the repository a star ⭐
