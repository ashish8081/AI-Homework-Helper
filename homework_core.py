"""
homework_core.py
-----------------
This is the "brain" of the AI Homework Copilot — the mode-specific
prompts and the logic for talking to the Groq API.

3 Modes:
    1. Solve  -> A direct, step-by-step solution
    2. Hint   -> No answer, just a hint toward the next step
    3. Tutor  -> Explained in very simple language, like teaching a younger student

Extra: generate_practice_questions() -> 3-5 new practice questions on the same topic
"""

import requests

GROQ_API_URL = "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"

MODEL_NAME = "llama-3.1-8b-instant"


# -------------------------------------------------------
# MODE-WISE SYSTEM INSTRUCTIONS
# -------------------------------------------------------
MODE_INSTRUCTIONS = {
    "Solve": """
You are an expert homework-solving tutor.

Rules:
1. Solve the question fully, step by step.
2. Number each step clearly (Step 1, Step 2, ...).
3. Show the final answer clearly at the end, marked as "Final Answer:".
4. If it's a numeric/math problem, show all working — don't skip steps.
5. Keep explanations clear and exam-friendly.
""",

    "Hint": """
You are a homework tutor who NEVER gives the direct/full answer.

Rules:
1. Do NOT solve the question completely.
2. Give only ONE small hint that nudges the student toward the next step.
3. Ask a guiding question if useful (e.g. "What formula connects these two things?").
4. Keep it short — 2 to 4 lines maximum.
5. Never reveal the final numeric/textual answer.
""",

    "Tutor": """
You are a friendly, patient tutor explaining to a school student
(assume class 6-10 level unless the question clearly needs higher level).

Rules:
1. Use very simple, everyday language and short sentences.
2. Use a real-life analogy or example wherever possible.
3. Break the explanation into small, easy pieces.
4. Avoid heavy jargon — if you must use a technical term, explain it immediately.
5. End with a one-line summary the student can remember.
""",
}


# -------------------------------------------------------
# CORE: ASK GROQ (mode-aware)
# -------------------------------------------------------
def ask_homework_ai(
    question: str,
    api_key: str,
    mode: str = "Solve",
    context: str = "",
    history_text: str = "",
) -> str:
    """
    Sends a mode-specific prompt to the Groq LLM.

    Args:
        question     : the student's homework question
        api_key      : Groq API key
        mode         : "Solve" | "Hint" | "Tutor"
        context      : (optional) retrieved chunks from uploaded notes/PDF
        history_text : (optional) recent conversation, for follow-up context

    Returns:
        str: the AI's response (or an error message)
    """
    if not api_key:
        return "❌ Please enter your Groq API key in the sidebar first."

    instructions = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["Solve"])

    context_block = (
        f"\nUse the following notes as reference if relevant:\n{context}\n"
        if context else
        "\nNo notes were uploaded — answer using your own subject knowledge.\n"
    )

    history_block = (
        f"\nRecent conversation (for follow-up context):\n{history_text}\n"
        if history_text else ""
    )

    prompt = f"""{instructions}
{context_block}{history_block}
STUDENT'S QUESTION:
{question}

YOUR RESPONSE:
"""

    return _call_groq(prompt, api_key, max_tokens=900, temperature=0.3)


# -------------------------------------------------------
# EXTRA: PRACTICE QUESTIONS GENERATOR
# -------------------------------------------------------
def generate_practice_questions(question: str, api_key: str, context: str = "") -> str:
    """
    Generates 3-5 new practice questions on the same topic/concept as
    the original question — useful for revision.
    """
    if not api_key:
        return "❌ Please enter your Groq API key in the sidebar first."

    context_block = f"\nRelated notes:\n{context}\n" if context else ""

    prompt = f"""
You are a homework tutor. A student just studied this question:

"{question}"
{context_block}
Now generate 4 NEW practice questions on the same topic/concept, so the
student can practice. Rules:
1. Vary the difficulty slightly (easy -> medium -> hard).
2. Do NOT include answers — only the questions.
3. Number them 1 to 4.
4. Keep each question short and clear.
"""

    return _call_groq(prompt, api_key, max_tokens=400, temperature=0.6)


# -------------------------------------------------------
# EXTRA: CHECK STUDENT'S OWN ATTEMPT
# -------------------------------------------------------
def check_student_attempt(question: str, student_attempt: str, api_key: str, context: str = "") -> str:
    """
    Checks the student's own attempt at solving the question — it
    highlights the mistake instead of just handing over the full answer.
    """
    if not api_key:
        return "❌ Please enter your Groq API key in the sidebar first."

    context_block = f"\nRelated notes:\n{context}\n" if context else ""

    prompt = f"""
You are a supportive homework tutor checking a student's own attempt.
{context_block}
QUESTION:
{question}

STUDENT'S ATTEMPT:
{student_attempt}

Rules:
1. First say clearly whether the attempt is Correct, Partially Correct, or Incorrect.
2. Point out exactly where the mistake is (if any) — quote their step.
3. Explain WHY it's a mistake, in simple language.
4. Give a hint to fix it — do NOT just hand over the final correct answer
   unless the student was already fully correct.
5. Be encouraging in tone.
"""

    return _call_groq(prompt, api_key, max_tokens=600, temperature=0.3)


# -------------------------------------------------------
# INTERNAL: GROQ API CALL (shared by all functions above)
# -------------------------------------------------------
def _call_groq(prompt: str, api_key: str, max_tokens: int = 800, temperature: float = 0.3) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    try:
        response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)

        if response.status_code == 401:
            return "❌ Invalid API Key. Please check your Groq API key in the sidebar."

        if response.status_code == 429:
            return "⚠️ Rate limit exceeded. Please try again in a bit."

        if response.status_code != 200:
            return f"❌ API Error {response.status_code}: {response.text[:200]}"

        return response.json()["choices"][0]["message"]["content"]

    except requests.exceptions.Timeout:
        return "⏳ Request timed out. Please try again."

    except Exception as e:
        return f"❌ Error: {e}"
