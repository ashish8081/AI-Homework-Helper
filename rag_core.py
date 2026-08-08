"""
rag_core.py
-----------
All the "heavy lifting" logic lives here:
  - Extracting text from a PDF
  - Splitting text into chunks
  - Converting chunks into embeddings and storing them in FAISS
  - Finding the most relevant chunks for a question (semantic search)
  - Extracting question text from a photo (OCR)

app.py only handles the UI — all the "AI logic" lives here, which keeps
the code clean and reusable.
"""

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import re

from PIL import Image
import pytesseract


# -------------------------------------------------------
# MODEL LOADING (loaded once, not on every call)
# -------------------------------------------------------
# "all-MiniLM-L6-v2" is a small but accurate embedding model.
# It converts text into a 384-dimensional vector so that
# similarity can be computed based on meaning.
model = SentenceTransformer("all-MiniLM-L6-v2")


# -------------------------------------------------------
# STEP 1: EXTRACT TEXT FROM PDF
# -------------------------------------------------------
def extract_text(pdf_file) -> str:
    """
    Extracts plain text from a PDF file, page by page.

    Args:
        pdf_file: file path or Streamlit's uploaded file object

    Returns:
        str: full text content of the PDF
    """
    try:
        reader = PdfReader(pdf_file)
        text = ""

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        return text.strip()

    except Exception as e:
        raise Exception(f"PDF reading error: {e}")


# -------------------------------------------------------
# STEP 1B: EXTRACT TEXT FROM A HOMEWORK PHOTO — OCR
# -------------------------------------------------------
def extract_text_from_image(image_file) -> str:
    """
    If a student uploads a photo of their homework question, this
    uses Tesseract OCR to extract the text from that image.

    Note: This requires "tesseract-ocr" to be installed on the system
    (apt install tesseract-ocr). If it isn't found, this function
    raises a clear error instead of crashing.

    Args:
        image_file: image path or Streamlit's uploaded file object

    Returns:
        str: text found in the image
    """
    try:
        image = Image.open(image_file)
        text = pytesseract.image_to_string(image)
        return text.strip()

    except pytesseract.TesseractNotFoundError:
        raise Exception(
            "Tesseract OCR is not installed. Install it with: "
            "'sudo apt install tesseract-ocr' (Linux) or "
            "https://github.com/UB-Mannheim/tesseract/wiki (Windows). "
            "Until then, type/paste the question instead."
        )
    except Exception as e:
        raise Exception(f"Image reading error: {e}")


# -------------------------------------------------------
# STEP 2: SPLIT TEXT INTO CHUNKS
# -------------------------------------------------------
def create_chunks(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """
    Splits large text into smaller, overlapping chunks — this makes
    semantic search more accurate and prevents important sentences
    from being cut off at a chunk boundary.

    Args:
        text       : input text
        chunk_size : max length of each chunk (in characters)
        overlap    : overlap between consecutive chunks

    Returns:
        list[str]: list of chunks
    """
    if not text:
        return []

    text = re.sub(r"\s+", " ", text)

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += (chunk_size - overlap)

    return chunks


# -------------------------------------------------------
# STEP 3: BUILD THE FAISS VECTOR STORE
# -------------------------------------------------------
def create_vector_store(chunks: list[str]):
    """
    Converts chunks into embeddings and stores them in a FAISS index
    for semantic search.

    Args:
        chunks: list produced by create_chunks()

    Returns:
        faiss.Index
    """
    if len(chunks) == 0:
        raise ValueError("No chunks found — there is no text to process")

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype("float32"))

    return index


# -------------------------------------------------------
# STEP 4: FIND RELEVANT CHUNKS FOR A QUESTION
# -------------------------------------------------------
def retrieve_answer(
    question: str,
    chunks: list[str],
    index,
    top_k: int = 5
) -> list[dict]:
    """
    Finds the most relevant text chunks for a student's question.

    Args:
        question : the student's question
        chunks   : the original list of chunks
        index    : FAISS index built by create_vector_store()
        top_k    : how many best-matching chunks to return

    Returns:
        list[dict]: [{"score": float, "text": str}, ...]
    """
    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, indices = index.search(
        question_embedding.astype("float32"),
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if 0 <= idx < len(chunks):
            results.append({
                "score": float(score),
                "text": chunks[idx]
            })

    return results
