import io
import json
import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from PyPDF2 import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

SKILL_PATTERNS = [
    "python", "java", "c++", "sql", "mysql", "postgresql", "mongodb", "html", "css", "javascript",
    "react", "node.js", "node", "django", "flask", "fastapi", "streamlit", "pandas", "numpy",
    "matplotlib", "seaborn", "plotly", "opencv", "tensorflow", "keras", "pytorch", "scikit-learn",
    "machine learning", "deep learning", "nlp", "computer vision", "data visualization", "power bi",
    "tableau", "excel", "statistics", "data structures", "algorithms", "oops", "git", "github",
    "linux", "docker", "api", "rest api", "aws", "azure", "gcp", "spark", "pyspark",
    "siem", "wireshark", "network security", "incident response", "risk assessment", "forensics",
    "threat intelligence", "responsive design", "bootstrap", "typescript", "redux", "etl", "reporting"
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "he", "in",
    "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were", "will", "with", "this",
    "i", "you", "your", "we", "our", "their", "they", "them", "my", "me", "am", "about", "into",
    "using", "use", "used", "can", "also", "across", "such", "through", "within", "than", "then"
}


def load_job_roles() -> dict:
    with open(DATA_DIR / "job_roles.json", "r", encoding="utf-8") as f:
        return json.load(f)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    return "\n".join(texts).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs).strip()


def extract_text(file_name: str, file_bytes: bytes) -> str:
    suffix = Path(file_name).suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(file_bytes)
    if suffix == ".docx":
        return extract_text_from_docx(file_bytes)
    if suffix == ".txt":
        return file_bytes.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Please upload PDF, DOCX, or TXT.")


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9+.#\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9+#.]+", normalize_text(text))
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def extract_contact_details(text: str) -> dict:
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    phone_match = re.search(r"(?:\+91[-\s]?)?[6-9]\d{9}", text)
    linkedin_match = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+", text, re.IGNORECASE)
    github_match = re.search(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+", text, re.IGNORECASE)
    return {
        "email": email_match.group(0) if email_match else "Not found",
        "phone": phone_match.group(0) if phone_match else "Not found",
        "linkedin": linkedin_match.group(0) if linkedin_match else "Not found",
        "github": github_match.group(0) if github_match else "Not found"
    }


def extract_skills(text: str) -> list[str]:
    normalized = normalize_text(text)
    found = []
    for skill in SKILL_PATTERNS:
        pattern = rf"(?<!\w){re.escape(skill)}(?!\w)"
        if re.search(pattern, normalized):
            found.append(skill)
    return sorted(set(found))


def estimate_sections(text: str) -> dict:
    lowered = text.lower()
    sections = {
        "education": any(k in lowered for k in ["education", "academic"]),
        "experience": any(k in lowered for k in ["experience", "internship", "work history"]),
        "projects": any(k in lowered for k in ["projects", "project"]),
        "skills": any(k in lowered for k in ["skills", "technical skills"]),
        "certifications": any(k in lowered for k in ["certification", "certifications", "course"]),
        "summary": any(k in lowered for k in ["summary", "profile", "objective"]),
    }
    return sections


def calculate_resume_score(extracted_skills: list[str], role_data: dict, text: str) -> dict:
    required = set(role_data.get("required_skills", []))
    preferred = set(role_data.get("preferred_skills", []))
    found = set(extracted_skills)
    sections = estimate_sections(text)

    required_score = (len(required & found) / len(required) * 50) if required else 0
    preferred_score = (len(preferred & found) / max(len(preferred), 1) * 20)
    section_score = (sum(sections.values()) / len(sections) * 20)

    length_tokens = len(tokenize(text))
    if 250 <= length_tokens <= 900:
        length_score = 10
    elif 150 <= length_tokens < 250 or 900 < length_tokens <= 1200:
        length_score = 6
    else:
        length_score = 3

    total = min(100, round(required_score + preferred_score + section_score + length_score, 2))

    if total >= 80:
        category = "Strong"
    elif total >= 60:
        category = "Average"
    else:
        category = "Needs Improvement"

    return {
        "score": total,
        "category": category,
        "required_found": sorted(required & found),
        "missing_required": sorted(required - found),
        "preferred_found": sorted(preferred & found),
        "missing_preferred": sorted(preferred - found),
        "sections": sections,
    }


def role_similarity_score(resume_text: str, role_data: dict) -> float:
    role_text = " ".join(role_data.get("required_skills", []) + role_data.get("preferred_skills", []))
    corpus = [normalize_text(resume_text), normalize_text(role_text)]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf = vectorizer.fit_transform(corpus)
    score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return round(score * 100, 2)


def keyword_frequency(text: str, top_n: int = 15) -> pd.DataFrame:
    tokens = tokenize(text)
    counts = Counter(tokens)
    common = counts.most_common(top_n)
    return pd.DataFrame(common, columns=["keyword", "count"])


def analyze_photo(image: Image.Image) -> dict:
    rgb = image.convert("RGB")
    np_img = np.array(rgb)
    gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    height, width = gray.shape
    quality_note = []

    if brightness < 70:
        quality_note.append("Image is dark")
    elif brightness > 200:
        quality_note.append("Image is overexposed")
    else:
        quality_note.append("Brightness is acceptable")

    if sharpness < 80:
        quality_note.append("Image appears blurry")
    else:
        quality_note.append("Image sharpness is acceptable")

    quality_note.append(f"Resolution: {width}x{height}")

    boxed = np_img.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 2)

    enhanced = Image.fromarray(boxed)
    enhanced = enhanced.filter(ImageFilter.SHARPEN)
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.1)

    return {
        "face_count": int(len(faces)),
        "brightness": round(brightness, 2),
        "sharpness": round(sharpness, 2),
        "quality_notes": quality_note,
        "processed_image": enhanced,
    }


def suggest_improvements(score_data: dict, contact: dict) -> list[str]:
    suggestions = []
    if score_data["missing_required"]:
        suggestions.append("Add or highlight the missing required skills relevant to the selected role.")
    if not score_data["sections"].get("projects"):
        suggestions.append("Include a dedicated Projects section with technologies and outcomes.")
    if not score_data["sections"].get("summary"):
        suggestions.append("Add a short professional summary or career objective near the top.")
    if contact["linkedin"] == "Not found":
        suggestions.append("Add a LinkedIn profile link to improve professional visibility.")
    if contact["github"] == "Not found":
        suggestions.append("Add a GitHub profile if you have coding projects to showcase.")
    if not suggestions:
        suggestions.append("Your resume already covers the essentials well. Improve by quantifying achievements more clearly.")
    return suggestions


def prepare_summary(score_data: dict, similarity: float, skills: list[str]) -> str:
    return (
        f"Resume category: {score_data['category']}. "
        f"ATS-style score: {score_data['score']}%. "
        f"Role similarity: {similarity}%. "
        f"Total detected skills: {len(skills)}."
    )
