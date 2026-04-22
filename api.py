from fastapi import FastAPI, File, Form, UploadFile

from utils import (
    calculate_resume_score,
    extract_contact_details,
    extract_skills,
    extract_text,
    load_job_roles,
    prepare_summary,
    role_similarity_score,
    suggest_improvements,
)

app = FastAPI(title="Smart Resume Analyzer API")
JOB_ROLES = load_job_roles()


@app.get("/")
def root():
    return {"message": "Smart Resume Analyzer API is running."}


@app.get("/roles")
def roles():
    return {"available_roles": list(JOB_ROLES.keys())}


@app.post("/analyze")
async def analyze_resume(role: str = Form(...), resume: UploadFile = File(...)):
    file_bytes = await resume.read()
    text = extract_text(resume.filename, file_bytes)
    skills = extract_skills(text)
    contact = extract_contact_details(text)
    role_data = JOB_ROLES[role]
    score_data = calculate_resume_score(skills, role_data, text)
    similarity = role_similarity_score(text, role_data)
    suggestions = suggest_improvements(score_data, contact)
    summary = prepare_summary(score_data, similarity, skills)

    return {
        "summary": summary,
        "skills": skills,
        "contact": contact,
        "score": score_data,
        "role_similarity": similarity,
        "suggestions": suggestions,
    }
