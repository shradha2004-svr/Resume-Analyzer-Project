import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from utils import (
    analyze_photo,
    calculate_resume_score,
    extract_contact_details,
    extract_skills,
    extract_text,
    keyword_frequency,
    load_job_roles,
    prepare_summary,
    role_similarity_score,
    suggest_improvements,
)

st.set_page_config(
    page_title="Resume Analyzer Dashboard",
    page_icon="📄",
    layout="wide",
)

JOB_ROLES = load_job_roles()

st.markdown("""
<style>
:root {
    --border: #dbe2ea;
    --muted: #5b6b7f;
    --teal: #0f766e;
    --green: #16a34a;
    --red: #dc2626;
    --card: #ffffff;
    --page: #f3f4f6;
    --title: #0f2248;
    --text: #0f172a;
}

.stApp {
    background-color: var(--page);
    color: var(--text);
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 1380px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f8a83 0%, #0f766e 100%);
    padding-top: 1rem;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stFileUploader label,
[data-testid="stSidebar"] .stCheckbox label {
    color: white !important;
    font-weight: 600;
}

.main-header {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 22px;
    padding: 24px 28px;
    margin-bottom: 18px;
    box-shadow: 0 6px 18px rgba(15, 34, 72, 0.06);
}

.main-title {
    font-size: 2.45rem;
    font-weight: 800;
    color: var(--title);
    line-height: 1.1;
    margin-bottom: 0.2rem;
}

.main-subtitle {
    font-size: 1rem;
    color: var(--teal);
    font-weight: 700;
    margin-bottom: 0.55rem;
}

.main-caption {
    color: var(--muted);
    font-size: 1rem;
    line-height: 1.7;
}

.metric-box {
    border: 1px solid var(--border);
    border-radius: 20px;
    background: var(--card);
    padding: 22px;
    min-height: 165px;
    box-shadow: 0 6px 18px rgba(15, 34, 72, 0.05);
}

.metric-circle {
    width: 72px;
    height: 72px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 31px;
    margin-bottom: 14px;
}

.metric-title {
    color: #334155;
    font-size: 1rem;
    margin-bottom: 0.2rem;
    font-weight: 500;
}

.metric-value {
    color: var(--title);
    font-size: 2rem;
    font-weight: 800;
    line-height: 1.08;
    word-break: break-word;
}

.metric-note {
    margin-top: 8px;
    font-size: 0.95rem;
    font-weight: 700;
}

.card {
    border: 1px solid var(--border);
    border-radius: 20px;
    background: var(--card);
    padding: 18px 20px;
    margin-bottom: 16px;
    box-shadow: 0 6px 18px rgba(15, 34, 72, 0.05);
    color: var(--text);
}

.section-title {
    font-size: 1.2rem;
    font-weight: 800;
    color: var(--title);
    margin-bottom: 12px;
}

.skill-tag {
    display: inline-block;
    border: 1px solid #9dd7bf;
    color: #0f766e;
    background: #f0fdf4;
    border-radius: 10px;
    padding: 6px 12px;
    margin: 4px 6px 4px 0;
    font-size: 0.9rem;
    font-weight: 500;
}

.missing-tag {
    display: inline-block;
    border: 1px solid #fecaca;
    color: #dc2626;
    background: #fef2f2;
    border-radius: 10px;
    padding: 6px 12px;
    margin: 4px 6px 4px 0;
    font-size: 0.9rem;
    font-weight: 500;
}

.summary-box {
    border: 1px solid #bfdbfe;
    background: #eff6ff;
    border-radius: 14px;
    padding: 16px;
    color: #1e3a8a;
    line-height: 1.7;
}

.footer-note {
    border: 1px solid #b7e4da;
    background: #ecfdf5;
    border-radius: 14px;
    padding: 14px;
    color: #166534;
    font-weight: 700;
}

.info-list li {
    margin-bottom: 8px;
}

.small-muted {
    color: var(--muted);
    font-size: 0.95rem;
}

.js-plotly-plot, .plotly, .stPlotlyChart {
    background: transparent !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.18);
    border: 1px dashed rgba(255,255,255,0.55);
    border-radius: 16px;
}

.stCheckbox {
    margin-bottom: 0.35rem;
}

/* extracted text area */
[data-testid="stText"] {
    color: var(--text) !important;
}

pre, code {
    color: #111827 !important;
    background: #f8fafc !important;
}

/* make markdown/text readable inside cards */
.card p, .card li, .card div, .card span {
    color: var(--text);
}
</style>
""", unsafe_allow_html=True)


def metric_card(title: str, value: str, note: str, icon: str, circle_bg: str, note_color: str):
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-circle" style="background:{circle_bg};">{icon}</div>
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note" style="color:{note_color};">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown("## 📄 Resume Analyzer")
    st.markdown("### Dashboard")
    st.markdown("### Select Target Role")
    selected_role = st.selectbox("", list(JOB_ROLES.keys()), label_visibility="collapsed")

    st.markdown("### Upload Resume")
    resume_file = st.file_uploader("", type=["pdf", "docx", "txt"], label_visibility="collapsed")

    st.markdown("### Upload Profile Image (optional)")
    profile_image_file = st.file_uploader("", type=["png", "jpg", "jpeg"], label_visibility="collapsed")

    st.markdown("### OPTIONS")
    show_raw_text = st.checkbox("Show extracted text")
    show_keywords = st.checkbox("Show keyword analysis", value=True)

header_col1, header_col2 = st.columns([4.3, 1])

with header_col1:
    st.markdown(
        """
        <div class="main-header">
            <div class="main-title">Smart Resume Analyzer</div>
            <div class="main-subtitle">Face &amp; Skill Detection</div>
            <div class="main-caption">
                Analyze resumes using skill matching, text analysis, profile image checks, and visual dashboards.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_col2:
    st.empty()

if resume_file is None:
    demo_m1, demo_m2, demo_m3, demo_m4 = st.columns(4)

    with demo_m1:
        metric_card("Resume Score", "82%", "Good Match", "📈", "#dff5ea", "#16a34a")
    with demo_m2:
        metric_card("Role Similarity", "76%", "Good", "🎯", "#e8f1ff", "#2563eb")
    with demo_m3:
        metric_card("Skills Detected", "24", "Total Skills", "💼", "#f3e8ff", "#7c3aed")
    with demo_m4:
        metric_card("Missing Required", "5", "Improve Needed", "❌", "#fff1e6", "#ea580c")

    r1c1, r1c2, r1c3 = st.columns([1.2, 1, 1.2])

    with r1c1:
        st.markdown('<div class="card"><div class="section-title">Skill Match Overview</div>', unsafe_allow_html=True)
        demo_df = pd.DataFrame({
            "Category": ["Required Matched", "Required Missing", "Preferred Matched", "Preferred Missing"],
            "Count": [15, 5, 8, 3],
        })
        fig_demo = px.bar(demo_df, x="Category", y="Count", text="Count")
        fig_demo.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title=None,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_demo, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with r1c2:
        st.markdown('<div class="card"><div class="section-title">Resume Section Coverage</div>', unsafe_allow_html=True)
        pie_df = pd.DataFrame({
            "Section": ["Summary", "Experience", "Education", "Skills", "Projects", "Certifications"],
            "Count": [1, 1, 1, 1, 1, 1],
        })
        fig_pie = px.pie(pie_df, names="Section", values="Count", hole=0.55)
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=True,
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with r1c3:
        st.markdown('<div class="card"><div class="section-title">Top Keywords in Resume</div>', unsafe_allow_html=True)
        kw_df = pd.DataFrame({
            "keyword": ["python", "sql", "excel", "data analysis", "machine learning", "power bi", "pandas"],
            "count": [18, 15, 14, 12, 9, 8, 7],
        })
        fig_kw_demo = px.bar(kw_df, x="count", y="keyword", orientation="h", text="count")
        fig_kw_demo.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title=None,
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(categoryorder="total ascending"),
        )
        st.plotly_chart(fig_kw_demo, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    b1, b2, b3 = st.columns([1.1, 1, 1.1])

    with b1:
        st.markdown('<div class="card"><div class="section-title">Contact Information</div>', unsafe_allow_html=True)
        st.write("**Email:** john.doe@email.com")
        st.write("**Phone:** +91 9876543210")
        st.write("**LinkedIn:** linkedin.com/in/johndoe")
        st.write("**GitHub:** github.com/johndoe")
        st.markdown("</div>", unsafe_allow_html=True)

    with b2:
        st.markdown('<div class="card"><div class="section-title">Detected Skills</div>', unsafe_allow_html=True)
        for skill in ["Python", "SQL", "Excel", "Pandas", "NumPy", "Power BI", "Machine Learning", "NLP"]:
            st.markdown(f"<span class='skill-tag'>{skill}</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with b3:
        st.markdown('<div class="card"><div class="section-title">Missing Required Skills</div>', unsafe_allow_html=True)
        for skill in ["AWS", "Data Modeling", "DAX", "BigQuery", "Cloud Computing"]:
            st.markdown(f"<span class='missing-tag'>{skill}</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.1, 1.2, 1.1])

    with c1:
        st.markdown('<div class="card"><div class="section-title">Suggestions to Improve</div>', unsafe_allow_html=True)
        st.markdown("""
        <ul class="info-list">
            <li>Add more indicators and metrics to your projects.</li>
            <li>Include AWS or cloud related experience.</li>
            <li>Highlight data modeling experience.</li>
            <li>Add relevant certifications.</li>
            <li>Show measurable impact of your work.</li>
        </ul>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="card"><div class="section-title">Profile Image Analysis</div>', unsafe_allow_html=True)
        st.info("Upload a profile image to show face detection and image quality analysis here.")
        st.markdown("</div>", unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="card"><div class="section-title">Summary</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="summary-box">
                This resume matches well with the selected role. Most required skills are present,
                but improving the missing skills and adding stronger project impact will make it better.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.markdown("<div class='footer-note'>Overall Recommendation: Strong Candidate ⭐</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.stop()

resume_bytes = resume_file.read()
text = extract_text(resume_file.name, resume_bytes)
skills = extract_skills(text)
contact = extract_contact_details(text)
role_data = JOB_ROLES[selected_role]
score_data = calculate_resume_score(skills, role_data, text)
similarity = role_similarity_score(text, role_data)
summary = prepare_summary(score_data, similarity, skills)
suggestions = suggest_improvements(score_data, contact)

section_df = pd.DataFrame({
    "Section": list(score_data["sections"].keys()),
    "Present": [1 if v else 0 for v in score_data["sections"].values()],
})

matched_df = pd.DataFrame({
    "Category": ["Required Matched", "Required Missing", "Preferred Matched", "Preferred Missing"],
    "Count": [
        len(score_data["required_found"]),
        len(score_data["missing_required"]),
        len(score_data["preferred_found"]),
        len(score_data["missing_preferred"]),
    ],
})

keyword_df = keyword_frequency(text, top_n=10)

m1, m2, m3, m4 = st.columns(4)

with m1:
    note = "Good Match" if score_data["score"] >= 75 else "Average Match" if score_data["score"] >= 55 else "Needs Improvement"
    color = "#16a34a" if score_data["score"] >= 75 else "#ea580c" if score_data["score"] >= 55 else "#dc2626"
    metric_card("Resume Score", f"{score_data['score']}%", note, "📈", "#dff5ea", color)

with m2:
    note = "Good" if similarity >= 70 else "Moderate" if similarity >= 50 else "Low"
    color = "#2563eb" if similarity >= 70 else "#ea580c" if similarity >= 50 else "#dc2626"
    metric_card("Role Similarity", f"{similarity:.2f}%", note, "🎯", "#e8f1ff", color)

with m3:
    metric_card("Skills Detected", str(len(skills)), "Total Skills", "💼", "#f3e8ff", "#7c3aed")

with m4:
    note = "Improve Needed" if len(score_data["missing_required"]) > 0 else "Complete"
    color = "#ea580c" if len(score_data["missing_required"]) > 0 else "#16a34a"
    metric_card("Missing Required", str(len(score_data["missing_required"])), note, "❌", "#fff1e6", color)

r1c1, r1c2, r1c3 = st.columns([1.2, 1, 1.2])

with r1c1:
    st.markdown('<div class="card"><div class="section-title">Skill Match Overview</div>', unsafe_allow_html=True)
    fig_bar = px.bar(matched_df, x="Category", y="Count", text="Count")
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=None,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r1c2:
    st.markdown('<div class="card"><div class="section-title">Resume Section Coverage</div>', unsafe_allow_html=True)
    fig_pie = px.pie(section_df, names="Section", values="Present", hole=0.55)
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with r1c3:
    st.markdown('<div class="card"><div class="section-title">Top Keywords in Resume</div>', unsafe_allow_html=True)
    if show_keywords and not keyword_df.empty:
        fig_kw = px.bar(keyword_df, x="count", y="keyword", orientation="h", text="count")
        fig_kw.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title=None,
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(categoryorder="total ascending"),
        )
        st.plotly_chart(fig_kw, use_container_width=True)
    else:
        st.info("No keyword data available.")
    st.markdown("</div>", unsafe_allow_html=True)

b1, b2, b3 = st.columns([1.1, 1, 1.1])

with b1:
    st.markdown('<div class="card"><div class="section-title">Contact Information</div>', unsafe_allow_html=True)
    st.write(f"**Email:** {contact['email']}")
    st.write(f"**Phone:** {contact['phone']}")
    st.write(f"**LinkedIn:** {contact['linkedin']}")
    st.write(f"**GitHub:** {contact['github']}")
    st.markdown("</div>", unsafe_allow_html=True)

with b2:
    st.markdown('<div class="card"><div class="section-title">Detected Skills</div>', unsafe_allow_html=True)
    if skills:
        for skill in skills:
            st.markdown(f"<span class='skill-tag'>{skill}</span>", unsafe_allow_html=True)
    else:
        st.info("No skills detected.")
    st.markdown("</div>", unsafe_allow_html=True)

with b3:
    st.markdown('<div class="card"><div class="section-title">Missing Required Skills</div>', unsafe_allow_html=True)
    if score_data["missing_required"]:
        for skill in score_data["missing_required"]:
            st.markdown(f"<span class='missing-tag'>{skill}</span>", unsafe_allow_html=True)
    else:
        st.success("No required skills are missing.")
    st.markdown("</div>", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1.1, 1.2, 1.1])

with c1:
    st.markdown('<div class="card"><div class="section-title">Suggestions to Improve</div>', unsafe_allow_html=True)
    if suggestions:
        for item in suggestions:
            st.write(f"- {item}")
    else:
        st.write("- Add more measurable achievements and stronger role-specific keywords.")
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown('<div class="card"><div class="section-title">Profile Image Analysis</div>', unsafe_allow_html=True)
    if profile_image_file is not None:
        image = Image.open(profile_image_file)
        result = analyze_photo(image)

        i1, i2 = st.columns(2)
        with i1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
        with i2:
            st.image(result["processed_image"], caption="Processed Image", use_container_width=True)

        st.write(f"**Faces Detected:** {result['face_count']}")
        st.write(f"**Brightness Score:** {result['brightness']}")
        st.write(f"**Sharpness Score:** {result['sharpness']}")
        st.markdown("**Image Quality Notes**")
        for note in result["quality_notes"]:
            st.write(f"- {note}")
    else:
        st.info("Upload a profile image to show face detection and quality analysis.")
    st.markdown("</div>", unsafe_allow_html=True)

with c3:
    st.markdown('<div class="card"><div class="section-title">Summary</div>', unsafe_allow_html=True)
    st.markdown(f"<div class='summary-box'>{summary}</div>", unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    recommendation = (
        "Strong Candidate ⭐"
        if score_data["score"] >= 75
        else "Average Candidate"
        if score_data["score"] >= 55
        else "Needs Resume Improvement"
    )
    st.markdown(f"<div class='footer-note'>Overall Recommendation: {recommendation}</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

if show_raw_text:
    st.markdown('<div class="card"><div class="section-title">Extracted Resume Text</div>', unsafe_allow_html=True)
    st.text_area(
        "Extracted Resume Text",
        value=text[:12000] if text else "No text found.",
        height=420,
        label_visibility="collapsed",
    )
    st.markdown("</div>", unsafe_allow_html=True)