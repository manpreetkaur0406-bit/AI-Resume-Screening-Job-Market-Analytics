import re

import pandas as pd
import plotly.express as px
import pdfplumber
import streamlit as st

# set_page_config must be the FIRST Streamlit command
st.set_page_config(
    page_title="AI Resume Screening & Job Market Analytics",
    page_icon="🤖",
    layout="wide",
)

# python-docx is needed only for DOCX resumes. If it is missing, the app still runs.
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

# scikit-learn is needed only for the ML salary model. If it is missing, the app still runs.
try:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Exchange rate used for all INR conversions (update when needed)
USD_TO_INR = 87

# Newer Streamlit versions use width="stretch"; older ones use use_container_width=True
try:
    _ST_VERSION = tuple(int(p) for p in st.__version__.split(".")[:2])
except Exception:
    _ST_VERSION = (0, 0)
STRETCH = {"width": "stretch"} if _ST_VERSION >= (1, 50) else {"use_container_width": True}


def show_chart(fig):
    st.plotly_chart(fig, **STRETCH)


def show_df(data):
    st.dataframe(data, **STRETCH)


# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data
def load_csv(path, compression=None):
    return pd.read_csv(path, compression=compression)


def safe_load(path, compression=None):
    try:
        return load_csv(path, compression)
    except Exception as e:
        st.sidebar.error(f"{path}: {e}")
        return None


salary_df = safe_load("ds_salaries.csv")
jobs_df = safe_load("DataAnalyst.csv.zip", compression="zip")

EXP_ORDER = ["Entry", "Mid", "Senior", "Executive"]
SIZE_ORDER = ["Small", "Medium", "Large"]

if salary_df is not None:
    salary_df = salary_df.drop(columns=["Unnamed: 0"], errors="ignore")
    salary_df["salary_in_inr"] = salary_df["salary_in_usd"] * USD_TO_INR

    # Readable labels instead of short codes
    salary_df["experience_level"] = salary_df["experience_level"].map(
        {"EN": "Entry", "MI": "Mid", "SE": "Senior", "EX": "Executive"}
    ).fillna(salary_df["experience_level"])
    salary_df["employment_type"] = salary_df["employment_type"].map(
        {"FT": "Full-time", "PT": "Part-time", "CT": "Contract", "FL": "Freelance"}
    ).fillna(salary_df["employment_type"])
    salary_df["company_size"] = salary_df["company_size"].map(
        {"S": "Small", "M": "Medium", "L": "Large"}
    ).fillna(salary_df["company_size"])
    salary_df["remote_label"] = salary_df["remote_ratio"].map(
        {0: "On-site", 50: "Hybrid", 100: "Remote"}
    ).fillna(salary_df["remote_ratio"].astype(str))


# ============================================================
# MAIN JOB ROLES (same roles used in ATS and Job Recommendation)
# ============================================================
def to_main_role(title):
    """Map a raw job title from ds_salaries.csv to one of the 10 main roles (or None)."""
    t = str(title).lower()
    if "nlp" in t or "natural language" in t:
        return "NLP Engineer"
    if "computer vision" in t:
        return "Computer Vision Engineer"
    if re.search(r"\bbi\b", t) or "business intelligence" in t:
        return "BI Analyst"
    if "business" in t and "analyst" in t:
        return "Business Analyst"
    if "machine learning" in t:
        return "Machine Learning Engineer"
    if re.search(r"\bai\b", t) or "artificial intelligence" in t:
        return "AI Engineer"
    if "data engineer" in t:
        return "Data Engineer"
    if "data scientist" in t:
        return "Data Scientist"
    if "data analyst" in t:
        return "Data Analyst"
    if "python" in t:
        return "Python Developer"
    return None


if salary_df is not None:
    salary_df["main_role"] = salary_df["job_title"].apply(to_main_role)


# ============================================================
# SKILL DATA
# ============================================================
ROLE_SKILLS = {
    "Data Analyst": ["python", "sql", "excel", "power bi", "tableau", "pandas", "numpy", "statistics"],
    "Data Scientist": ["python", "machine learning", "statistics", "pandas", "numpy", "scikit-learn", "sql", "data science"],
    "Machine Learning Engineer": ["python", "machine learning", "scikit-learn", "tensorflow", "pytorch", "numpy", "pandas", "deep learning", "git"],
    "AI Engineer": ["python", "machine learning", "deep learning", "tensorflow", "pytorch", "nlp", "computer vision", "git"],
    "Business Analyst": ["excel", "sql", "power bi", "tableau", "statistics", "business analysis", "communication"],
    "BI Analyst": ["sql", "power bi", "tableau", "excel", "data visualization", "statistics"],
    "Data Engineer": ["python", "sql", "spark", "hadoop", "etl", "aws", "azure", "data engineering"],
    "NLP Engineer": ["python", "nlp", "machine learning", "deep learning", "tensorflow", "pytorch", "transformers", "hugging face"],
    "Computer Vision Engineer": ["python", "computer vision", "opencv", "deep learning", "tensorflow", "pytorch", "cnn", "image processing"],
    "Python Developer": ["python", "django", "flask", "fastapi", "sql", "git", "api"],
}

SKILL_DATABASE = [
    "python", "sql", "excel", "power bi", "tableau", "machine learning",
    "deep learning", "statistics", "data science", "pandas", "numpy",
    "scikit-learn", "tensorflow", "keras", "aws", "azure", "git", "github",
    "docker", "linux", "mysql", "postgresql", "mongodb", "oracle", "r",
    "spark", "hadoop", "flask", "streamlit", "opencv", "nlp",
    "computer vision", "matplotlib", "plotly", "data visualization", "etl",
]

# Include every role skill so role-wise scoring can detect all of them
SKILL_DATABASE = sorted(set(SKILL_DATABASE) | {s for skills in ROLE_SKILLS.values() for s in skills})

# Other ways people write the same skill on a resume
SKILL_ALIASES = {
    "power bi": ["powerbi"],
    "scikit-learn": ["sklearn", "scikit learn"],
    "machine learning": ["ml"],
    "deep learning": ["dl"],
    "nlp": ["natural language processing"],
    "tensorflow": ["tensor flow"],
    "postgresql": ["postgres"],
    "excel": ["ms excel", "microsoft excel"],
    "statistics": ["statistical analysis"],
    "data visualization": ["data visualisation"],
    "hugging face": ["huggingface"],
    "opencv": ["open cv"],
    "mongodb": ["mongo db"],
    "fastapi": ["fast api"],
}

PRETTY_NAMES = {
    "sql": "SQL", "nlp": "NLP", "aws": "AWS", "etl": "ETL", "api": "API", "r": "R",
    "cnn": "CNN", "opencv": "OpenCV", "mysql": "MySQL", "postgresql": "PostgreSQL",
    "mongodb": "MongoDB", "tensorflow": "TensorFlow", "pytorch": "PyTorch",
    "power bi": "Power BI", "fastapi": "FastAPI", "numpy": "NumPy",
    "scikit-learn": "Scikit-learn", "github": "GitHub", "hadoop": "Hadoop",
}


def pretty(skill):
    return PRETTY_NAMES.get(skill, skill.title())


def skill_regex(skill):
    """Whole-word regex for a skill and its aliases, so 'r' does not match every word."""
    names = [skill] + SKILL_ALIASES.get(skill, [])
    body = "|".join(re.escape(n) for n in names)
    return rf"(?<![a-z0-9])(?:{body})(?![a-z0-9])"


def has_skill(skill, text):
    return re.search(skill_regex(skill), text) is not None


def extract_skills(text):
    return sorted({s for s in SKILL_DATABASE if has_skill(s, text)})


def resume_quality_checks(text):
    """Basic resume quality checks used for the 30% quality part of the ATS score."""
    words = len(text.split())
    return {
        "Email address": bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)),
        "Phone number": bool(re.search(r"\+?\d[\d\s\-()]{8,}\d", text)),
        "Education section": any(w in text for w in ["education", "bachelor", "b.tech", "degree", "university", "college"]),
        "Experience / Internship": any(w in text for w in ["experience", "internship", "work history"]),
        "Projects": "project" in text,
        "Skills section": "skills" in text,
        "LinkedIn / GitHub link": "linkedin" in text or "github" in text,
        "Good length (200-1200 words)": 200 <= words <= 1200,
    }


def rank_roles(candidate_skills):
    """Match the resume skills against every role and sort from best to worst."""
    rows = []
    for role, required in ROLE_SKILLS.items():
        matched = [s for s in required if s in candidate_skills]
        missing = [s for s in required if s not in candidate_skills]
        rows.append({
            "Role": role,
            "Match": len(matched) / len(required) * 100,
            "Matched Skills": matched,
            "Missing Skills": missing,
        })
    return pd.DataFrame(rows).sort_values("Match", ascending=False).reset_index(drop=True)


def estimate_to_inr(text):
    """Convert strings like '$37K-$66K (Glassdoor est.)' to INR (lakh per year)."""
    nums = re.findall(r"\$\s*(\d+(?:\.\d+)?)\s*K", str(text), flags=re.I)
    if not nums:
        return text
    lakhs = [float(n) * 1000 * USD_TO_INR / 100000 for n in nums]
    return " - ".join(f"₹{v:.1f} Lakh" for v in lakhs) + " per year"


def jobs_with_inr(df):
    df = df.copy()
    if "Salary Estimate" in df.columns:
        df["Salary Estimate (INR)"] = df["Salary Estimate"].apply(estimate_to_inr)
        df = df.drop(columns=["Salary Estimate"])
    return df


def top_paying_titles(df, n=10, min_count=3):
    """Average salary per job title. Titles with very few records are ignored when possible."""
    g = df.groupby("job_title")["salary_in_inr"].agg(["mean", "count"])
    if (g["count"] >= min_count).any():
        g = g[g["count"] >= min_count]
    g = g.sort_values("mean", ascending=False).head(n).reset_index()
    return g.rename(columns={"mean": "salary_in_inr"})


@st.cache_data
def job_skill_demand():
    """Number of job listings that mention each skill (from DataAnalyst.csv.zip)."""
    if jobs_df is None or "Job Description" not in jobs_df.columns:
        return None
    desc = jobs_df["Job Description"].astype(str).str.lower()
    rows = [
        {"Skill": pretty(s), "Job Listings": int(desc.str.contains(skill_regex(s), regex=True).sum())}
        for s in SKILL_DATABASE
    ]
    out = pd.DataFrame(rows).sort_values("Job Listings", ascending=False)
    return out[out["Job Listings"] > 0].head(15)


# ============================================================
# SALARY MODEL (Random Forest)
# ============================================================
ML_FEATURES = ["main_role", "experience_level", "company_size", "remote_label"]
ML_CATEGORICAL = ML_FEATURES  # all four are text columns

if SKLEARN_AVAILABLE:
    @st.cache_resource(show_spinner="Training Random Forest model...")
    def train_salary_model(data):
        X, y = data[ML_FEATURES], data["salary_in_inr"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = Pipeline([
            ("prep", ColumnTransformer(
                [("cat", OneHotEncoder(handle_unknown="ignore"), ML_CATEGORICAL)],
                remainder="passthrough")),
            ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                         random_state=42, n_jobs=-1)),
        ])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        return model, r2_score(y_test, pred), mean_absolute_error(y_test, pred)


def need_salary_data():
    if salary_df is None:
        st.error("❌ ds_salaries.csv could not be loaded.")
        st.stop()


# ============================================================
# NAVIGATION
# ============================================================
MENU_ITEMS = [
    "🏠 Home",
    "📊 EDA",
    "📄 ATS Score",
    "💼 Job Recommendation",
    "📈 Salary Analytics",
    "💰 Salary Prediction",
    "ℹ️ About",
]
menu = st.sidebar.radio("📌 Navigation", MENU_ITEMS)


# ============================================================
# HOME
# ============================================================
if menu == "🏠 Home":
    st.title("🤖 AI Resume Screening & Job Market Analytics")
    st.markdown(
        """
        Welcome to the **AI Resume Screening & Job Market Analytics** platform.

        Upload your resume to get an ATS score, find the job role that suits you best,
        predict salaries, and explore job market trends.
        """
    )
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 Resume Support", "PDF & DOCX")
    c2.metric("💼 Job Listings", f"{len(jobs_df):,}" if jobs_df is not None else "N/A")
    c3.metric("📈 Salary Records", f"{len(salary_df):,}" if salary_df is not None else "N/A")
    c4.metric("🤖 AI Modules", len(MENU_ITEMS) - 2)

    st.markdown("---")
    if jobs_df is not None:
        st.subheader("🗂️ Sample Job Listings")
        show_df(jobs_with_inr(jobs_df).head())


# ============================================================
# EDA (simple)
# ============================================================
elif menu == "📊 EDA":
    need_salary_data()
    st.title("📊 Salary Data Analysis")
    st.write("A quick look at the salary dataset: what it contains and what affects pay.")

    df = salary_df.copy()

    # 1. Overview and data quality
    st.subheader("1️⃣ Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isna().sum().sum()))
    c4.metric("Duplicate Rows", int(df.duplicated().sum()))
    show_df(df.head())

    # 2. Salary distribution
    st.subheader("2️⃣ Salary Distribution")
    fig = px.histogram(df, x="salary_in_inr", nbins=30)
    fig.update_layout(xaxis_title="Salary (₹)", yaxis_title="Count")
    show_chart(fig)

    # 3. Salary by experience level
    st.subheader("3️⃣ Average Salary by Experience Level")
    exp_salary = df.groupby("experience_level")["salary_in_inr"].mean().reset_index()
    fig = px.bar(exp_salary, x="experience_level", y="salary_in_inr",
                 category_orders={"experience_level": EXP_ORDER}, text_auto=".2s")
    fig.update_layout(xaxis_title="Experience Level", yaxis_title="Average Salary (₹)")
    show_chart(fig)

    # 4. Salary by main job role
    st.subheader("4️⃣ Average Salary by Job Role")
    role_salary = (df.dropna(subset=["main_role"])
                   .groupby("main_role")["salary_in_inr"].mean().reset_index())
    if role_salary.empty:
        st.info("No salary records match the main job roles.")
    else:
        fig = px.bar(role_salary, x="salary_in_inr", y="main_role", orientation="h",
                     text_auto=".2s")
        fig.update_layout(xaxis_title="Average Salary (₹)", yaxis_title="Job Role",
                          yaxis={"categoryorder": "total ascending"})
        show_chart(fig)

    # 5. Key findings
    st.subheader("5️⃣ Key Findings")
    best_exp = exp_salary.sort_values("salary_in_inr", ascending=False).iloc[0]
    st.write(f"- Average salary is ₹{df['salary_in_inr'].mean():,.0f}; "
             f"the median is ₹{df['salary_in_inr'].median():,.0f}.")
    st.write(f"- **{best_exp['experience_level']}** level earns the most on average.")
    if not role_salary.empty:
        best_role = role_salary.sort_values("salary_in_inr", ascending=False).iloc[0]
        st.write(f"- Highest paying role: **{best_role['main_role']}**.")


# ============================================================
# ATS SCORE (simple)
# ============================================================
elif menu == "📄 ATS Score":
    st.title("📄 ATS Resume Score")

    target_role = st.selectbox("🎯 Target Job Role", list(ROLE_SKILLS.keys()))

    uploaded_file = st.file_uploader(
        "Upload Resume", type=["pdf", "docx"], help="Supported formats: PDF, DOCX"
    )

    if uploaded_file is None:
        st.info("📂 Please upload your resume in PDF or DOCX format.")
        st.stop()

    is_pdf = uploaded_file.name.lower().endswith(".pdf")
    is_docx = uploaded_file.name.lower().endswith(".docx")

    if is_docx and not DOCX_AVAILABLE:
        st.error("❌ DOCX support needs the 'python-docx' package. "
                 "Add it to requirements.txt, or upload a PDF instead.")
        st.stop()

    # Extract text
    resume_text = ""
    try:
        if is_pdf:
            with pdfplumber.open(uploaded_file) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        resume_text += text.lower() + " "
        else:
            doc = Document(uploaded_file)
            for para in doc.paragraphs:
                resume_text += para.text.lower() + " "
            # Skills are often placed inside tables in DOCX resumes
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        resume_text += cell.text.lower() + " "
    except Exception as e:
        st.error(f"Could not read the resume: {e}")
        st.stop()

    if not resume_text.strip():
        st.error("❌ No text could be extracted. The file may be a scanned image; "
                 "please upload a text-based PDF or DOCX.")
        st.stop()

    # Extract skills and save them for the Job Recommendation page
    resume_skills = extract_skills(resume_text)
    st.session_state["resume_skills"] = resume_skills
    st.session_state["target_role"] = target_role

    # Score = 70% skill match for the chosen role + 30% resume quality
    required_skills = ROLE_SKILLS[target_role]
    matched_skills = [s for s in required_skills if s in resume_skills]
    missing_skills = [s for s in required_skills if s not in resume_skills]
    skill_score = len(matched_skills) / len(required_skills) * 100

    quality_checks = resume_quality_checks(resume_text)
    quality_score = sum(quality_checks.values()) / len(quality_checks) * 100

    ats_score = 0.7 * skill_score + 0.3 * quality_score

    st.success("✅ Resume uploaded successfully!")

    st.subheader("📊 Your ATS Score")
    m1, m2, m3 = st.columns(3)
    m1.metric("Overall ATS Score", f"{ats_score:.0f}%")
    m2.metric(f"Skill Match ({target_role})", f"{skill_score:.0f}%")
    m3.metric("Resume Quality", f"{quality_score:.0f}%")
    st.progress(int(min(ats_score, 100)))
    st.caption("Overall score = 70% skill match + 30% resume quality.")

    left, right = st.columns(2)
    with left:
        st.subheader("✅ Matched Skills")
        if matched_skills:
            st.success(", ".join(pretty(s) for s in matched_skills))
        else:
            st.warning("No matching skills found.")
    with right:
        st.subheader("❌ Missing Skills")
        if missing_skills:
            st.error(", ".join(pretty(s) for s in missing_skills))
        else:
            st.success("Your resume has all the required skills.")

    with st.expander("🧾 Resume quality checklist"):
        for label, ok in quality_checks.items():
            st.write(f"{'✅' if ok else '❌'} {label}")

    if ats_score >= 80:
        st.success("Excellent resume! It matches most of the required skills.")
    elif ats_score >= 60:
        st.info("Good resume. Adding the missing skills can improve your score.")
    elif ats_score >= 40:
        st.warning("Average score. Consider adding more relevant skills.")
    else:
        st.error("Low score. Add more relevant technical skills to improve your chances.")

    st.info("➡️ Open the **Job Recommendation** page to see which job suits your resume best.")


# ============================================================
# JOB RECOMMENDATION (based on the resume)
# ============================================================
elif menu == "💼 Job Recommendation":
    st.title("💼 Job Recommendation")
    st.write("The best-suited jobs for you, based on the skills found in your resume.")
    st.markdown("---")

    if "resume_skills" not in st.session_state:
        st.warning("📄 Please upload your resume first on the ATS Score page.")
        st.stop()

    candidate_skills = sorted({s.lower().strip() for s in st.session_state["resume_skills"] if s})

    if not candidate_skills:
        st.error("❌ No technical skills were detected in your resume.")
        st.info("Add skills such as Python, SQL, Machine Learning, Excel, etc. and upload again.")
        st.stop()

    st.subheader("🧠 Skills Found in Your Resume")
    st.write(", ".join(pretty(s) for s in candidate_skills))
    st.markdown("---")

    ranked = rank_roles(candidate_skills)
    best = ranked.iloc[0]

    # ----- Most suitable job -----
    st.subheader("🏆 Most Suitable Job For You")
    st.success(f"🎯 {best['Role']} — {best['Match']:.0f}% match")
    st.progress(int(min(best["Match"], 100)))
    st.write("**Why:** your resume has "
             f"{len(best['Matched Skills'])} of the {len(best['Matched Skills']) + len(best['Missing Skills'])} "
             f"skills this role needs: {', '.join(pretty(s) for s in best['Matched Skills']) or 'none'}.")
    if best["Missing Skills"]:
        st.write("**Learn next to improve:** " + ", ".join(pretty(s) for s in best["Missing Skills"]))

    if best["Match"] >= 70:
        st.info("Your profile is strongly aligned with this role. Apply with confidence.")
    elif best["Match"] >= 40:
        st.info("You have a good base. Add the skills above and build a project to become a stronger fit.")
    else:
        st.warning("Your match is still low. Learn the skills above and add them to your resume.")

    # ----- Other suitable jobs -----
    st.markdown("---")
    st.subheader("💼 Other Suitable Jobs")
    others = ranked.iloc[1:4]
    for _, rec in others.iterrows():
        st.write(f"**{rec['Role']}** — {rec['Match']:.0f}% match")
        st.progress(int(min(rec["Match"], 100)))
        if rec["Missing Skills"]:
            st.caption("Missing: " + ", ".join(pretty(s) for s in rec["Missing Skills"]))

    # ----- Comparison chart -----
    st.markdown("---")
    st.subheader("📊 Match With All Roles")
    fig = px.bar(ranked, x="Match", y="Role", orientation="h", text="Match")
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
    fig.update_layout(xaxis_title="Skill Match (%)", yaxis_title="Job Role",
                      xaxis_range=[0, 110], yaxis={"categoryorder": "total ascending"})
    show_chart(fig)

    # ----- Real job listings that match the resume -----
    st.markdown("---")
    st.subheader("🧾 Matching Job Listings")
    st.caption("From the DataAnalyst.csv.zip dataset (Glassdoor); salaries converted from USD to INR.")

    needed_cols = ["Job Title", "Job Description", "Company Name", "Location"]
    if jobs_df is None or not all(c in jobs_df.columns for c in needed_cols):
        st.warning("Job listings dataset (DataAnalyst.csv.zip) is not available or has different columns.")
    else:
        jobs = jobs_df.copy()
        desc = jobs["Job Description"].astype(str).str.lower()

        match_counts = pd.Series(0, index=jobs.index)
        for skill in candidate_skills:
            match_counts += desc.str.contains(skill_regex(skill), regex=True).astype(int)
        jobs["Match Count"] = match_counts

        min_match = min(2, len(candidate_skills))
        top_jobs = (jobs[jobs["Match Count"] >= min_match]
                    .sort_values("Match Count", ascending=False).head(5))

        if top_jobs.empty:
            st.info("No job listings matched your skills.")
        else:
            for idx, row in top_jobs.iterrows():
                percent = min(int(row["Match Count"] / len(candidate_skills) * 100), 100)
                job_skills = [s for s in candidate_skills if has_skill(s, desc[idx])]
                company = str(row["Company Name"]).split("\n")[0]

                st.markdown("---")
                st.subheader(f"💼 {row['Job Title']}")
                st.write(f"🏢 {company}  |  📍 {row['Location']}")
                if "Salary Estimate" in jobs.columns:
                    st.write(f"💵 {estimate_to_inr(row['Salary Estimate'])}")
                st.progress(percent)
                st.write(f"⭐ {percent}% of your skills match: " + ", ".join(pretty(s) for s in job_skills))
                with st.expander("📄 View Job Description"):
                    st.write(row["Job Description"])


# ============================================================
# SALARY ANALYTICS
# ============================================================
elif menu == "📈 Salary Analytics":
    need_salary_data()
    st.title("📈 Salary Analytics Dashboard")
    st.write("Business insights from the Data Science job market: what pays more, and which skills are in demand.")

    df = salary_df.copy()
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💰 Average Salary", f"₹ {df['salary_in_inr'].mean():,.0f}")
    c2.metric("📈 Highest Salary", f"₹ {df['salary_in_inr'].max():,.0f}")
    c3.metric("📉 Lowest Salary", f"₹ {df['salary_in_inr'].min():,.0f}")
    c4.metric("🌍 Countries", df["company_location"].nunique())
    st.markdown("---")

    st.subheader("💼 Average Salary by Experience Level")
    avg_salary = df.groupby("experience_level")["salary_in_inr"].mean().reset_index()
    fig = px.bar(avg_salary, x="experience_level", y="salary_in_inr", color="salary_in_inr",
                 category_orders={"experience_level": EXP_ORDER},
                 text_auto=".2s", title="Average Salary by Experience Level")
    fig.update_layout(xaxis_title="Experience Level", yaxis_title="Average Salary (₹)")
    show_chart(fig)

    st.subheader("🏆 Top 10 Highest Paying Job Titles")
    st.caption("Job titles with fewer than 3 records are ignored when enough data is available.")
    top_jobs = top_paying_titles(df)
    fig = px.bar(top_jobs, x="salary_in_inr", y="job_title", orientation="h",
                 color="salary_in_inr", text_auto=".2s")
    fig.update_layout(xaxis_title="Average Salary (₹)", yaxis_title="Job Title",
                      yaxis={"categoryorder": "total ascending"})
    show_chart(fig)

    st.subheader("📅 Average Salary by Experience Level and Year")
    heat = df.groupby(["experience_level", "work_year"])["salary_in_inr"].mean().reset_index()
    heat["work_year"] = heat["work_year"].astype(str)
    fig = px.density_heatmap(heat, x="work_year", y="experience_level", z="salary_in_inr",
                             histfunc="avg", category_orders={"experience_level": EXP_ORDER},
                             color_continuous_scale="Blues", text_auto=".2s")
    fig.update_layout(xaxis_title="Work Year", yaxis_title="Experience Level")
    show_chart(fig)

    st.subheader("🏠 Average Salary by Work Type")
    remote_salary = df.groupby("remote_label")["salary_in_inr"].mean().reset_index()
    fig = px.bar(remote_salary, x="remote_label", y="salary_in_inr", color="salary_in_inr",
                 text_auto=".2s")
    fig.update_layout(xaxis_title="Work Type", yaxis_title="Average Salary (₹)")
    show_chart(fig)

    st.subheader("💵 Average Salary by Company Size")
    company_salary = df.groupby("company_size")["salary_in_inr"].mean().reset_index()
    fig = px.bar(company_salary, x="company_size", y="salary_in_inr", color="salary_in_inr",
                 category_orders={"company_size": SIZE_ORDER}, text_auto=".2s")
    fig.update_layout(xaxis_title="Company Size", yaxis_title="Average Salary (₹)")
    show_chart(fig)

    st.subheader("🌍 Top Hiring Countries")
    countries = df["company_location"].value_counts().head(10).reset_index()
    countries.columns = ["Country", "Jobs"]
    show_chart(px.bar(countries, x="Country", y="Jobs", color="Jobs", text_auto=True))

    st.subheader("🏢 Company Size Distribution")
    company_df = df["company_size"].value_counts().reset_index()
    company_df.columns = ["Company Size", "Count"]
    show_chart(px.pie(company_df, names="Company Size", values="Count", hole=0.4))

    st.subheader("📋 Employment Type")
    employment_df = df["employment_type"].value_counts().reset_index()
    employment_df.columns = ["Employment Type", "Count"]
    show_chart(px.bar(employment_df, x="Employment Type", y="Count", color="Count",
                      text_auto=True))

    # Skill demand from real job listings
    st.markdown("---")
    st.subheader("🛠️ Most In-Demand Skills in Job Listings")
    demand = job_skill_demand()
    if demand is None or demand.empty:
        st.warning("Job listings dataset (DataAnalyst.csv.zip) is not available, "
                   "so skill demand cannot be shown.")
    else:
        fig = px.bar(demand, x="Job Listings", y="Skill", orientation="h",
                     color="Job Listings", text_auto=True,
                     title="Number of Job Listings Mentioning Each Skill")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        show_chart(fig)
        st.info(f"Most requested skill: **{demand.iloc[0]['Skill']}** "
                f"({int(demand.iloc[0]['Job Listings']):,} listings).")

    # Key insights
    st.markdown("---")
    st.subheader("🔑 Key Insights")
    best_exp = avg_salary.sort_values("salary_in_inr", ascending=False).iloc[0]
    best_remote = remote_salary.sort_values("salary_in_inr", ascending=False).iloc[0]
    st.write(f"- **{best_exp['experience_level']}** level has the highest average salary "
             f"(₹{best_exp['salary_in_inr']:,.0f}).")
    st.write(f"- **{best_remote['remote_label']}** roles pay the most on average "
             f"(₹{best_remote['salary_in_inr']:,.0f}).")
    st.write(f"- The top-paying job title is **{top_jobs.iloc[0]['job_title']}** "
             f"(₹{top_jobs.iloc[0]['salary_in_inr']:,.0f} on average).")


# ============================================================
# SALARY PREDICTION (INR) - simple
# ============================================================
elif menu == "💰 Salary Prediction":
    st.title("💰 Salary Prediction")
    st.write("Estimate the yearly salary for a job using a Random Forest model trained on real salary data.")
    st.markdown("---")

    need_salary_data()
    if not SKLEARN_AVAILABLE:
        st.warning("This page needs the 'scikit-learn' package. Add it to requirements.txt.")
        st.stop()

    # Only the main job roles (rows whose title maps to one of the 10 roles)
    role_df = salary_df[salary_df["main_role"].notna()]
    if role_df.empty:
        st.error("No salary records match the main job roles.")
        st.stop()

    model, r2, mae = train_salary_model(role_df[ML_FEATURES + ["salary_in_inr"]])

    available_roles = [r for r in ROLE_SKILLS if r in set(role_df["main_role"])]

    c1, c2 = st.columns(2)
    job_title = c1.selectbox("💼 Job Role", available_roles)
    experience = c2.selectbox(
        "👨‍💻 Experience Level",
        [e for e in EXP_ORDER if e in set(role_df["experience_level"])])

    c3, c4 = st.columns(2)
    company_size = c3.selectbox(
        "🏢 Company Size",
        [s for s in SIZE_ORDER if s in set(role_df["company_size"])])
    work_type = c4.selectbox("🏠 Work Type", sorted(role_df["remote_label"].unique()))

    if st.button("💰 Predict Salary"):
        input_df = pd.DataFrame([{
            "main_role": job_title,
            "experience_level": experience,
            "company_size": company_size,
            "remote_label": work_type,
        }])
        pred = float(model.predict(input_df)[0])

        st.success("🎉 Prediction completed")
        m1, m2 = st.columns(2)
        m1.metric("Yearly Salary", f"₹ {int(pred):,}")
        m2.metric("Monthly Salary", f"₹ {int(pred / 12):,}")
        st.info(f"📊 Likely range: ₹ {int(max(pred - mae, 0)):,}  -  ₹ {int(pred + mae):,}")
        st.caption("Based on global salary data (USD converted to INR), so Indian market salaries may differ.")


# ============================================================
# ABOUT
# ============================================================
elif menu == "ℹ️ About":
    st.title("ℹ️ About Project")
    st.markdown(
        """
        **AI Resume Screening & Job Market Analytics**

        This project uses Data Analytics to:

        - Analyze resumes and calculate an ATS score
        - Recommend the most suitable job role for your resume
        - Match your skills with real job listings
        - Explore salary data (EDA)
        - Analyze salary trends and skill demand
        - Predict salaries with a Random Forest model

        **Datasets Used**
        - ds_salaries.csv: data science salaries (USD converted to INR)
        - DataAnalyst.csv.zip: job listings

        **Technologies Used**
        - Python
        - Streamlit
        - Pandas
        - Plotly
        - scikit-learn
        - pdfplumber & python-docx

        **Limitations**
        - ATS scoring is keyword-based (70% skill match + 30% resume quality), not a real ATS.
        - The salary dataset is global; the exchange rate is fixed at the value set in the code.
        """
    )
