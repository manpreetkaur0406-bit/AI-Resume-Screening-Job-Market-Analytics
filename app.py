import re
from collections import Counter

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


resume_df = safe_load("resume_data.csv")
salary_df = safe_load("ds_salaries.csv")
jobs_df = safe_load("DataAnalyst.csv.zip", compression="zip")
people_df = safe_load("01_people.csv")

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

# Include every role skill so role-wise ATS scoring can detect all of them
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


@st.cache_data
def resume_skill_counts():
    """Most common skills in resume_data.csv (works if it has a 'skills' column)."""
    if resume_df is None:
        return None
    col = next((c for c in resume_df.columns if c.lower() in ("skills", "skill")), None)
    if col is None:
        return None
    counts = Counter()
    for val in resume_df[col].dropna().astype(str):
        items = re.findall(r"'([^']+)'", val) or val.split(",")
        counts.update(i.strip().lower() for i in items if i.strip())
    if not counts:
        return None
    return pd.DataFrame(counts.most_common(15), columns=["Skill", "Resumes"])


def build_ats_report(role, ats, skill_score, quality_score, found, matched, missing, checks):
    lines = [
        "ATS RESUME REPORT",
        "=" * 40,
        f"Target role        : {role}",
        f"Overall ATS score  : {ats:.0f}%",
        f"Skill match        : {skill_score:.0f}%",
        f"Resume quality     : {quality_score:.0f}%",
        "",
        "Skills found       : " + (", ".join(pretty(s) for s in found) or "None"),
        "Matched skills     : " + (", ".join(pretty(s) for s in matched) or "None"),
        "Missing skills     : " + (", ".join(pretty(s) for s in missing) or "None"),
        "",
        "Quality checklist:",
    ]
    lines += [f"  [{'x' if ok else ' '}] {label}" for label, ok in checks.items()]
    return "\n".join(lines)


# ============================================================
# SALARY MODEL (Random Forest)
# ============================================================
ML_FEATURES = ["job_title", "experience_level", "employment_type",
               "company_size", "remote_label", "company_location", "work_year"]
ML_CATEGORICAL = ["job_title", "experience_level", "employment_type",
                  "company_size", "remote_label", "company_location"]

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

        This application helps job seekers analyze their resumes, improve ATS scores,
        discover suitable job roles, predict salaries, and explore job market trends.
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
# EDA
# ============================================================
elif menu == "📊 EDA":
    need_salary_data()
    st.title("📊 Exploratory Data Analysis Dashboard")
    st.write("Check data quality, then explore salary trends, job roles and experience levels.")

    df = salary_df.copy()

    # KPIs
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 Total Records", len(df))
    c2.metric("💼 Job Titles", df["job_title"].nunique())
    c3.metric("🌍 Company Countries", df["company_location"].nunique())
    c4.metric("🧑‍💻 Employee Countries", df["employee_residence"].nunique())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💰 Average Salary", f"₹{int(df['salary_in_inr'].mean()):,}")
    c2.metric("📊 Median Salary", f"₹{int(df['salary_in_inr'].median()):,}")
    c3.metric("🚀 Highest Salary", f"₹{int(df['salary_in_inr'].max()):,}")
    c4.metric("📉 Lowest Salary", f"₹{int(df['salary_in_inr'].min()):,}")
    st.markdown("---")

    # Data quality
    st.subheader("🧹 Data Quality Check")
    q1, q2, q3 = st.columns(3)
    q1.metric("Missing Values", int(df.isna().sum().sum()))
    q2.metric("Duplicate Rows", int(df.duplicated().sum()))
    q3.metric("Columns", df.shape[1])
    with st.expander("📋 Column types and missing values"):
        quality = pd.DataFrame({
            "Data Type": df.dtypes.astype(str),
            "Missing": df.isna().sum(),
            "Unique Values": df.nunique(),
        })
        show_df(quality)
    with st.expander("📈 Salary outliers (IQR method)"):
        q1_, q3_ = df["salary_in_inr"].quantile([0.25, 0.75])
        iqr = q3_ - q1_
        outliers = df[(df["salary_in_inr"] > q3_ + 1.5 * iqr) | (df["salary_in_inr"] < q1_ - 1.5 * iqr)]
        st.write(f"{len(outliers)} outlier records found "
                 f"(salary outside ₹{max(q1_ - 1.5 * iqr, 0):,.0f} to ₹{q3_ + 1.5 * iqr:,.0f}).")
        fig = px.box(df, x="salary_in_inr", title="Salary Box Plot")
        fig.update_layout(xaxis_title="Salary (₹)")
        show_chart(fig)
    st.markdown("---")

    # Filters
    st.subheader("🎛️ Dataset Filters")
    col1, col2, col3 = st.columns(3)
    experience = col1.selectbox("Experience Level", ["All"] + sorted(df["experience_level"].unique()))
    employment = col2.selectbox("Employment Type", ["All"] + sorted(df["employment_type"].unique()))
    company_size = col3.selectbox("Company Size", ["All"] + sorted(df["company_size"].unique()))

    col4, col5, col6 = st.columns(3)
    remote = col4.selectbox("Remote Ratio", ["All"] + sorted(df["remote_label"].unique()))
    work_year = col5.selectbox("Work Year", ["All"] + sorted(df["work_year"].astype(str).unique()))
    country = col6.selectbox("Country", ["All"] + sorted(df["company_location"].unique()))

    filtered_df = df.copy()
    if experience != "All":
        filtered_df = filtered_df[filtered_df["experience_level"] == experience]
    if employment != "All":
        filtered_df = filtered_df[filtered_df["employment_type"] == employment]
    if company_size != "All":
        filtered_df = filtered_df[filtered_df["company_size"] == company_size]
    if remote != "All":
        filtered_df = filtered_df[filtered_df["remote_label"] == remote]
    if work_year != "All":
        filtered_df = filtered_df[filtered_df["work_year"].astype(str) == work_year]
    if country != "All":
        filtered_df = filtered_df[filtered_df["company_location"] == country]

    search = st.text_input("🔍 Search Job Title")
    if search:
        filtered_df = filtered_df[
            filtered_df["job_title"].str.contains(search, case=False, na=False)
        ]

    st.success(f"Showing {len(filtered_df)} records")

    if filtered_df.empty:
        st.warning("No records match the selected filters.")
        st.stop()

    st.subheader("📋 Dataset Preview")
    show_df(filtered_df)

    st.download_button(
        "⬇ Download Filtered Dataset",
        filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_salary_dataset.csv",
        mime="text/csv",
    )
    st.markdown("---")

    # Salary distribution
    st.subheader("📊 Salary Distribution (INR)")
    fig = px.histogram(filtered_df, x="salary_in_inr", nbins=30, title="Salary Distribution",
                       color_discrete_sequence=["#4F46E5"])
    fig.update_layout(xaxis_title="Salary (₹)", yaxis_title="Number of Employees")
    show_chart(fig)
    st.info(f"Average Salary: ₹{filtered_df['salary_in_inr'].mean():,.0f}")

    # Salary by experience
    st.subheader("📈 Average Salary by Experience Level")
    exp_salary = filtered_df.groupby("experience_level")["salary_in_inr"].mean().reset_index()
    fig = px.bar(exp_salary, x="experience_level", y="salary_in_inr", color="experience_level",
                 category_orders={"experience_level": EXP_ORDER}, title="Salary by Experience Level")
    fig.update_layout(xaxis_title="Experience Level", yaxis_title="Average Salary (₹)")
    show_chart(fig)

    # Top 10 jobs
    st.subheader("💼 Top 10 Highest Paying Job Roles")
    st.caption("Job titles with fewer than 3 records are ignored when enough data is available.")
    top_jobs = top_paying_titles(filtered_df)
    fig = px.bar(top_jobs, x="salary_in_inr", y="job_title", orientation="h",
                 color="salary_in_inr", title="Top 10 Highest Paying Jobs")
    fig.update_layout(xaxis_title="Average Salary (₹)", yaxis_title="Job Role",
                      yaxis={"categoryorder": "total ascending"})
    show_chart(fig)

    # Top countries
    st.subheader("🌍 Top Countries by Average Salary")
    country_salary = (filtered_df.groupby("company_location")["salary_in_inr"].mean()
                      .sort_values(ascending=False).head(10).reset_index())
    fig = px.bar(country_salary, x="company_location", y="salary_in_inr",
                 color="salary_in_inr", title="Average Salary by Country")
    fig.update_layout(xaxis_title="Country", yaxis_title="Average Salary (₹)")
    show_chart(fig)

    # Remote work
    st.subheader("🏠 Remote Work Distribution")
    remote_df = filtered_df["remote_label"].value_counts().reset_index()
    remote_df.columns = ["Remote Ratio", "Count"]
    show_chart(px.pie(remote_df, names="Remote Ratio", values="Count", title="Remote Work Ratio"))

    # Company size
    st.subheader("🏢 Company Size Distribution")
    company_df = filtered_df["company_size"].value_counts().reset_index()
    company_df.columns = ["Company Size", "Count"]
    show_chart(px.bar(company_df, x="Company Size", y="Count", color="Company Size",
                      category_orders={"Company Size": SIZE_ORDER}, title="Company Size"))

    # Employment type
    st.subheader("💼 Employment Type Distribution")
    employment_df = filtered_df["employment_type"].value_counts().reset_index()
    employment_df.columns = ["Employment Type", "Count"]
    show_chart(px.pie(employment_df, names="Employment Type", values="Count",
                      title="Employment Type Distribution"))

    # Trend
    st.subheader("📅 Salary Trend")
    trend = filtered_df.groupby("work_year")["salary_in_inr"].mean().reset_index()
    trend["work_year"] = trend["work_year"].astype(str)
    fig = px.line(trend, x="work_year", y="salary_in_inr", markers=True,
                  title="Average Salary Trend")
    fig.update_layout(xaxis_title="Work Year", yaxis_title="Average Salary (₹)")
    show_chart(fig)

    # Other datasets used in the project
    st.markdown("---")
    st.subheader("🗂️ Other Datasets")

    if resume_df is not None:
        st.write("**Resume Dataset (resume_data.csv)**")
        show_df(resume_df.head())
        skills_counts = resume_skill_counts()
        if skills_counts is not None:
            fig = px.bar(skills_counts, x="Resumes", y="Skill", orientation="h",
                         title="Most Common Skills in Resume Dataset")
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            show_chart(fig)

    if jobs_df is not None:
        st.write("**Job Listings Dataset (DataAnalyst.csv.zip)** (salary converted to INR)")
        show_df(jobs_with_inr(jobs_df).head())

    if people_df is not None:
        st.write("**People Dataset (01_people.csv)**")
        show_df(people_df.head())


# ============================================================
# ATS SCORE
# ============================================================
elif menu == "📄 ATS Score":
    st.title("📄 ATS Resume Score")

    target_role = st.selectbox("🎯 Target Job Role", list(ROLE_SKILLS.keys()))

    uploaded_file = st.file_uploader(
        "Upload Resume", type=["pdf", "docx"], help="Supported formats: PDF, DOCX"
    )

    jd_text = st.text_area(
        "📝 Job Description (optional)",
        placeholder="Paste a job description here to score your resume against that job "
                    "instead of the general role skills.",
        height=120,
    ).lower()

    if uploaded_file is None:
        st.info("📂 Please upload your resume in PDF or DOCX format.")
        st.stop()

    is_pdf = uploaded_file.name.lower().endswith(".pdf")
    is_docx = uploaded_file.name.lower().endswith(".docx")
    if not (is_pdf or is_docx):
        st.error("❌ Only PDF and DOCX files are supported.")
        st.stop()

    if is_docx and not DOCX_AVAILABLE:
        st.error("❌ DOCX support needs the 'python-docx' package. "
                 "Add it to requirements.txt, or upload a PDF instead.")
        st.stop()

    st.success("✅ Resume uploaded successfully!")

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

    # Extract skills (whole-word match, with aliases)
    resume_skills = extract_skills(resume_text)
    st.session_state["resume_skills"] = resume_skills
    st.session_state["target_role"] = target_role

    # Skills to match against: the pasted job description, or the role's skill list
    required_skills = ROLE_SKILLS[target_role]
    match_label = target_role
    if jd_text.strip():
        jd_skills = extract_skills(jd_text)
        if jd_skills:
            required_skills = jd_skills
            match_label = "Job Description"
        else:
            st.warning("No known skills were found in the job description, "
                       "so the role's standard skills are used instead.")

    matched_skills = [s for s in required_skills if s in resume_skills]
    missing_skills = [s for s in required_skills if s not in resume_skills]
    skill_score = len(matched_skills) / len(required_skills) * 100

    # Resume quality checks
    quality_checks = resume_quality_checks(resume_text)
    quality_score = sum(quality_checks.values()) / len(quality_checks) * 100

    # Overall ATS score = 70% skill match + 30% resume quality
    ats_score = 0.7 * skill_score + 0.3 * quality_score

    st.subheader("📊 ATS Score")
    m1, m2, m3 = st.columns(3)
    m1.metric("Overall ATS Score", f"{ats_score:.0f}%")
    m2.metric(f"Skill Match ({match_label})", f"{skill_score:.0f}%")
    m3.metric("Resume Quality", f"{quality_score:.0f}%")
    st.progress(int(min(ats_score, 100)))
    st.caption("Overall score = 70% skill match + 30% resume quality.")

    st.subheader("✅ Skills Found")
    if resume_skills:
        st.write(", ".join(pretty(s) for s in resume_skills))
    else:
        st.warning("No technical skills found in the uploaded resume.")

    st.subheader("🎯 Matched Skills")
    if matched_skills:
        for skill in matched_skills:
            st.success(pretty(skill))
    else:
        st.warning("No matching skills found.")

    st.subheader("❌ Missing Skills")
    if missing_skills:
        for skill in missing_skills:
            st.error(pretty(skill))
    else:
        st.success("Excellent! Your resume contains all required skills.")

    st.subheader("🧾 Resume Quality Checklist")
    for label, ok in quality_checks.items():
        st.write(f"{'✅' if ok else '❌'} {label}")

    st.subheader("💡 ATS Feedback")
    if ats_score >= 80:
        st.success("Excellent resume! Your profile matches most of the required skills.")
    elif ats_score >= 60:
        st.info("Good resume. Adding the missing skills can improve your ATS score.")
    elif ats_score >= 40:
        st.warning("Average ATS score. Consider improving your technical skills and resume.")
    else:
        st.error("Low ATS score. Add more relevant technical skills to improve your chances.")

    st.download_button(
        "⬇ Download ATS Report",
        build_ats_report(match_label, ats_score, skill_score, quality_score,
                         resume_skills, matched_skills, missing_skills, quality_checks),
        file_name="ats_report.txt",
        mime="text/plain",
    )


# ============================================================
# JOB RECOMMENDATION
# ============================================================
elif menu == "💼 Job Recommendation":
    st.title("💼 AI Job Recommendation")
    st.write("Get job-role recommendations based on the skills extracted from your resume.")
    st.markdown("---")

    if "resume_skills" not in st.session_state:
        st.warning("📄 Please upload your resume first from the ATS Score page.")
        st.stop()

    candidate_skills = sorted({s.lower().strip() for s in st.session_state["resume_skills"] if s})

    if not candidate_skills:
        st.error("❌ No technical skills were detected in your resume.")
        st.info("Please upload a resume containing skills such as Python, SQL, Machine Learning, Excel, etc.")
        st.stop()

    st.subheader("🧠 Skills Detected From Your Resume")
    skill_cols = st.columns(4)
    for i, skill in enumerate(candidate_skills):
        skill_cols[i % 4].success(pretty(skill))
    st.markdown("---")

    rows = []
    for role, required in ROLE_SKILLS.items():
        required = [s.lower().strip() for s in required]
        matched = [s for s in required if s in candidate_skills]
        missing = [s for s in required if s not in candidate_skills]
        rows.append({
            "Role": role,
            "Match": len(matched) / len(required) * 100,
            "Matched Skills": matched,
            "Missing Skills": missing,
        })

    all_roles_df = pd.DataFrame(rows).sort_values("Match", ascending=False)

    # Show how the role chosen on the ATS page compares
    chosen_role = st.session_state.get("target_role")
    if chosen_role:
        chosen = all_roles_df[all_roles_df["Role"] == chosen_role].iloc[0]
        st.info(f"🎯 Your selected target role on the ATS page: **{chosen_role}** "
                f"({chosen['Match']:.0f}% skill match)")

    rec_df = all_roles_df[all_roles_df["Match"] >= 20]

    if rec_df.empty:
        st.error("❌ No suitable job roles were found for your current skills.")
        st.info("Try adding more technical skills to your resume.")
        st.stop()

    best_role = rec_df.iloc[0]
    st.subheader("🏆 Best Matching Career Role")
    st.success(f"🎯 {best_role['Role']} — {best_role['Match']:.0f}% Match")
    st.write("This role has the highest skill overlap with your resume.")

    st.subheader("💼 Recommended Job Roles")
    for _, rec in rec_df.head(5).iterrows():
        match = rec["Match"]
        if match >= 80:
            status = "🟢 Excellent Match"
        elif match >= 60:
            status = "🟡 Good Match"
        elif match >= 40:
            status = "🟠 Moderate Match"
        else:
            status = "🔴 Low Match"

        st.markdown("---")
        st.subheader(f"💼 {rec['Role']}")
        st.write(f"⭐ Match Score: {match:.0f}%")
        st.write(status)
        st.progress(int(min(match, 100)))

        if rec["Matched Skills"]:
            st.write("✅ Matched Skills:")
            st.write(", ".join(pretty(s) for s in rec["Matched Skills"]))
        if rec["Missing Skills"]:
            with st.expander("📌 Skills to Improve"):
                st.write(", ".join(pretty(s) for s in rec["Missing Skills"]))

    st.markdown("---")
    st.subheader("📊 Career Role Match Comparison")
    fig = px.bar(rec_df.head(8), x="Match", y="Role", orientation="h", text="Match",
                 title="Resume Skill Match by Job Role")
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
    fig.update_layout(xaxis_title="Skill Match (%)", yaxis_title="Job Role",
                      xaxis_range=[0, 105], yaxis={"categoryorder": "total ascending"})
    show_chart(fig)

    st.markdown("---")
    st.subheader("💡 Career Recommendation")
    if best_role["Match"] >= 80:
        st.success(f"Your resume is strongly aligned with {best_role['Role']}. "
                   f"Focus on projects and experience related to this role.")
    elif best_role["Match"] >= 60:
        st.info(f"You have a good foundation for {best_role['Role']}. "
                f"Add the missing skills shown above to improve your profile.")
    else:
        st.warning(f"Your current profile has limited alignment with {best_role['Role']}. "
                   f"Consider developing the missing technical skills.")

    # ---------- Real job matching from DataAnalyst.csv.zip ----------
    st.markdown("---")
    st.subheader("🧾 Top Matching Live Jobs")
    st.caption("Job listings come from the DataAnalyst.csv.zip dataset (Glassdoor); "
               "salaries are converted from USD to INR.")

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
                    .sort_values("Match Count", ascending=False).head(10))

        if top_jobs.empty:
            st.error("❌ No job listings matched your skills.")
        else:
            st.success(f"🎯 {len(top_jobs)} Matching Jobs Found")
            for idx, row in top_jobs.iterrows():
                percent = min(int(row["Match Count"] / len(candidate_skills) * 100), 100)
                job_skills = [s for s in candidate_skills if has_skill(s, desc[idx])]
                company = str(row["Company Name"]).split("\n")[0]

                st.markdown("---")
                st.subheader(f"💼 {row['Job Title']}")
                st.write(f"🏢 Company : {company}")
                st.write(f"📍 Location : {row['Location']}")
                if "Salary Estimate" in jobs.columns:
                    st.write(f"💵 Salary : {estimate_to_inr(row['Salary Estimate'])}")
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
# SALARY PREDICTION (INR)
# ============================================================
elif menu == "💰 Salary Prediction":
    st.title("💰 AI Salary Prediction")
    st.write("Estimate your expected annual salary in INR using a quick estimator or a trained ML model.")
    st.markdown("---")

    tab_quick, tab_ml = st.tabs(["🇮🇳 Quick Estimate (India)", "🤖 ML Model (Random Forest)"])

    # ---------- Quick rule-based estimate ----------
    with tab_quick:
        st.caption("Illustrative estimate based on typical entry salaries and experience multipliers. "
                   "It is not trained on data; use the ML Model tab for a data-driven prediction.")

        BASE_SALARY = {
            "Data Analyst": 500000,
            "Business Analyst": 600000,
            "BI Analyst": 650000,
            "Data Scientist": 800000,
            "Machine Learning Engineer": 900000,
            "AI Engineer": 1000000,
            "Data Engineer": 850000,
            "NLP Engineer": 950000,
            "Computer Vision Engineer": 950000,
            "Python Developer": 550000,
        }

        job_role = st.selectbox("💼 Select Job Role", list(BASE_SALARY.keys()))
        experience = st.slider("👨‍💻 Years of Experience", 0, 20, 0)
        st.markdown("---")

        if st.button("💰 Predict Salary"):
            salary = BASE_SALARY[job_role]

            if experience == 0:
                multiplier, level = 1.0, "Fresher"
            elif experience <= 2:
                multiplier, level = 1.2, "Junior"
            elif experience <= 5:
                multiplier, level = 1.6, "Mid-Level"
            elif experience <= 8:
                multiplier, level = 2.2, "Senior"
            elif experience <= 12:
                multiplier, level = 2.9, "Expert"
            else:
                multiplier, level = 3.6, "Lead / Principal"

            salary = int(salary * multiplier)
            monthly_salary = int(salary / 12)
            lower, upper = int(salary * 0.90), int(salary * 1.10)

            st.success("🎉 Salary Prediction Completed")
            c1, c2 = st.columns(2)
            c1.metric("Annual Salary", f"₹ {salary:,}")
            c2.metric("Monthly Salary", f"₹ {monthly_salary:,}")
            st.info(f"📊 Estimated Salary Range : ₹ {lower:,}  -  ₹ {upper:,}")

            st.markdown("---")
            st.subheader("📋 Prediction Summary")
            st.write(f"**Job Role:** {job_role}")
            st.write(f"**Experience:** {experience} Years")
            st.write(f"**Experience Level:** {level}")

    # ---------- ML model (Random Forest trained on ds_salaries.csv) ----------
    with tab_ml:
        if salary_df is None:
            st.error("❌ ds_salaries.csv could not be loaded.")
        elif not SKLEARN_AVAILABLE:
            st.warning("The ML model needs the 'scikit-learn' package. "
                       "Add it to requirements.txt to enable this tab.")
        else:
            model, r2, mae = train_salary_model(salary_df[ML_FEATURES + ["salary_in_inr"]])

            st.caption("Random Forest trained on ds_salaries.csv (global data, USD converted to INR).")
            m1, m2 = st.columns(2)
            m1.metric("Model R² Score", f"{r2:.2f}")
            m2.metric("Mean Absolute Error", f"₹ {mae:,.0f}")
            st.markdown("---")

            c1, c2, c3 = st.columns(3)
            ml_title = c1.selectbox("💼 Job Title", sorted(salary_df["job_title"].unique()))
            ml_exp = c2.selectbox(
                "👨‍💻 Experience Level",
                [e for e in EXP_ORDER if e in set(salary_df["experience_level"])])
            ml_emp = c3.selectbox("📋 Employment Type", sorted(salary_df["employment_type"].unique()))

            c4, c5, c6 = st.columns(3)
            ml_size = c4.selectbox(
                "🏢 Company Size",
                [s for s in SIZE_ORDER if s in set(salary_df["company_size"])])
            ml_remote = c5.selectbox("🏠 Work Type", sorted(salary_df["remote_label"].unique()))
            ml_country = c6.selectbox("🌍 Company Location", sorted(salary_df["company_location"].unique()))

            years = sorted(salary_df["work_year"].unique())
            ml_year = st.selectbox("📅 Work Year", years, index=len(years) - 1)

            if st.button("🤖 Predict Salary with ML"):
                input_df = pd.DataFrame([{
                    "job_title": ml_title,
                    "experience_level": ml_exp,
                    "employment_type": ml_emp,
                    "company_size": ml_size,
                    "remote_label": ml_remote,
                    "company_location": ml_country,
                    "work_year": ml_year,
                }])
                pred = float(model.predict(input_df)[0])
                lower, upper = max(pred - mae, 0), pred + mae

                st.success("🎉 ML Salary Prediction Completed")
                p1, p2 = st.columns(2)
                p1.metric("Annual Salary", f"₹ {int(pred):,}")
                p2.metric("Monthly Salary", f"₹ {int(pred / 12):,}")
                st.info(f"📊 Estimated Salary Range : ₹ {int(lower):,}  -  ₹ {int(upper):,}")
                st.caption("The range is the prediction ± the model's mean absolute error. "
                           "The dataset is global, so values may differ from Indian market salaries.")

            # What the model learned
            st.markdown("---")
            st.subheader("📊 What Affects Salary the Most?")
            rf = model.named_steps["rf"]
            names = model.named_steps["prep"].get_feature_names_out()
            importance = {}
            for name, imp in zip(names, rf.feature_importances_):
                base = name.split("__", 1)[1]
                key = next((c for c in ML_CATEGORICAL if base.startswith(c + "_")), base)
                importance[key] = importance.get(key, 0) + imp
            imp_df = pd.DataFrame({
                "Feature": [k.replace("_", " ").title() for k in importance],
                "Importance": list(importance.values()),
            }).sort_values("Importance", ascending=False)
            fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                         title="Feature Importance (Random Forest)")
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            show_chart(fig)


# ============================================================
# ABOUT
# ============================================================
elif menu == "ℹ️ About":
    st.title("ℹ️ About Project")
    st.markdown(
        """
        **AI Resume Screening & Job Market Analytics**

        This project uses Data Analytics to:

        - Analyze resumes
        - Calculate ATS scores (against a role or a pasted job description)
        - Recommend job roles and live job listings
        - Analyze salary trends and skill demand
        - Predict salaries with a Random Forest model

        **Datasets Used**
        - ds_salaries.csv: data science salaries (USD converted to INR)
        - DataAnalyst.csv.zip: job listings
        - resume_data.csv: sample resumes
        - 01_people.csv: people dataset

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
        - The quick salary estimate uses assumed base salaries and is only illustrative.
        """
    )
