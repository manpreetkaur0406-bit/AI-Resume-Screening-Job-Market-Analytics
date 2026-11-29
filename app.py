import re

import pandas as pd
import plotly.express as px
import pdfplumber
import streamlit as st

# python-docx is needed only for DOCX resumes. If it is missing, the app still runs.
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

# FIX 1: set_page_config must be the FIRST Streamlit command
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

st.set_page_config(
    page_title="AI Resume Screening & Job Market Analytics",
    page_icon="🤖",
    layout="wide",
)

USD_TO_INR = 87


# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data
def load_csv(path, compression=None):
    return pd.read_csv(path, compression=compression)


def safe_load(path, compression=None):
    try:
        df = load_csv(path, compression)
        st.sidebar.success(f"✅ {path} loaded")
        return df
    except Exception as e:
        st.sidebar.error(f"{path}: {e}")
        return None


resume_df = safe_load("resume_data.csv")
salary_df = safe_load("ds_salaries.csv")
jobs_df = safe_load("DataAnalyst.csv.zip", compression="zip")
people_df = safe_load("01_people.csv")

if salary_df is not None:
    salary_df = salary_df.drop(columns=["Unnamed: 0"], errors="ignore")
    salary_df["salary_in_inr"] = salary_df["salary_in_usd"] * USD_TO_INR

    # Readable labels instead of short codes
    salary_df["experience_level"] = salary_df["experience_level"].map(
        {"EN": "Entry", "MI": "Mid", "SE": "Senior", "EX": "Executive"}
    ).fillna(salary_df["experience_level"])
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
    "computer vision", "matplotlib", "plotly",
]

# Include every role skill so role-wise ATS scoring can detect all of them
SKILL_DATABASE = sorted(set(SKILL_DATABASE) | {s for skills in ROLE_SKILLS.values() for s in skills})


def skill_pattern(skill):
    """Whole-word regex, so 'r' does not match every word."""
    return rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])"


def has_skill(skill, text):
    return re.search(skill_pattern(skill), text) is not None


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
# NAVIGATION  (FIX 4: removed the unused "Skill Gap" branch)
# ============================================================
menu = st.sidebar.radio(
    "📌 Navigation",
    [
        "🏠 Home",
        "📊 EDA",
        "📄 ATS Score",
        "💼 Job Recommendation",
        "📈 Salary Analytics",
        "💰 Salary Prediction",
        "ℹ️ About",
    ],
)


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
    c2.metric("💼 Job Roles", "1000+")
    c3.metric("📈 Salary Dataset", "600+ Records")
    c4.metric("🤖 AI Features", "7 Modules")

    st.markdown("---")
    if jobs_df is not None:
        st.dataframe(jobs_with_inr(jobs_df).head())


# ============================================================
# EDA
# ============================================================
elif menu == "📊 EDA":
    need_salary_data()
    st.title("📊 Exploratory Data Analysis Dashboard")
    st.write("Analyze salary trends, job roles, experience levels and employment insights.")

    df = salary_df.copy()

    # KPIs
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 Total Records", len(df))
    c2.metric("💼 Job Titles", df["job_title"].nunique())
    c3.metric("🌍 Company Countries", df["company_location"].nunique())
    # FIX 7: .count() counted rows, not companies. Use a real unique count.
    c4.metric("🧑‍💻 Employee Countries", df["employee_residence"].nunique())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💰 Average Salary", f"₹{int(df['salary_in_inr'].mean()):,}")
    c2.metric("📊 Median Salary", f"₹{int(df['salary_in_inr'].median()):,}")
    c3.metric("🚀 Highest Salary", f"₹{int(df['salary_in_inr'].max()):,}")
    c4.metric("📉 Lowest Salary", f"₹{int(df['salary_in_inr'].min()):,}")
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
    st.dataframe(filtered_df, use_container_width=True)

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
    st.plotly_chart(fig, use_container_width=True)
    st.info(f"Average Salary: ₹{filtered_df['salary_in_inr'].mean():,.0f}")

    # Salary by experience
    st.subheader("📈 Average Salary by Experience Level")
    exp_salary = filtered_df.groupby("experience_level")["salary_in_inr"].mean().reset_index()
    fig = px.bar(exp_salary, x="experience_level", y="salary_in_inr", color="experience_level",
                 title="Salary by Experience Level")
    fig.update_layout(xaxis_title="Experience Level", yaxis_title="Average Salary (₹)")
    st.plotly_chart(fig, use_container_width=True)

    # Top 10 jobs
    st.subheader("💼 Top 10 Highest Paying Job Roles")
    top_jobs = (filtered_df.groupby("job_title")["salary_in_inr"].mean()
                .sort_values(ascending=False).head(10).reset_index())
    fig = px.bar(top_jobs, x="salary_in_inr", y="job_title", orientation="h",
                 color="salary_in_inr", title="Top 10 Highest Paying Jobs")
    fig.update_layout(xaxis_title="Average Salary (₹)", yaxis_title="Job Role")
    st.plotly_chart(fig, use_container_width=True)

    # Top countries
    st.subheader("🌍 Top Countries by Average Salary")
    country_salary = (filtered_df.groupby("company_location")["salary_in_inr"].mean()
                      .sort_values(ascending=False).head(10).reset_index())
    fig = px.bar(country_salary, x="company_location", y="salary_in_inr",
                 color="salary_in_inr", title="Average Salary by Country")
    st.plotly_chart(fig, use_container_width=True)

    # Remote work
    st.subheader("🏠 Remote Work Distribution")
    remote_df = filtered_df["remote_label"].value_counts().reset_index()
    remote_df.columns = ["Remote Ratio", "Count"]
    st.plotly_chart(px.pie(remote_df, names="Remote Ratio", values="Count",
                           title="Remote Work Ratio"), use_container_width=True)

    # Company size
    st.subheader("🏢 Company Size Distribution")
    company_df = filtered_df["company_size"].value_counts().reset_index()
    company_df.columns = ["Company Size", "Count"]
    st.plotly_chart(px.bar(company_df, x="Company Size", y="Count", color="Company Size",
                           title="Company Size"), use_container_width=True)

    # Employment type
    st.subheader("💼 Employment Type Distribution")
    employment_df = filtered_df["employment_type"].value_counts().reset_index()
    employment_df.columns = ["Employment Type", "Count"]
    st.plotly_chart(px.pie(employment_df, names="Employment Type", values="Count",
                           title="Employment Type Distribution"), use_container_width=True)

    # Trend
    st.subheader("📅 Salary Trend")
    trend = filtered_df.groupby("work_year")["salary_in_inr"].mean().reset_index()
    fig = px.line(trend, x="work_year", y="salary_in_inr", markers=True,
                  title="Average Salary Trend")
    fig.update_layout(xaxis_title="Work Year", yaxis_title="Average Salary (₹)")
    st.plotly_chart(fig, use_container_width=True)

    # Other datasets used in the project
    st.markdown("---")
    st.subheader("🗂️ Other Datasets")

    if resume_df is not None:
        st.write("**Resume Dataset (resume_data.csv)**")
        st.dataframe(resume_df.head(), use_container_width=True)

    if jobs_df is not None:
        st.write("**Job Listings Dataset (DataAnalyst.csv.zip)** (salary converted to INR)")
        st.dataframe(jobs_with_inr(jobs_df).head(), use_container_width=True)

    if people_df is not None:
        st.write("**People Dataset (01_people.csv)**")
        st.dataframe(people_df.head(), use_container_width=True)


# ============================================================
# ATS SCORE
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

    # FIX 5: removed the stray st.session_state["resume_skills"] line (KeyError)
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
            doc = Document(uploaded_file)  # FIX 2: Document is now imported
            for para in doc.paragraphs:
                resume_text += para.text.lower() + " "
    except Exception as e:
        st.error(f"Could not read the resume: {e}")
        st.stop()

    # Extract skills (whole-word match)
    resume_skills = sorted({s for s in SKILL_DATABASE if has_skill(s, resume_text)})
    st.session_state["resume_skills"] = resume_skills

    # Role-wise skill match
    required_skills = ROLE_SKILLS[target_role]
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
    m2.metric(f"Skill Match ({target_role})", f"{skill_score:.0f}%")
    m3.metric("Resume Quality", f"{quality_score:.0f}%")
    st.progress(int(min(ats_score, 100)))
    st.caption("Overall score = 70% skill match + 30% resume quality.")

    st.subheader("✅ Skills Found")
    if resume_skills:
        st.write(", ".join(resume_skills))
    else:
        st.warning("No technical skills found in the uploaded resume.")

    st.subheader("🎯 Matched Skills")
    if matched_skills:
        for skill in matched_skills:
            st.success(skill.title())
    else:
        st.warning("No matching skills found.")

    st.subheader("❌ Missing Skills")
    if missing_skills:
        for skill in missing_skills:
            st.error(skill.title())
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
        skill_cols[i % 4].success(skill.title())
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

    rec_df = pd.DataFrame(rows).sort_values("Match", ascending=False)
    rec_df = rec_df[rec_df["Match"] >= 20]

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
            st.write(", ".join(s.title() for s in rec["Matched Skills"]))
        if rec["Missing Skills"]:
            with st.expander("📌 Skills to Improve"):
                st.write(", ".join(s.title() for s in rec["Missing Skills"]))

    st.markdown("---")
    st.subheader("📊 Career Role Match Comparison")
    fig = px.bar(rec_df.head(8), x="Match", y="Role", orientation="h", text="Match",
                 title="Resume Skill Match by Job Role")
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
    fig.update_layout(xaxis_title="Skill Match (%)", yaxis_title="Job Role", xaxis_range=[0, 105])
    st.plotly_chart(fig, use_container_width=True)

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

    needed_cols = ["Job Title", "Job Description", "Company Name", "Location"]
    if jobs_df is None or not all(c in jobs_df.columns for c in needed_cols):
        st.warning("Job listings dataset (DataAnalyst.csv.zip) is not available or has different columns.")
    else:
        jobs = jobs_df.copy()
        desc = jobs["Job Description"].astype(str).str.lower()

        match_counts = pd.Series(0, index=jobs.index)
        for skill in candidate_skills:
            match_counts += desc.str.contains(skill_pattern(skill), regex=True).astype(int)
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
                st.write(f"⭐ {percent}% of your skills match: " + ", ".join(s.title() for s in job_skills))
                with st.expander("📄 View Job Description"):
                    st.write(row["Job Description"])


# ============================================================
# SALARY ANALYTICS
# ============================================================
elif menu == "📈 Salary Analytics":
    need_salary_data()
    st.title("📈 Salary Analytics Dashboard")
    st.write("Explore salary trends in the Data Science job market.")

    df = salary_df.copy()
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💰 Average Salary", f"₹ {df['salary_in_inr'].mean():,.0f}")
    c2.metric("📈 Highest Salary", f"₹ {df['salary_in_inr'].max():,.0f}")
    c3.metric("📉 Lowest Salary", f"₹ {df['salary_in_inr'].min():,.0f}")
    c4.metric("🌍 Countries", df["company_location"].nunique())
    st.markdown("---")

    st.subheader("📄 Salary Dataset Preview")
    st.dataframe(df.head())

    st.subheader("💼 Average Salary by Experience Level")
    avg_salary = df.groupby("experience_level")["salary_in_inr"].mean().reset_index()
    fig = px.bar(avg_salary, x="experience_level", y="salary_in_inr", color="salary_in_inr",
                 text_auto=".2s", title="Average Salary by Experience Level")
    fig.update_layout(xaxis_title="Experience Level", yaxis_title="Average Salary (₹)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 Salary Distribution")
    fig = px.histogram(df, x="salary_in_inr", nbins=30, title="Salary Distribution")
    fig.update_layout(xaxis_title="Salary (₹)", yaxis_title="Count")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🏆 Top 10 Highest Paying Job Titles")
    top_jobs = (df.groupby("job_title")["salary_in_inr"].mean()
                .sort_values(ascending=False).head(10).reset_index())
    fig = px.bar(top_jobs, x="salary_in_inr", y="job_title", orientation="h",
                 color="salary_in_inr", text_auto=".2s")
    fig.update_layout(xaxis_title="Average Salary (₹)", yaxis_title="Job Title")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🌍 Top Hiring Countries")
    countries = df["company_location"].value_counts().head(10).reset_index()
    countries.columns = ["Country", "Jobs"]
    st.plotly_chart(px.bar(countries, x="Country", y="Jobs", color="Jobs", text_auto=True),
                    use_container_width=True)

    st.subheader("🏠 Remote Work Distribution")
    remote_df = df["remote_label"].value_counts().reset_index()
    remote_df.columns = ["Remote Ratio", "Count"]
    st.plotly_chart(px.pie(remote_df, names="Remote Ratio", values="Count", hole=0.4),
                    use_container_width=True)

    st.subheader("🏢 Company Size Distribution")
    company_df = df["company_size"].value_counts().reset_index()
    company_df.columns = ["Company Size", "Count"]
    st.plotly_chart(px.pie(company_df, names="Company Size", values="Count", hole=0.4),
                    use_container_width=True)

    st.subheader("📋 Employment Type")
    employment_df = df["employment_type"].value_counts().reset_index()
    employment_df.columns = ["Employment Type", "Count"]
    st.plotly_chart(px.bar(employment_df, x="Employment Type", y="Count", color="Count",
                           text_auto=True), use_container_width=True)

    st.subheader("💵 Average Salary by Company Size")
    company_salary = df.groupby("company_size")["salary_in_inr"].mean().reset_index()
    fig = px.bar(company_salary, x="company_size", y="salary_in_inr", color="salary_in_inr",
                 text_auto=".2s")
    fig.update_layout(xaxis_title="Company Size", yaxis_title="Average Salary (₹)")
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# SALARY PREDICTION (INR)
# ============================================================
elif menu == "💰 Salary Prediction":
    st.title("💰 AI Salary Prediction")
    st.write("Estimate your expected annual salary in India based on your job role and experience.")
    st.markdown("---")

    BASE_SALARY = {
        "Data Analyst": 500000,
        "Business Analyst": 600000,
        "Data Scientist": 800000,
        "Machine Learning Engineer": 900000,
        "AI Engineer": 1000000,
        "Data Engineer": 850000,
        "Python Developer": 550000,
        "BI Developer": 650000,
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
            multiplier, level = 3.6, "Expert"

        salary = int(salary * multiplier)
        monthly_salary = int(salary / 12)
        lower, upper = int(salary * 0.90), int(salary * 1.10)

        st.success("🎉 Salary Prediction Completed")
        c1, c2 = st.columns(2)
        c1.metric("Annual Salary", f"₹ {salary:,}")
        c2.metric("Monthly Salary", f"₹ {monthly_salary:,}")
        st.progress(100)
        st.info(f"📊 Estimated Salary Range : ₹ {lower:,}  -  ₹ {upper:,}")

        st.markdown("---")
        st.subheader("📋 Prediction Summary")
        st.write(f"**Job Role:** {job_role}")
        st.write(f"**Experience:** {experience} Years")
        st.write(f"**Experience Level:** {level}")
        st.success("This prediction is based on current Data Science and Analytics salary trends in India.")

    # ---------- ML model (Random Forest trained on ds_salaries.csv) ----------
    st.markdown("---")
    st.subheader("🤖 ML Salary Prediction (Random Forest)")
    st.write("A Random Forest model trained on ds_salaries.csv predicts salary from your profile (in INR).")

    if not SKLEARN_AVAILABLE:
        st.warning("scikit-learn is not installed. Add 'scikit-learn' to requirements.txt to use the ML model.")
    elif salary_df is None:
        st.warning("ds_salaries.csv could not be loaded, so the ML model cannot be trained.")
    else:
        ml_model, ml_r2, ml_mae = train_salary_model(salary_df[ML_FEATURES + ["salary_in_inr"]])

        a1, a2 = st.columns(2)
        a1.metric("Model R² Score (test data)", f"{ml_r2:.2f}")
        a2.metric("Typical Error (MAE)", f"₹ {ml_mae:,.0f}")

        titles = sorted(salary_df["job_title"].unique())
        b1, b2 = st.columns(2)
        ml_title = b1.selectbox("💼 Job Title", titles,
                                index=titles.index("Data Scientist") if "Data Scientist" in titles else 0,
                                key="ml_title")
        ml_exp = b2.selectbox("👨‍💻 Experience Level",
                              [v for v in ["Entry", "Mid", "Senior", "Executive"]
                               if v in set(salary_df["experience_level"])], key="ml_exp")

        b3, b4 = st.columns(2)
        ml_emp = b3.selectbox("📋 Employment Type", sorted(salary_df["employment_type"].unique()), key="ml_emp")
        ml_size = b4.selectbox("🏢 Company Size", sorted(salary_df["company_size"].unique()), key="ml_size")

        b5, b6 = st.columns(2)
        ml_remote = b5.selectbox("🏠 Remote Work", sorted(salary_df["remote_label"].unique()), key="ml_remote")
        ml_country = b6.selectbox("🌍 Company Country", sorted(salary_df["company_location"].unique()), key="ml_country")

        ml_year = st.selectbox("📅 Year", sorted(salary_df["work_year"].unique(), reverse=True), key="ml_year")

        if st.button("🤖 Predict with ML Model"):
            row = pd.DataFrame([{
                "job_title": ml_title, "experience_level": ml_exp, "employment_type": ml_emp,
                "company_size": ml_size, "remote_label": ml_remote,
                "company_location": ml_country, "work_year": ml_year,
            }])
            ml_salary = float(ml_model.predict(row)[0])

            st.success("🎉 ML Prediction Completed")
            d1, d2 = st.columns(2)
            d1.metric("Annual Salary", f"₹ {ml_salary:,.0f}")
            d2.metric("Monthly Salary", f"₹ {ml_salary / 12:,.0f}")
            st.info(f"📊 Likely Range : ₹ {max(ml_salary - ml_mae, 0):,.0f}  -  ₹ {ml_salary + ml_mae:,.0f}")
            st.caption("The model is trained on a global salary dataset converted to INR, "
                       "so treat the result as an indicative estimate.")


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
        - Calculate ATS scores
        - Recommend job roles
        - Analyze salary trends
        - Predict salaries

        **Technologies Used**
        - Python
        - Streamlit
        - Pandas
        - Plotly
        - pdfplumber & python-docx
        """
    )
