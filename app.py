import re

import pandas as pd
import plotly.express as px
import pdfplumber
import streamlit as st

# Optional packages: the app still runs if they are missing.
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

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

# set_page_config must be the first Streamlit command
st.set_page_config(
    page_title="AI Resume Screening & Job Market Analytics",
    page_icon="🤖",
    layout="wide",
)

# ============================================================
# CONSTANTS
# ============================================================
EXP_MAP = {"EN": "Entry", "MI": "Mid", "SE": "Senior", "EX": "Executive"}
EMP_MAP = {"FT": "Full-time", "PT": "Part-time", "CT": "Contract", "FL": "Freelance"}
SIZE_MAP = {"S": "Small", "M": "Medium", "L": "Large"}
REMOTE_MAP = {0: "On-site", 50: "Hybrid", 100: "Remote"}

SALARY_COLUMNS = [
    "work_year", "experience_level", "employment_type", "job_title",
    "salary_in_usd", "remote_ratio", "company_location", "company_size",
]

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

EXTRA_SKILLS = [
    "keras", "github", "docker", "linux", "mysql", "postgresql", "mongodb",
    "oracle", "r", "streamlit", "matplotlib", "plotly", "seaborn", "java",
    "c++", "javascript", "html", "css", "react", "kubernetes", "nosql",
]

# One skill list for the whole app: every role skill + extras
SKILL_DATABASE = sorted({s for skills in ROLE_SKILLS.values() for s in skills} | set(EXTRA_SKILLS))


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def skill_pattern(skill):
    """Whole-word regex, so 'r' or 'sql' do not match inside other words."""
    return rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])"


def has_skill(skill, text):
    return re.search(skill_pattern(skill), text) is not None


@st.cache_data
def load_csv(path, compression=None):
    return pd.read_csv(path, compression=compression)


def safe_load(path, compression=None):
    try:
        df = load_csv(path, compression)
        st.success(f"✅ {path}")
        return df
    except Exception as e:
        st.error(f"❌ {path}: {e}")
        return None


def extract_resume_text(uploaded_file, is_pdf):
    text = ""
    if is_pdf:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text.lower() + " "
    else:
        doc = Document(uploaded_file)
        for para in doc.paragraphs:
            text += para.text.lower() + " "
        for table in doc.tables:  # resumes often keep skills inside tables
            for row in table.rows:
                for cell in row.cells:
                    text += cell.text.lower() + " "
    return text


def resume_quality_checks(text):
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


def match_label(score):
    if score >= 80:
        return "🟢 Excellent Match"
    if score >= 60:
        return "🟡 Good Match"
    if score >= 40:
        return "🟠 Moderate Match"
    return "🔴 Low Match"


# ============================================================
# DATA LOADING
# ============================================================
st.sidebar.title("🤖 Resume & Job Market AI")
usd_to_inr = st.sidebar.number_input("USD → INR rate", min_value=50.0, max_value=150.0, value=87.0, step=0.5)

with st.sidebar.expander("📂 Data status", expanded=False):
    salary_df = safe_load("ds_salaries.csv")
    jobs_df = safe_load("DataAnalyst.csv.zip", compression="zip")

if salary_df is not None:
    salary_df = salary_df.drop(columns=["Unnamed: 0"], errors="ignore")
    if all(c in salary_df.columns for c in SALARY_COLUMNS):
        salary_df["experience_level"] = salary_df["experience_level"].map(EXP_MAP).fillna(salary_df["experience_level"])
        salary_df["employment_type"] = salary_df["employment_type"].map(EMP_MAP).fillna(salary_df["employment_type"])
        salary_df["company_size"] = salary_df["company_size"].map(SIZE_MAP).fillna(salary_df["company_size"])
        salary_df["remote_label"] = salary_df["remote_ratio"].map(REMOTE_MAP).fillna(salary_df["remote_ratio"].astype(str))
        salary_df["salary_in_inr"] = salary_df["salary_in_usd"] * usd_to_inr
    else:
        st.sidebar.error("ds_salaries.csv is missing required columns.")
        salary_df = None


def need_salary_data():
    if salary_df is None:
        st.error("❌ ds_salaries.csv could not be loaded. Keep it in the same folder as app.py.")
        st.stop()


menu = st.sidebar.radio(
    "📌 Navigation",
    [
        "🏠 Home",
        "📄 ATS Score",
        "💼 Job Recommendation",
        "📊 Job Market Analytics",
        "💰 Salary Prediction (ML)",
        "ℹ️ About",
    ],
)

if "resume_skills" in st.session_state:
    st.sidebar.info(f"📄 Resume loaded: {len(st.session_state['resume_skills'])} skills found")


# ============================================================
# 🏠 HOME
# ============================================================
if menu == "🏠 Home":
    st.title("🤖 AI Resume Screening & Job Market Analytics")
    st.markdown(
        "Analyze your resume, find the best-fit job roles, explore the job market "
        "and estimate your salary, all in one place."
    )
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 Resume Formats", "PDF & DOCX")
    c2.metric("💼 Job Roles Covered", len(ROLE_SKILLS))
    c3.metric("📈 Salary Records", f"{len(salary_df):,}" if salary_df is not None else "N/A")
    c4.metric("🧾 Live Job Listings", f"{len(jobs_df):,}" if jobs_df is not None else "N/A")

    st.markdown("---")
    st.subheader("🚀 How to use this app")
    st.markdown(
        """
        1. **ATS Score**: upload your resume, pick a target role and get your score.
        2. **Job Recommendation**: see which roles fit your skills and which real jobs match you.
        3. **Job Market Analytics**: explore salary trends with filters and charts.
        4. **Salary Prediction (ML)**: estimate salary using a model trained on real data.
        """
    )

    if jobs_df is not None:
        with st.expander("👀 Preview job listings dataset"):
            st.dataframe(jobs_df.head(), use_container_width=True)


# ============================================================
# 📄 ATS SCORE
# ============================================================
elif menu == "📄 ATS Score":
    st.title("📄 ATS Resume Score")

    target_role = st.selectbox("🎯 Target Job Role", list(ROLE_SKILLS.keys()))
    uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx"], help="Supported formats: PDF, DOCX")

    if uploaded_file is None:
        st.info("📂 Please upload your resume in PDF or DOCX format.")
        st.stop()

    name = uploaded_file.name.lower()
    is_pdf, is_docx = name.endswith(".pdf"), name.endswith(".docx")

    if not (is_pdf or is_docx):
        st.error("❌ Only PDF and DOCX files are supported.")
        st.stop()

    if is_docx and not DOCX_AVAILABLE:
        st.error("❌ DOCX support needs 'python-docx' in requirements.txt. Upload a PDF instead.")
        st.stop()

    try:
        resume_text = extract_resume_text(uploaded_file, is_pdf)
    except Exception as e:
        st.error(f"Could not read the resume: {e}")
        st.stop()

    if not resume_text.strip():
        st.error("❌ No text found. Scanned/image resumes cannot be read by this app (and often not by ATS either).")
        st.stop()

    st.success("✅ Resume uploaded successfully!")

    resume_skills = sorted(s for s in SKILL_DATABASE if has_skill(s, resume_text))
    st.session_state["resume_skills"] = resume_skills
    st.session_state["target_role"] = target_role

    required = ROLE_SKILLS[target_role]
    matched = [s for s in required if s in resume_skills]
    missing = [s for s in required if s not in resume_skills]
    skill_score = len(matched) / len(required) * 100

    checks = resume_quality_checks(resume_text)
    quality_score = sum(checks.values()) / len(checks) * 100

    # Final ATS score = 70% skill match + 30% resume quality
    ats_score = 0.7 * skill_score + 0.3 * quality_score

    st.subheader("📊 ATS Score")
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall ATS Score", f"{ats_score:.0f}%")
    c2.metric(f"Skill Match ({target_role})", f"{skill_score:.0f}%")
    c3.metric("Resume Quality", f"{quality_score:.0f}%")
    st.progress(int(min(ats_score, 100)))
    st.caption("Overall = 70% skill match + 30% resume quality checks.")

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.subheader("🎯 Matched Skills")
        if matched:
            for skill in matched:
                st.success(skill.title())
        else:
            st.warning("No matching skills found for this role.")

    with right:
        st.subheader("❌ Missing Skills")
        if missing:
            for skill in missing:
                st.error(skill.title())
        else:
            st.success("Your resume contains all skills for this role!")

    st.subheader("✅ All Skills Detected")
    if resume_skills:
        st.write(", ".join(s.title() for s in resume_skills))
    else:
        st.warning("No technical skills detected in the uploaded resume.")

    st.subheader("🧾 Resume Quality Checklist")
    for label, ok in checks.items():
        st.write(f"{'✅' if ok else '❌'} {label}")

    st.subheader("💡 ATS Feedback")
    if ats_score >= 80:
        st.success("Excellent resume! It matches the role well and is well structured.")
    elif ats_score >= 60:
        st.info("Good resume. Add the missing skills and fix the failed checks to improve further.")
    elif ats_score >= 40:
        st.warning("Average score. Add relevant skills, projects and the missing sections.")
    else:
        st.error("Low score. Add role-relevant skills and complete the basic resume sections.")


# ============================================================
# 💼 JOB RECOMMENDATION
# ============================================================
elif menu == "💼 Job Recommendation":
    st.title("💼 AI Job Recommendation")

    if "resume_skills" not in st.session_state:
        st.warning("📄 Please upload your resume first from the ATS Score page.")
        st.stop()

    candidate_skills = sorted({s.lower().strip() for s in st.session_state["resume_skills"] if s})

    if not candidate_skills:
        st.error("❌ No technical skills were detected in your resume.")
        st.info("Add skills such as Python, SQL, Machine Learning, Excel, etc. and upload again.")
        st.stop()

    st.subheader("🧠 Skills Detected From Your Resume")
    cols = st.columns(4)
    for i, skill in enumerate(candidate_skills):
        cols[i % 4].success(skill.title())

    tab_roles, tab_jobs = st.tabs(["🎯 Best Job Roles", "🧾 Matching Live Jobs"])

    # ---------- Tab 1: role recommendation ----------
    with tab_roles:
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

        rec_df = pd.DataFrame(rows).sort_values("Match", ascending=False)
        rec_df = rec_df[rec_df["Match"] >= 20]

        if rec_df.empty:
            st.error("❌ No suitable job roles found for your current skills.")
            st.info("Try adding more technical skills to your resume.")
        else:
            best = rec_df.iloc[0]
            st.subheader("🏆 Best Matching Career Role")
            st.success(f"🎯 {best['Role']} — {best['Match']:.0f}% Match")

            for _, rec in rec_df.head(5).iterrows():
                with st.container(border=True):
                    st.subheader(f"💼 {rec['Role']}")
                    st.write(f"⭐ Match Score: {rec['Match']:.0f}%   |   {match_label(rec['Match'])}")
                    st.progress(int(min(rec["Match"], 100)))
                    if rec["Matched Skills"]:
                        st.write("✅ **Matched:** " + ", ".join(s.title() for s in rec["Matched Skills"]))
                    if rec["Missing Skills"]:
                        with st.expander("📌 Skills to Improve"):
                            st.write(", ".join(s.title() for s in rec["Missing Skills"]))

            fig = px.bar(rec_df.head(8), x="Match", y="Role", orientation="h", text="Match",
                         title="Resume Skill Match by Job Role")
            fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
            fig.update_layout(xaxis_title="Skill Match (%)", yaxis_title="Job Role",
                              xaxis_range=[0, 110], yaxis={"autorange": "reversed"})
            st.plotly_chart(fig, use_container_width=True)

            if best["Match"] >= 80:
                st.success(f"Your resume is strongly aligned with {best['Role']}. Focus on projects for this role.")
            elif best["Match"] >= 60:
                st.info(f"Good foundation for {best['Role']}. Learn the missing skills to stand out.")
            else:
                st.warning(f"Limited alignment with {best['Role']}. Work on the missing skills first.")

    # ---------- Tab 2: real job listings ----------
    with tab_jobs:
        needed = ["Job Title", "Job Description", "Company Name", "Location"]
        if jobs_df is None or not all(c in jobs_df.columns for c in needed):
            st.warning("Job listings dataset (DataAnalyst.csv.zip) is not available or has different columns.")
        else:
            jobs = jobs_df.copy()
            desc = jobs["Job Description"].astype(str).str.lower()

            scores = pd.Series(0, index=jobs.index)
            for skill in candidate_skills:
                scores += desc.str.contains(skill_pattern(skill), regex=True).astype(int)
            jobs["Match Count"] = scores

            min_match = min(2, len(candidate_skills))
            top = jobs[jobs["Match Count"] >= min_match].sort_values("Match Count", ascending=False).head(10)

            if top.empty:
                st.error("❌ No job listings matched your skills.")
            else:
                st.success(f"🎯 Top {len(top)} matching jobs found")
                for idx, row in top.iterrows():
                    percent = min(int(row["Match Count"] / len(candidate_skills) * 100), 100)
                    job_matched = [s for s in candidate_skills if has_skill(s, desc[idx])]
                    company = str(row["Company Name"]).split("\n")[0]

                    with st.container(border=True):
                        st.subheader(f"💼 {row['Job Title']}")
                        st.write(f"🏢 {company}   |   📍 {row['Location']}")
                        if "Salary Estimate" in jobs.columns:
                            st.write(f"💵 {row['Salary Estimate']}")
                        st.progress(percent)
                        st.write(f"⭐ {percent}% of your skills match: " + ", ".join(s.title() for s in job_matched))
                        with st.expander("📄 View Job Description"):
                            st.write(row["Job Description"])


# ============================================================
# 📊 JOB MARKET ANALYTICS  (EDA + Salary Analytics merged)
# ============================================================
elif menu == "📊 Job Market Analytics":
    need_salary_data()
    st.title("📊 Job Market Analytics")
    st.write("Explore salary trends, roles, locations and work styles in the data science job market.")

    df = salary_df.copy()

    with st.expander("🎛️ Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        experience = f1.multiselect("Experience Level", sorted(df["experience_level"].unique()))
        employment = f2.multiselect("Employment Type", sorted(df["employment_type"].unique()))
        company_size = f3.multiselect("Company Size", sorted(df["company_size"].unique()))

        f4, f5, f6 = st.columns(3)
        remote = f4.multiselect("Work Style", sorted(df["remote_label"].unique()))
        work_year = f5.multiselect("Work Year", sorted(df["work_year"].unique()))
        country = f6.multiselect("Company Country", sorted(df["company_location"].unique()))

        search = st.text_input("🔍 Search Job Title")

    if experience:
        df = df[df["experience_level"].isin(experience)]
    if employment:
        df = df[df["employment_type"].isin(employment)]
    if company_size:
        df = df[df["company_size"].isin(company_size)]
    if remote:
        df = df[df["remote_label"].isin(remote)]
    if work_year:
        df = df[df["work_year"].isin(work_year)]
    if country:
        df = df[df["company_location"].isin(country)]
    if search:
        df = df[df["job_title"].str.contains(search, case=False, na=False, regex=False)]

    st.caption(f"Showing {len(df):,} of {len(salary_df):,} records (leave a filter empty to include all).")

    if df.empty:
        st.warning("No records match the selected filters.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("💰 Average Salary", f"₹{df['salary_in_inr'].mean():,.0f}")
    k2.metric("📊 Median Salary", f"₹{df['salary_in_inr'].median():,.0f}")
    k3.metric("🚀 Highest Salary", f"₹{df['salary_in_inr'].max():,.0f}")
    k4.metric("📉 Lowest Salary", f"₹{df['salary_in_inr'].min():,.0f}")

    k1, k2, k3 = st.columns(3)
    k1.metric("💼 Job Titles", df["job_title"].nunique())
    k2.metric("🌍 Company Countries", df["company_location"].nunique())
    k3.metric("📄 Records", f"{len(df):,}")

    t_sal, t_roles, t_loc, t_work, t_data = st.tabs(
        ["💵 Salary", "💼 Roles", "🌍 Locations", "🏠 Work Style", "📋 Data"]
    )

    with t_sal:
        fig = px.histogram(df, x="salary_in_inr", nbins=30, title="Salary Distribution",
                           color_discrete_sequence=["#4F46E5"])
        fig.update_layout(xaxis_title="Salary (₹)", yaxis_title="Number of Employees")
        st.plotly_chart(fig, use_container_width=True)

        order = [v for v in EXP_MAP.values() if v in df["experience_level"].unique()]
        exp_salary = df.groupby("experience_level")["salary_in_inr"].mean().reset_index()
        fig = px.bar(exp_salary, x="experience_level", y="salary_in_inr", color="experience_level",
                     text_auto=".2s", title="Average Salary by Experience Level",
                     category_orders={"experience_level": order})
        fig.update_layout(xaxis_title="Experience Level", yaxis_title="Average Salary (₹)", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        trend = df.groupby("work_year")["salary_in_inr"].mean().reset_index()
        fig = px.line(trend, x="work_year", y="salary_in_inr", markers=True, title="Average Salary Trend")
        fig.update_layout(xaxis_title="Work Year", yaxis_title="Average Salary (₹)", xaxis={"dtick": 1})
        st.plotly_chart(fig, use_container_width=True)

    with t_roles:
        stats = df.groupby("job_title")["salary_in_inr"].agg(["mean", "count"]).reset_index()
        reliable = stats[stats["count"] >= 3]
        if reliable.empty:
            reliable = stats
            st.caption("Few records per title in this filter, so all titles are shown.")
        else:
            st.caption("Only job titles with 3 or more records are ranked, to avoid one-off outliers.")

        top_paid = reliable.sort_values("mean", ascending=False).head(10)
        fig = px.bar(top_paid, x="mean", y="job_title", orientation="h", color="mean",
                     title="Top 10 Highest Paying Job Titles")
        fig.update_layout(xaxis_title="Average Salary (₹)", yaxis_title="Job Title",
                          yaxis={"autorange": "reversed"}, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

        top_common = stats.sort_values("count", ascending=False).head(10)
        fig = px.bar(top_common, x="count", y="job_title", orientation="h", color="count",
                     title="Top 10 Most Common Job Titles")
        fig.update_layout(xaxis_title="Number of Records", yaxis_title="Job Title",
                          yaxis={"autorange": "reversed"}, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with t_loc:
        loc = df.groupby("company_location")["salary_in_inr"].agg(["mean", "count"]).reset_index()
        loc_rel = loc[loc["count"] >= 3]
        if loc_rel.empty:
            loc_rel = loc
        top_loc = loc_rel.sort_values("mean", ascending=False).head(10)
        fig = px.bar(top_loc, x="company_location", y="mean", color="mean",
                     title="Top Countries by Average Salary (3+ records)")
        fig.update_layout(xaxis_title="Country", yaxis_title="Average Salary (₹)", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

        hiring = loc.sort_values("count", ascending=False).head(10)
        fig = px.bar(hiring, x="company_location", y="count", color="count", text_auto=True,
                     title="Top Hiring Countries")
        fig.update_layout(xaxis_title="Country", yaxis_title="Jobs", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with t_work:
        w1, w2 = st.columns(2)

        remote_df = df["remote_label"].value_counts().reset_index()
        remote_df.columns = ["Work Style", "Count"]
        w1.plotly_chart(px.pie(remote_df, names="Work Style", values="Count", hole=0.4,
                               title="Remote Work Distribution"), use_container_width=True)

        size_df = df["company_size"].value_counts().reset_index()
        size_df.columns = ["Company Size", "Count"]
        w2.plotly_chart(px.pie(size_df, names="Company Size", values="Count", hole=0.4,
                               title="Company Size Distribution"), use_container_width=True)

        emp_df = df["employment_type"].value_counts().reset_index()
        emp_df.columns = ["Employment Type", "Count"]
        w1.plotly_chart(px.bar(emp_df, x="Employment Type", y="Count", color="Employment Type",
                               text_auto=True, title="Employment Type"), use_container_width=True)

        size_salary = df.groupby("company_size")["salary_in_inr"].mean().reset_index()
        fig = px.bar(size_salary, x="company_size", y="salary_in_inr", color="company_size",
                     text_auto=".2s", title="Average Salary by Company Size")
        fig.update_layout(xaxis_title="Company Size", yaxis_title="Average Salary (₹)", showlegend=False)
        w2.plotly_chart(fig, use_container_width=True)

    with t_data:
        st.dataframe(df, use_container_width=True)
        st.download_button("⬇ Download Filtered Dataset", df.to_csv(index=False).encode("utf-8"),
                           file_name="filtered_salary_dataset.csv", mime="text/csv")


# ============================================================
# 💰 SALARY PREDICTION (real ML model)
# ============================================================
elif menu == "💰 Salary Prediction (ML)":
    need_salary_data()
    st.title("💰 AI Salary Prediction")
    st.write("A Random Forest model trained on the salary dataset estimates salary from your profile.")

    if not SKLEARN_AVAILABLE:
        st.error("❌ scikit-learn is not installed. Add 'scikit-learn' to requirements.txt.")
        st.stop()

    FEATURES = ["job_title", "experience_level", "employment_type",
                "company_size", "remote_ratio", "company_location", "work_year"]
    CATEGORICAL = ["job_title", "experience_level", "employment_type", "company_size", "company_location"]

    @st.cache_resource(show_spinner="Training model...")
    def train_model(data):
        X, y = data[FEATURES], data["salary_in_usd"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        pre = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
            remainder="passthrough",
        )
        model = Pipeline([
            ("prep", pre),
            ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        return model, r2_score(y_test, pred), mean_absolute_error(y_test, pred)

    model, r2, mae = train_model(salary_df[FEATURES + ["salary_in_usd"]])

    m1, m2 = st.columns(2)
    m1.metric("Model R² Score (test data)", f"{r2:.2f}")
    m2.metric("Typical Error (MAE)", f"${mae:,.0f}")
    st.markdown("---")

    c1, c2 = st.columns(2)
    job_title = c1.selectbox("💼 Job Title", sorted(salary_df["job_title"].unique()),
                             index=sorted(salary_df["job_title"].unique()).index("Data Scientist")
                             if "Data Scientist" in set(salary_df["job_title"]) else 0)
    experience = c2.selectbox("👨‍💻 Experience Level", [v for v in EXP_MAP.values() if v in set(salary_df["experience_level"])])

    c3, c4 = st.columns(2)
    employment = c3.selectbox("📋 Employment Type", sorted(salary_df["employment_type"].unique()))
    size = c4.selectbox("🏢 Company Size", sorted(salary_df["company_size"].unique()))

    c5, c6 = st.columns(2)
    remote_label = c5.selectbox("🏠 Work Style", [REMOTE_MAP[k] for k in (0, 50, 100)])
    country = c6.selectbox("🌍 Company Country", sorted(salary_df["company_location"].unique()))

    year = st.selectbox("📅 Year", sorted(salary_df["work_year"].unique(), reverse=True))
    remote_ratio = {v: k for k, v in REMOTE_MAP.items()}[remote_label]

    if st.button("💰 Predict Salary"):
        row = pd.DataFrame([{
            "job_title": job_title, "experience_level": experience, "employment_type": employment,
            "company_size": size, "remote_ratio": remote_ratio,
            "company_location": country, "work_year": year,
        }])
        usd = float(model.predict(row)[0])
        inr = usd * usd_to_inr

        st.success("🎉 Prediction completed")
        r1, r2c, r3 = st.columns(3)
        r1.metric("Annual Salary (USD)", f"${usd:,.0f}")
        r2c.metric("Annual Salary (INR)", f"₹{inr:,.0f}")
        r3.metric("Monthly (INR)", f"₹{inr / 12:,.0f}")
        st.info(f"📊 Likely range: ₹{max(inr - mae * usd_to_inr, 0):,.0f} - ₹{(inr + mae * usd_to_inr):,.0f}")

        same = salary_df[salary_df["job_title"] == job_title]["salary_in_inr"]
        if len(same):
            st.write(f"For comparison, the dataset average for **{job_title}** is ₹{same.mean():,.0f} "
                     f"({len(same)} records).")

        st.warning("This dataset contains global salaries in USD (mostly US-based companies). "
                   "Treat the result as an indicative estimate, not an Indian market salary offer.")


# ============================================================
# ℹ️ ABOUT
# ============================================================
elif menu == "ℹ️ About":
    st.title("ℹ️ About Project")
    st.markdown(
        """
        **AI Resume Screening & Job Market Analytics** helps job seekers understand how well
        their resume fits a role and how the job market looks.

        **Features**
        - ATS score = 70% skill match for the chosen role + 30% resume quality checks
        - Job-role recommendation from resume skills
        - Matching real job listings from the job dataset
        - Interactive job market analytics with filters
        - Salary prediction with a Random Forest model

        **Technologies**
        Python, Streamlit, Pandas, Plotly, pdfplumber, python-docx, scikit-learn

        **Limitations**
        - Skills are matched from a fixed keyword list (no synonym understanding)
        - Scanned or image-based resumes cannot be read
        - Salary data is global USD data, so predictions for India are indicative
        - Exchange rate is manual (set in the sidebar)

        **Future Work**
        NLP / TF-IDF resume-job matching, live exchange rates, India-specific salary data.
        """
    )
