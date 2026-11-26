import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import engine


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="InternMatch AI",
    page_icon="🎓",
    layout="wide"
)


# ==========================================================
# SESSION STATE
# ==========================================================

if "student_data" not in st.session_state:
    st.session_state.student_data = None

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "bulk_result_df" not in st.session_state:
    st.session_state.bulk_result_df = None

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"


# ==========================================================
# DASHBOARD BUTTON
# ==========================================================

if st.button("📊 Show Dashboard"):
    st.session_state.page = "Dashboard"
    st.rerun()

st.info("👈 Click the arrow at the top-left to open the sidebar.")


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("🎓 InternMatch AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Upload Student Data",
        "Student Recommendation",
        "Bulk Analysis",
        "Internship Explorer",
        "Model Evaluation"
    ],
    key="page"
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Smart Internship Recommendation System using Machine Learning."
)


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def load_student_file(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    elif filename.endswith((".xlsx", ".xls", ".xlsm")):
        return pd.read_excel(uploaded_file)

    elif filename.endswith(".json"):
        return pd.read_json(uploaded_file)

    else:
        raise ValueError(
            "Unsupported file. Upload CSV, Excel or JSON."
        )


def find_column(df, names):

    for col in df.columns:

        clean_col = (
            str(col)
            .strip()
            .lower()
            .replace(" ", "_")
        )

        for name in names:

            clean_name = (
                name
                .lower()
                .replace(" ", "_")
            )

            if clean_col == clean_name:
                return col

    return None


def safe_numeric(df, column):

    if column is None:
        return None

    return pd.to_numeric(
        df[column],
        errors="coerce"
    )


def create_bar_chart(df, column, title, xlabel):

    if column is None:
        return

    counts = (
        df[column]
        .astype(str)
        .replace("nan", np.nan)
        .dropna()
        .value_counts()
    )

    if counts.empty:
        return

    fig, ax = plt.subplots()

    counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Students")

    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


def show_student_data(df):

    st.subheader("📊 Student Dataset")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Students",
        len(df)
    )

    c2.metric(
        "Columns",
        len(df.columns)
    )

    c3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    c4.metric(
        "Duplicate Rows",
        int(df.duplicated().sum())
    )

    st.subheader("Student Data Preview")

    st.dataframe(
        df,
        use_container_width=True
    )

    # ======================================================
    # DOMAIN
    # ======================================================

    domain_col = find_column(
        df,
        [
            "domain_interest",
            "domain",
            "interest_domain"
        ]
    )

    if domain_col:

        st.subheader("🎯 Domain Interest")

        create_bar_chart(
            df,
            domain_col,
            "Student Domain Interest",
            "Domain"
        )

    # ======================================================
    # CAREER
    # ======================================================

    career_col = find_column(
        df,
        [
            "career_goal",
            "career",
            "career_interest"
        ]
    )

    if career_col:

        st.subheader("💼 Career Goals")

        create_bar_chart(
            df,
            career_col,
            "Career Goal Distribution",
            "Career Goal"
        )

    # ======================================================
    # EDUCATION
    # ======================================================

    education_col = find_column(
        df,
        [
            "education",
            "qualification",
            "degree"
        ]
    )

    if education_col:

        st.subheader("🎓 Education")

        create_bar_chart(
            df,
            education_col,
            "Education Distribution",
            "Education"
        )

    # ======================================================
    # EXPERIENCE
    # ======================================================

    experience_col = find_column(
        df,
        [
            "experience_level",
            "experience",
            "experiencelevel"
        ]
    )

    if experience_col:

        st.subheader("🧑‍💻 Experience Level")

        create_bar_chart(
            df,
            experience_col,
            "Experience Level",
            "Experience"
        )

    # ======================================================
    # NUMERIC FEATURES
    # ======================================================

    numeric_columns = []

    project_col = find_column(
        df,
        [
            "projects_count",
            "projects",
            "project_count"
        ]
    )

    certification_col = find_column(
        df,
        [
            "certifications_count",
            "certifications",
            "certification_count"
        ]
    )

    skills_col = find_column(
        df,
        [
            "skills_count",
            "skills",
            "skill_count"
        ]
    )

    if project_col:
        numeric_columns.append(project_col)

    if certification_col:
        numeric_columns.append(certification_col)

    if skills_col:
        numeric_columns.append(skills_col)

    if numeric_columns:

        st.subheader("📈 Student Profile Statistics")

        numeric_df = df[numeric_columns].copy()

        for col in numeric_columns:
            numeric_df[col] = pd.to_numeric(
                numeric_df[col],
                errors="coerce"
            )

        st.dataframe(
            numeric_df.describe(),
            use_container_width=True
        )


# ==========================================================
# DASHBOARD
# ==========================================================

if page == "Dashboard":

    st.title("🎓 InternMatch AI")

    st.subheader(
        "Smart Internship Recommendation System"
    )

    # ======================================================
    # BASIC SYSTEM INFORMATION
    # ======================================================

    try:

        internships = engine.public_listings()

        internship_count = len(
            internships
        )

    except Exception:

        internships = []
        internship_count = 0

    try:

        evaluation = engine.evaluation()

        accuracy = evaluation.get(
            "accuracy",
            0
        )

    except Exception:

        evaluation = {}
        accuracy = 0

    # ======================================================
    # MAIN METRICS
    # ======================================================

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        if st.session_state.student_data is not None:

            st.metric(
                "Students",
                len(
                    st.session_state.student_data
                )
            )

        else:

            st.metric(
                "Students",
                "0"
            )

    with c2:

        st.metric(
            "Internships",
            internship_count
        )

    with c3:

        st.metric(
            "Model Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with c4:

        if st.session_state.analysis_result:

            score = st.session_state.analysis_result.get(
                "match_score",
                0
            )

            st.metric(
                "Latest Match",
                f"{score:.1f}%"
            )

        else:

            st.metric(
                "Latest Match",
                "—"
            )

    st.markdown("---")

    # ======================================================
    # DATASET STATUS
    # ======================================================

    if st.session_state.student_data is not None:

        st.success(
            f"Student dataset loaded: "
            f"{st.session_state.uploaded_filename}"
        )

    else:

        st.info(
            "No student dataset loaded. "
            "Use 'Upload Student Data' from the sidebar."
        )

    # ======================================================
    # ML ANALYSIS STATUS
    # ======================================================

    if st.session_state.bulk_result_df is not None:

        st.success(
            "Bulk ML analysis is available on the dashboard."
        )

    elif st.session_state.student_data is not None:

        st.info(
            "Student data is loaded. "
            "Use 'Bulk Analysis' to generate ML predictions "
            "for the complete dataset."
        )

    # ======================================================
    # STUDENT PROFILE ANALYSIS
    # ======================================================

    if st.session_state.student_data is not None:

        df = st.session_state.student_data

        st.header("📊 Student Profile Analysis")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Students",
            len(df)
        )

        education_col = find_column(
            df,
            [
                "education",
                "qualification",
                "degree"
            ]
        )

        experience_col = find_column(
            df,
            [
                "experience_level",
                "experience",
                "experiencelevel"
            ]
        )

        project_col = find_column(
            df,
            [
                "projects_count",
                "projects",
                "project_count"
            ]
        )

        certification_col = find_column(
            df,
            [
                "certifications_count",
                "certifications",
                "certification_count"
            ]
        )

        skills_col = find_column(
            df,
            [
                "skills_count",
                "skills",
                "skill_count"
            ]
        )

        c2.metric(
            "Education Types",
            df[education_col].nunique()
            if education_col else 0
        )

        c3.metric(
            "Experience Levels",
            df[experience_col].nunique()
            if experience_col else 0
        )

        c4.metric(
            "Average Projects",
            f"{safe_numeric(df, project_col).mean():.1f}"
            if project_col else "0"
        )

        # ==================================================
        # DOMAIN INTEREST
        # ==================================================

        st.subheader("🎯 Domain Interest Analysis")

        domain_col = find_column(
            df,
            [
                "domain_interest",
                "domain",
                "interest_domain"
            ]
        )

        if domain_col:

            create_bar_chart(
                df,
                domain_col,
                "Students by Domain Interest",
                "Domain"
            )

        # ==================================================
        # EDUCATION
        # ==================================================

        st.subheader("🎓 Education Analysis")

        if education_col:

            create_bar_chart(
                df,
                education_col,
                "Students by Education",
                "Education"
            )

        # ==================================================
        # EXPERIENCE
        # ==================================================

        st.subheader("🧑‍💻 Experience Analysis")

        if experience_col:

            create_bar_chart(
                df,
                experience_col,
                "Students by Experience Level",
                "Experience"
            )

        # ==================================================
        # PROJECT / CERTIFICATION / SKILLS
        # ==================================================

        profile_columns = []

        if project_col:
            profile_columns.append(project_col)

        if certification_col:
            profile_columns.append(certification_col)

        if skills_col:
            profile_columns.append(skills_col)

        if profile_columns:

            st.subheader(
                "📈 Student Skills and Experience Profile"
            )

            profile_df = df[
                profile_columns
            ].copy()

            for col in profile_columns:

                profile_df[col] = pd.to_numeric(
                    profile_df[col],
                    errors="coerce"
                )

            averages = profile_df.mean()

            fig, ax = plt.subplots()

            averages.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title(
                "Average Student Profile"
            )

            ax.set_ylabel(
                "Average Count"
            )

            plt.xticks(
                rotation=45
            )

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

    # ======================================================
    # BULK ML ANALYSIS
    # ======================================================

    if st.session_state.bulk_result_df is not None:

        result_df = (
            st.session_state.bulk_result_df
        )

        st.header("🤖 ML Prediction Analysis")

        # ----------------------------------------------
        # Prediction Metrics
        # ----------------------------------------------

        total_predictions = len(
            result_df
        )

        valid_predictions = len(
            result_df[
                result_df[
                    "Predicted Category"
                ].notna()
            ]
        )

        average_match = pd.to_numeric(
            result_df[
                "Match Score"
            ],
            errors="coerce"
        ).mean()

        average_confidence = pd.to_numeric(
            result_df[
                "Confidence"
            ],
            errors="coerce"
        ).mean()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Predictions",
            total_predictions
        )

        c2.metric(
            "Valid Predictions",
            valid_predictions
        )

        c3.metric(
            "Average Match",
            f"{average_match:.1f}%"
            if not pd.isna(average_match)
            else "0%"
        )

        c4.metric(
            "Average Confidence",
            f"{average_confidence:.1f}%"
            if not pd.isna(average_confidence)
            else "0%"
        )

        # ----------------------------------------------
        # PREDICTED CATEGORY
        # ----------------------------------------------

        st.subheader(
            "🔮 Predicted Internship Category"
        )

        category_counts = (
            result_df[
                "Predicted Category"
            ]
            .value_counts()
        )

        if not category_counts.empty:

            fig, ax = plt.subplots()

            category_counts.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title(
                "Predicted Internship Categories"
            )

            ax.set_xlabel(
                "Internship Category"
            )

            ax.set_ylabel(
                "Students"
            )

            plt.xticks(
                rotation=45
            )

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

        # ----------------------------------------------
        # MATCH SCORE
        # ----------------------------------------------

        st.subheader(
            "📊 Match Score Analysis"
        )

        match_values = pd.to_numeric(
            result_df[
                "Match Score"
            ],
            errors="coerce"
        ).dropna()

        if not match_values.empty:

            fig, ax = plt.subplots()

            ax.hist(
                match_values,
                bins=10
            )

            ax.set_title(
                "Match Score Distribution"
            )

            ax.set_xlabel(
                "Match Score (%)"
            )

            ax.set_ylabel(
                "Number of Students"
            )

            st.pyplot(fig)

            plt.close(fig)

        # ----------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------

        st.subheader(
            "🧠 Prediction Confidence Analysis"
        )

        confidence_values = pd.to_numeric(
            result_df[
                "Confidence"
            ],
            errors="coerce"
        ).dropna()

        if not confidence_values.empty:

            fig, ax = plt.subplots()

            ax.hist(
                confidence_values,
                bins=10
            )

            ax.set_title(
                "Prediction Confidence Distribution"
            )

            ax.set_xlabel(
                "Confidence (%)"
            )

            ax.set_ylabel(
                "Students"
            )

            st.pyplot(fig)

            plt.close(fig)

        # ----------------------------------------------
        # SKILL GAP
        # ----------------------------------------------

        st.subheader(
            "📚 Skill Gap Analysis"
        )

        if "Missing Skills" in result_df.columns:

            skill_counter = {}

            for skills in result_df[
                "Missing Skills"
            ]:

                if pd.isna(skills):
                    continue

                if isinstance(
                    skills,
                    list
                ):

                    items = skills

                else:

                    items = str(
                        skills
                    ).split(",")

                for skill in items:

                    skill = str(
                        skill
                    ).strip()

                    if skill:

                        skill_counter[
                            skill
                        ] = (
                            skill_counter.get(
                                skill,
                                0
                            ) + 1
                        )

            if skill_counter:

                gap_df = (
                    pd.DataFrame(
                        list(
                            skill_counter.items()
                        ),
                        columns=[
                            "Skill",
                            "Students"
                        ]
                    )
                    .sort_values(
                        "Students",
                        ascending=False
                    )
                )

                st.dataframe(
                    gap_df,
                    use_container_width=True
                )

        # ----------------------------------------------
        # RESULT TABLE
        # ----------------------------------------------

        st.subheader(
            "📋 Bulk Prediction Results"
        )

        st.dataframe(
            result_df,
            use_container_width=True
        )

    # ======================================================
    # MODEL PERFORMANCE
    # ======================================================

    st.header("⚙️ Model Performance")

    if evaluation:

        precision = evaluation.get(
            "precision",
            evaluation.get(
                "macro_precision",
                0
            )
        )

        recall = evaluation.get(
            "recall",
            evaluation.get(
                "macro_recall",
                0
            )
        )

        f1 = evaluation.get(
            "f1",
            evaluation.get(
                "macro_f1",
                0
            )
        )

        performance = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],
            "Score": [
                accuracy,
                precision,
                recall,
                f1
            ]
        })

        fig, ax = plt.subplots()

        ax.bar(
            performance["Metric"],
            performance["Score"]
        )

        ax.set_ylim(
            0,
            1
        )

        ax.set_ylabel(
            "Score"
        )

        ax.set_title(
            "Decision Tree Model Performance"
        )

        st.pyplot(fig)

        plt.close(fig)


# ==========================================================
# UPLOAD STUDENT DATA
# ==========================================================

elif page == "Upload Student Data":

    st.title("📂 Upload Student Data")

    st.write(
        "Upload your own student dataset for analysis."
    )

    uploaded_file = st.file_uploader(
        "Choose Student Dataset",
        type=[
            "csv",
            "xlsx",
            "xls",
            "xlsm",
            "json"
        ]
    )

    if uploaded_file is not None:

        try:

            df = load_student_file(
                uploaded_file
            )

            st.session_state.student_data = df

            st.session_state.uploaded_filename = (
                uploaded_file.name
            )

            # Clear previous bulk results
            st.session_state.bulk_result_df = None

            st.success(
                "Student dataset uploaded successfully!"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Rows",
                df.shape[0]
            )

            c2.metric(
                "Columns",
                df.shape[1]
            )

            c3.metric(
                "Missing Values",
                int(
                    df.isnull().sum().sum()
                )
            )

            st.subheader(
                "Detected Columns"
            )

            st.write(
                list(df.columns)
            )

            st.subheader(
                "Preview"
            )

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            st.info(
                "Your dataset is now available in the Dashboard."
            )

        except Exception as e:

            st.error(
                f"Error loading dataset: {e}"
            )


# ==========================================================
# STUDENT RECOMMENDATION
# ==========================================================

elif page == "Student Recommendation":

    st.title(
        "🎯 Student Internship Recommendation"
    )

    st.write(
        "Enter student details to predict the suitable internship category."
    )

    with st.form("student_form"):

        name = st.text_input(
            "Student Name"
        )

        education = st.text_input(
            "Education",
            value="B.Tech"
        )

        domain = st.text_input(
            "Domain Interest",
            value="Data Analytics"
        )

        career_goal = st.text_input(
            "Career Goal",
            value="Data Analyst"
        )

        experience = st.text_input(
            "Experience Level",
            value="Beginner"
        )

        projects = st.number_input(
            "Projects Count",
            min_value=0,
            value=2
        )

        certifications = st.number_input(
            "Certifications Count",
            min_value=0,
            value=1
        )

        skills = st.text_area(
            "Skills",
            value="Python, SQL, Excel"
        )

        location = st.text_input(
            "Preferred Location",
            value="Remote"
        )

        duration = st.text_input(
            "Preferred Duration",
            value="3 months"
        )

        submit = st.form_submit_button(
            "🔍 Get Recommendation"
        )

    if submit:

        try:

            skill_list = [
                x.strip()
                for x in skills.split(",")
                if x.strip()
            ]

            # ------------------------------------------
            # MODEL COMPATIBILITY
            # ------------------------------------------

            model_education = education

            if education.strip().lower() in {
                "b.tech",
                "btech"
            }:

                model_education = "B.Tech CSE"

            model_experience = experience

            if experience.strip().lower() in {
                "beginner",
                "fresher",
                "freshers",
                "no experience"
            }:

                model_experience = "None"

            # ------------------------------------------
            # CREATE STUDENT RECORD
            # ------------------------------------------

            student = {
                "student_name": name,
                "education": model_education,
                "domain_interest": domain,
                "career_goal": career_goal,
                "experience_level": model_experience,
                "projects_count": projects,
                "certifications_count": certifications,
                "skills_count": len(skill_list),
                "skills": skills,
                "preferred_location": location,
                "preferred_duration_months": 3
            }

            single_df = pd.DataFrame(
                [student]
            )

            # ------------------------------------------
            # RUN MODEL
            # ------------------------------------------

            job = engine.analyse(
                single_df
            )

            if not job.get(
                "rows"
            ):

                raise ValueError(
                    "No student result was returned."
                )

            row = job[
                "rows"
            ][0]

            # ------------------------------------------
            # GET RECOMMENDATIONS
            # ------------------------------------------

            details = engine.details(
                row
            )

            result = {

                "predicted_category":
                    row.get(
                        "predicted_category"
                    ) or "Unknown",

                "match_score":
                    float(
                        row.get(
                            "match_score"
                        ) or 0
                    ),

                "confidence":
                    float(
                        row.get(
                            "confidence"
                        ) or 0
                    ) / 100.0,

                "recommendations":
                    details.get(
                        "recommended",
                        []
                    ),

                "skill_gaps":
                    row.get(
                        "missing_skills",
                        []
                    )
            }

            st.session_state.analysis_result = (
                result
            )

            st.success(
                "Recommendation generated successfully!"
            )

            # ------------------------------------------
            # RESULT METRICS
            # ------------------------------------------

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Predicted Category",
                result[
                    "predicted_category"
                ]
            )

            c2.metric(
                "Match Score",
                f"{result['match_score']:.1f}%"
            )

            c3.metric(
                "Confidence",
                f"{result['confidence'] * 100:.1f}%"
            )

            # ------------------------------------------
            # RECOMMENDATIONS
            # ------------------------------------------

            st.subheader(
                "Recommended Internships"
            )

            recommendations = result[
                "recommendations"
            ]

            if recommendations:

                rec_df = pd.DataFrame(
                    recommendations
                )

                st.dataframe(
                    rec_df,
                    use_container_width=True
                )

            else:

                st.info(
                    "No matching internships found."
                )

            # ------------------------------------------
            # SKILL GAP
            # ------------------------------------------

            st.subheader(
                "📚 Skill Gap"
            )

            gaps = result[
                "skill_gaps"
            ]

            if gaps:

                for gap in gaps:

                    st.write(
                        "• " + str(gap)
                    )

            else:

                st.success(
                    "No major skill gaps identified."
                )

        except Exception as e:

            st.error(
                f"Recommendation error: {e}"
            )


# ==========================================================
# BULK ANALYSIS
# ==========================================================

elif page == "Bulk Analysis":

    st.title(
        "📊 Bulk Student Analysis"
    )

    # Use uploaded dashboard data if available
    if st.session_state.student_data is not None:

        st.info(
            "Student dataset from 'Upload Student Data' is already available."
        )

        use_existing = st.checkbox(
            "Use uploaded student dataset",
            value=True
        )

        if use_existing:

            df = (
                st.session_state.student_data
            )

        else:

            df = None

    else:

        df = None

    # Optional separate upload
    if df is None:

        uploaded_file = st.file_uploader(
            "Upload student CSV or Excel file",
            type=[
                "csv",
                "xlsx",
                "xls",
                "xlsm",
                "json"
            ],
            key="bulk_file"
        )

        if uploaded_file:

            try:

                df = load_student_file(
                    uploaded_file
                )

            except Exception as e:

                st.error(
                    f"Error loading dataset: {e}"
                )

                df = None

    if df is not None:

        st.success(
            f"{len(df)} students loaded."
        )

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        if st.button(
            "▶️ Run Bulk Analysis"
        ):

            try:

                progress = st.progress(
                    0
                )

                # --------------------------------------
                # IMPORTANT:
                # engine.analyse() expects a DataFrame
                # --------------------------------------

                job = engine.analyse(
                    df.copy()
                )

                rows = job.get(
                    "rows",
                    []
                )

                results = []

                total = len(rows)

                for i, row in enumerate(
                    rows
                ):

                    results.append({

                        "Student":
                            row.get(
                                "student_name",
                                f"Student {i + 1}"
                            ),

                        "Predicted Category":
                            row.get(
                                "predicted_category",
                                "Unknown"
                            ),

                        "Match Score":
                            row.get(
                                "match_score",
                                0
                            ),

                        "Confidence":
                            row.get(
                                "confidence",
                                0
                            ),

                        "Missing Skills":
                            ", ".join(
                                map(
                                    str,
                                    row.get(
                                        "missing_skills",
                                        []
                                    )
                                )
                            )
                    })

                    if total > 0:

                        progress.progress(
                            (i + 1) / total
                        )

                result_df = pd.DataFrame(
                    results
                )

                # Save results for Dashboard
                st.session_state.bulk_result_df = (
                    result_df
                )

                st.success(
                    "Bulk analysis completed successfully!"
                )

                st.dataframe(
                    result_df,
                    use_container_width=True
                )

                # --------------------------------------
                # SUMMARY
                # --------------------------------------

                st.subheader(
                    "📊 Bulk Analysis Summary"
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Students Analysed",
                    len(result_df)
                )

                c2.metric(
                    "Average Match Score",
                    f"{pd.to_numeric(
                        result_df['Match Score'],
                        errors='coerce'
                    ).mean():.1f}%"
                )

                c3.metric(
                    "Average Confidence",
                    f"{pd.to_numeric(
                        result_df['Confidence'],
                        errors='coerce'
                    ).mean():.1f}%"
                )

                # --------------------------------------
                # DOWNLOAD
                # --------------------------------------

                csv_result = (
                    result_df.to_csv(
                        index=False
                    )
                )

                st.download_button(
                    "⬇️ Download Results",
                    csv_result,
                    "internmatch_results.csv",
                    "text/csv"
                )

                st.info(
                    "The Dashboard is now connected to these ML results."
                )

            except Exception as e:

                st.error(
                    f"Bulk analysis error: {e}"
                )


# ==========================================================
# INTERNSHIP EXPLORER
# ==========================================================

elif page == "Internship Explorer":

    st.title(
        "💼 Internship Explorer"
    )

    try:

        listings = (
            engine.public_listings()
        )

        if listings:

            df = pd.DataFrame(
                listings
            )

            st.write(
                f"Total internships: {len(df)}"
            )

            st.dataframe(
                df,
                use_container_width=True
            )

            if "category" in df.columns:

                st.subheader(
                    "Internships by Category"
                )

                counts = (
                    df[
                        "category"
                    ].value_counts()
                )

                fig, ax = plt.subplots()

                counts.plot(
                    kind="bar",
                    ax=ax
                )

                ax.set_title(
                    "Internship Category Distribution"
                )

                ax.set_xlabel(
                    "Category"
                )

                ax.set_ylabel(
                    "Internships"
                )

                plt.xticks(
                    rotation=45
                )

                plt.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

        else:

            st.warning(
                "No internship listings available."
            )

    except Exception as e:

        st.error(
            f"Could not load internships: {e}"
        )


# ==========================================================
# MODEL EVALUATION
# ==========================================================

elif page == "Model Evaluation":

    st.title(
        "🤖 Model Evaluation"
    )

    try:

        evaluation = (
            engine.evaluation()
        )

        accuracy = evaluation.get(
            "accuracy",
            0
        )

        precision = evaluation.get(
            "precision",
            evaluation.get(
                "macro_precision",
                0
            )
        )

        recall = evaluation.get(
            "recall",
            evaluation.get(
                "macro_recall",
                0
            )
        )

        f1 = evaluation.get(
            "f1",
            evaluation.get(
                "macro_f1",
                0
            )
        )

        # ----------------------------------------------
        # METRICS
        # ----------------------------------------------

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        c2.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )

        c3.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )

        c4.metric(
            "F1 Score",
            f"{f1 * 100:.2f}%"
        )

        # ----------------------------------------------
        # PERFORMANCE GRAPH
        # ----------------------------------------------

        st.subheader(
            "Model Performance"
        )

        performance = pd.DataFrame({

            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],

            "Score": [
                accuracy,
                precision,
                recall,
                f1
            ]
        })

        fig, ax = plt.subplots()

        ax.bar(
            performance[
                "Metric"
            ],
            performance[
                "Score"
            ]
        )

        ax.set_ylim(
            0,
            1
        )

        ax.set_ylabel(
            "Score"
        )

        ax.set_title(
            "Decision Tree Model Performance"
        )

        st.pyplot(fig)

        plt.close(fig)

    except Exception as e:

        st.error(
            f"Could not load model evaluation: {e}"
        )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.caption(
    "InternMatch AI | Smart Internship Recommendation System"
)