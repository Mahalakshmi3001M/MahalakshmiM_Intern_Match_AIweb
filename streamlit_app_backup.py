import json
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import engine


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="InternMatch AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>

    .main {
        padding-top: 1rem;
    }

    .metric-card {
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        background-color: white;
        text-align: center;
    }

    .metric-title {
        font-size: 14px;
        color: #6b7280;
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
    }

    .section-title {
        font-size: 24px;
        font-weight: 700;
        margin-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# SESSION STATE
# ==========================================================

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None


# ==========================================================
# HEADER
# ==========================================================

st.title("🎓 InternMatch AI")

st.markdown(
    """
    **Smart Internship Recommendation System**

    Predict suitable internship categories, match students with
    internship opportunities, and identify missing skills.
    """
)

st.divider()


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("InternMatch AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Student Recommendation",
        "Bulk Analysis",
        "Internship Explorer",
        "Model Evaluation",
    ],
)


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def metric_card(title, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def create_bar_chart(
    data,
    x_column,
    y_column,
    title,
    xlabel=None,
    ylabel=None,
):

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        data[x_column],
        data[y_column],
    )

    ax.set_title(title)

    if xlabel:
        ax.set_xlabel(xlabel)

    if ylabel:
        ax.set_ylabel(ylabel)

    ax.tick_params(
        axis="x",
        rotation=35,
    )

    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True,
    )

    plt.close(fig)


def load_metrics():

    path = RESULTS_DIR / "metrics.json"

    if not path.exists():
        return {}

    try:
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    except Exception:
        return {}


# ==========================================================
# DASHBOARD
# ==========================================================

if page == "Dashboard":

    st.header("Dashboard")

    st.write(
        "Overview of the InternMatch AI recommendation system."
    )

    # ------------------------------------------------------
    # Basic project data
    # ------------------------------------------------------

    try:

        listings = engine.public_listings()

        internship_count = listings["count"]

    except Exception:

        internship_count = 0

    metrics = load_metrics()

    accuracy = (
        metrics.get(
            "accuracy",
            0,
        )
        * 100
        if metrics.get("accuracy", 0) <= 1
        else metrics.get("accuracy", 0)
    )

    # ------------------------------------------------------
    # Existing dashboard-style metrics
    # ------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Internship Listings",
            internship_count,
        )

    with col2:
        metric_card(
            "Model Accuracy",
            f"{accuracy:.2f}%",
        )

    with col3:
        metric_card(
            "Model",
            "Decision Tree",
        )

    with col4:

        if st.session_state.analysis_result:

            avg_match = (
                st.session_state
                .analysis_result["summary"]
                .get(
                    "avg_match",
                    0,
                )
            )

        else:

            avg_match = 0

        metric_card(
            "Average Match",
            f"{avg_match:.1f}%",
        )

    st.divider()

    # ======================================================
    # ORIGINAL DASHBOARD CONTENT
    # ======================================================

    st.subheader("Student Analysis")

    if st.session_state.analysis_result:

        summary = (
            st.session_state
            .analysis_result["summary"]
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Students Analysed",
                summary["analysed"],
            )

        with c2:
            st.metric(
                "High Matches",
                summary["high_match"],
            )

        with c3:
            st.metric(
                "Needs Fix",
                summary["needs_fix"],
            )

    else:

        st.info(
            "No student dataset has been analysed yet."
        )

    # ======================================================
    # NEW VISUALIZATION SECTION
    # ======================================================

    st.divider()

    st.header("📊 Analytics & Visualizations")

    st.caption(
        "These charts are an additional visualization layer "
        "and do not change the existing recommendation system."
    )

    if st.session_state.analysis_result:

        result = (
            st.session_state
            .analysis_result
        )

        rows = result["rows"]

        valid_rows = [
            row
            for row in rows
            if row["status"] != "Needs fix"
        ]

        # --------------------------------------------------
        # Category distribution
        # --------------------------------------------------

        if valid_rows:

            category_data = (
                pd.Series(
                    [
                        row[
                            "predicted_category"
                        ]
                        for row
                        in valid_rows
                    ]
                )
                .value_counts()
                .reset_index()
            )

            category_data.columns = [
                "Category",
                "Count",
            ]

            create_bar_chart(
                category_data,
                "Category",
                "Count",
                "Predicted Internship Category Distribution",
                ylabel="Number of Students",
            )

            # ------------------------------------------------
            # Match score distribution
            # ------------------------------------------------

            score_data = pd.DataFrame(
                {
                    "Match Score": [
                        row[
                            "match_score"
                        ]
                        for row
                        in valid_rows
                    ]
                }
            )

            fig, ax = plt.subplots(
                figsize=(8, 4)
            )

            ax.hist(
                score_data[
                    "Match Score"
                ],
                bins=10,
            )

            ax.set_title(
                "Student Match Score Distribution"
            )

            ax.set_xlabel(
                "Match Score (%)"
            )

            ax.set_ylabel(
                "Number of Students"
            )

            fig.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True,
            )

            plt.close(fig)

            # ------------------------------------------------
            # Experience distribution
            # ------------------------------------------------

            experience_data = (
                pd.Series(
                    [
                        row[
                            "experience_level"
                        ]
                        for row
                        in valid_rows
                    ]
                )
                .value_counts()
                .reset_index()
            )

            experience_data.columns = [
                "Experience",
                "Count",
            ]

            create_bar_chart(
                experience_data,
                "Experience",
                "Count",
                "Experience Level Distribution",
                ylabel="Number of Students",
            )

            # ------------------------------------------------
            # Domain distribution
            # ------------------------------------------------

            domain_data = (
                pd.Series(
                    [
                        row[
                            "domain_interest"
                        ]
                        for row
                        in valid_rows
                    ]
                )
                .value_counts()
                .reset_index()
            )

            domain_data.columns = [
                "Domain",
                "Count",
            ]

            create_bar_chart(
                domain_data,
                "Domain",
                "Count",
                "Student Domain Interest",
                ylabel="Number of Students",
            )

            # ------------------------------------------------
            # Projects vs certifications
            # ------------------------------------------------

            scatter_df = pd.DataFrame(
                {
                    "Projects": [
                        row[
                            "projects_count"
                        ]
                        for row
                        in valid_rows
                    ],
                    "Certifications": [
                        row[
                            "certifications_count"
                        ]
                        for row
                        in valid_rows
                    ],
                }
            )

            fig, ax = plt.subplots(
                figsize=(8, 4)
            )

            ax.scatter(
                scatter_df[
                    "Projects"
                ],
                scatter_df[
                    "Certifications"
                ],
            )

            ax.set_title(
                "Projects vs Certifications"
            )

            ax.set_xlabel(
                "Projects"
            )

            ax.set_ylabel(
                "Certifications"
            )

            fig.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True,
            )

            plt.close(fig)

        else:

            st.info(
                "No valid student records are available for charts."
            )

    else:

        st.info(
            "Run a student analysis from "
            "'Student Recommendation' or "
            "'Bulk Analysis' to populate the charts."
        )


# ==========================================================
# STUDENT RECOMMENDATION
# ==========================================================

elif page == "Student Recommendation":

    st.header("Student Recommendation")

    st.write(
        "Enter student information to predict an internship category "
        "and find matching opportunities."
    )

    with st.form(
        "student_form"
    ):

        name = st.text_input(
            "Student Name"
        )

        education = st.selectbox(
            "Education",
            engine.EDUCATION,
        )

        domain = st.selectbox(
            "Domain Interest",
            engine.DOMAINS,
        )

        goal = st.selectbox(
            "Career Goal",
            engine.GOALS,
        )

        experience = st.selectbox(
            "Experience Level",
            engine.EXPERIENCE,
        )

        projects = st.number_input(
            "Projects Count",
            min_value=0,
            max_value=50,
            value=2,
        )

        certifications = st.number_input(
            "Certifications Count",
            min_value=0,
            max_value=50,
            value=1,
        )

        skills = st.text_input(
            "Technical Skills",
            placeholder=(
                "Python, SQL, Pandas, Machine Learning"
            ),
        )

        location = st.selectbox(
            "Preferred Location",
            engine.LOCATIONS,
        )

        duration = st.number_input(
            "Maximum Internship Duration (months)",
            min_value=1,
            max_value=24,
            value=6,
        )

        submitted = st.form_submit_button(
            "Predict & Recommend"
        )

    if submitted:

        if not name.strip():

            st.error(
                "Please enter the student name."
            )

        elif not skills.strip():

            st.error(
                "Please enter at least one technical skill."
            )

        else:

            data = pd.DataFrame(
                [
                    {
                        "student_name":
                            name,

                        "education":
                            education,

                        "domain_interest":
                            domain,

                        "career_goal":
                            goal,

                        "projects_count":
                            projects,

                        "certifications_count":
                            certifications,

                        "experience_level":
                            experience,

                        "skills_count":
                            len(
                                engine._split_skills(
                                    skills
                                )
                            ),

                        "skills":
                            skills,

                        "preferred_location":
                            location,

                        "preferred_duration_months":
                            duration,
                    }
                ]
            )

            result = engine.analyse(
                data
            )

            st.session_state.analysis_result = (
                result
            )

            st.session_state.uploaded_filename = (
                "Manual Student Input"
            )

            st.success(
                "Student analysis completed successfully."
            )

    # ------------------------------------------------------
    # Show prediction
    # ------------------------------------------------------

    if st.session_state.analysis_result:

        rows = (
            st.session_state
            .analysis_result["rows"]
        )

        if rows:

            row = rows[0]

            if row["status"] == "Needs fix":

                st.error(
                    "The student data contains errors."
                )

                for error in row[
                    "errors"
                ]:

                    st.warning(
                        error
                    )

            else:

                st.divider()

                st.subheader(
                    "Prediction Result"
                )

                c1, c2, c3 = st.columns(3)

                with c1:

                    st.metric(
                        "Predicted Category",
                        row[
                            "predicted_category"
                        ],
                    )

                with c2:

                    st.metric(
                        "Model Confidence",
                        f"{row['confidence']:.1f}%",
                    )

                with c3:

                    st.metric(
                        "Best Match Score",
                        f"{row['match_score']:.1f}%",
                    )

                st.subheader(
                    "Recommended Internships"
                )

                details = engine.details(
                    row
                )

                recommendations = (
                    details[
                        "recommended"
                    ]
                )

                if recommendations:

                    rec_df = pd.DataFrame(
                        recommendations
                    )

                    display_columns = [
                        "title",
                        "company",
                        "category",
                        "location",
                        "work_mode",
                        "duration_months",
                        "match_score",
                        "missing_skills",
                    ]

                    display_columns = [
                        column
                        for column
                        in display_columns
                        if column
                        in rec_df.columns
                    ]

                    st.dataframe(
                        rec_df[
                            display_columns
                        ],
                        use_container_width=True,
                    )

                else:

                    st.info(
                        "No matching internships were found."
                    )

                st.subheader(
                    "Skill Gap"
                )

                missing = row[
                    "missing_skills"
                ]

                if missing:

                    for skill in missing:

                        st.write(
                            f"• {skill}"
                        )

                else:

                    st.success(
                        "No major skill gaps were identified."
                    )


# ==========================================================
# BULK ANALYSIS
# ==========================================================

elif page == "Bulk Analysis":

    st.header("Bulk Student Analysis")

    st.write(
        "Upload a student dataset to analyse multiple students."
    )

    uploaded_file = st.file_uploader(
        "Upload student file",
        type=[
            "csv",
            "tsv",
            "txt",
            "xlsx",
            "xls",
            "xlsm",
            "json",
            "xml",
        ],
    )

    if uploaded_file:

        if st.button(
            "Analyse Dataset",
            type="primary",
        ):

            try:

                data = engine.parse_upload(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                )

                result = engine.analyse(
                    data
                )

                st.session_state.analysis_result = (
                    result
                )

                st.session_state.uploaded_filename = (
                    uploaded_file.name
                )

                st.success(
                    "Dataset analysed successfully."
                )

            except Exception as exc:

                st.error(
                    f"Analysis failed: {exc}"
                )

    # ------------------------------------------------------
    # Results
    # ------------------------------------------------------

    if st.session_state.analysis_result:

        result = (
            st.session_state
            .analysis_result
        )

        summary = (
            result[
                "summary"
            ]
        )

        st.divider()

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            st.metric(
                "Total Rows",
                summary[
                    "total_rows"
                ],
            )

        with c2:

            st.metric(
                "Analysed",
                summary[
                    "analysed"
                ],
            )

        with c3:

            st.metric(
                "Needs Fix",
                summary[
                    "needs_fix"
                ],
            )

        with c4:

            st.metric(
                "Average Match",
                f"{summary['avg_match']:.1f}%",
            )

        st.subheader(
            "Analysis Results"
        )

        display_rows = []

        for row in result[
            "rows"
        ]:

            display_rows.append(
                {
                    "Student":
                        row[
                            "student_name"
                        ],

                    "Education":
                        row[
                            "education"
                        ],

                    "Domain":
                        row[
                            "domain_interest"
                        ],

                    "Career Goal":
                        row[
                            "career_goal"
                        ],

                    "Prediction":
                        row[
                            "predicted_category"
                        ],

                    "Confidence":
                        (
                            f"{row['confidence']:.1f}%"
                            if row[
                                "confidence"
                            ]
                            is not None
                            else ""
                        ),

                    "Match Score":
                        (
                            f"{row['match_score']:.1f}%"
                            if row[
                                "match_score"
                            ]
                            is not None
                            else ""
                        ),

                    "Status":
                        row[
                            "status"
                        ],
                }
            )

        results_df = pd.DataFrame(
            display_rows
        )

        st.dataframe(
            results_df,
            use_container_width=True,
        )

        # --------------------------------------------------
        # Download
        # --------------------------------------------------

        csv_data = "".join(
            engine.export_lines(
                result
            )
        )

        st.download_button(
            label="⬇️ Download Analysis CSV",
            data=csv_data,
            file_name="internmatch_analysis.csv",
            mime="text/csv",
        )


# ==========================================================
# INTERNSHIP EXPLORER
# ==========================================================

elif page == "Internship Explorer":

    st.header("Internship Explorer")

    listings = engine.public_listings()

    df = pd.DataFrame(
        listings[
            "items"
        ]
    )

    if df.empty:

        st.warning(
            "No internship listings found."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            categories = sorted(
                df[
                    "category"
                ].dropna().unique()
            )

            selected_category = st.selectbox(
                "Category",
                ["All"] + categories,
            )

        with col2:

            locations = sorted(
                df[
                    "location"
                ].dropna().unique()
            )

            selected_location = st.selectbox(
                "Location",
                ["All"] + locations,
            )

        filtered = df.copy()

        if selected_category != "All":

            filtered = filtered[
                filtered[
                    "category"
                ]
                == selected_category
            ]

        if selected_location != "All":

            filtered = filtered[
                filtered[
                    "location"
                ]
                == selected_location
            ]

        st.write(
            f"Showing {len(filtered)} internship listings."
        )

        columns = [
            "title",
            "company",
            "category",
            "location",
            "work_mode",
            "duration_months",
            "required_skills",
        ]

        columns = [
            column
            for column
            in columns
            if column
            in filtered.columns
        ]

        st.dataframe(
            filtered[
                columns
            ],
            use_container_width=True,
        )

        st.subheader(
            "Internship Category Distribution"
        )

        category_counts = (
            filtered[
                "category"
            ]
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            "Category",
            "Count",
        ]

        create_bar_chart(
            category_counts,
            "Category",
            "Count",
            "Internship Listings by Category",
            ylabel="Number of Listings",
        )


# ==========================================================
# MODEL EVALUATION
# ==========================================================

elif page == "Model Evaluation":

    st.header("Model Evaluation")

    metrics = load_metrics()

    if not metrics:

        st.warning(
            "Model evaluation file was not found."
        )

    else:

        accuracy = metrics.get(
            "accuracy",
            0,
        )

        if accuracy <= 1:

            accuracy *= 100

        precision = metrics.get(
            "precision",
            metrics.get(
                "macro_precision",
                0,
            ),
        )

        recall = metrics.get(
            "recall",
            metrics.get(
                "macro_recall",
                0,
            ),
        )

        f1 = metrics.get(
            "f1",
            metrics.get(
                "macro_f1",
                0,
            ),
        )

        if precision <= 1:
            precision *= 100

        if recall <= 1:
            recall *= 100

        if f1 <= 1:
            f1 *= 100

        # --------------------------------------------------
        # Metrics
        # --------------------------------------------------

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            st.metric(
                "Accuracy",
                f"{accuracy:.2f}%",
            )

        with c2:

            st.metric(
                "Precision",
                f"{precision:.2f}%",
            )

        with c3:

            st.metric(
                "Recall",
                f"{recall:.2f}%",
            )

        with c4:

            st.metric(
                "F1 Score",
                f"{f1:.2f}%",
            )

        # --------------------------------------------------
        # Performance chart
        # --------------------------------------------------

        performance_df = pd.DataFrame(
            {
                "Metric": [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1 Score",
                ],

                "Score": [
                    accuracy,
                    precision,
                    recall,
                    f1,
                ],
            }
        )

        st.subheader(
            "Model Performance"
        )

        create_bar_chart(
            performance_df,
            "Metric",
            "Score",
            "Decision Tree Model Performance",
            ylabel="Score (%)",
        )

        # --------------------------------------------------
        # Classification report
        # --------------------------------------------------

        report_path = (
            RESULTS_DIR
            / "classification_report.txt"
        )

        if report_path.exists():

            st.subheader(
                "Classification Report"
            )

            report = report_path.read_text(
                encoding="utf-8"
            )

            st.code(
                report,
                language="text",
            )

        # --------------------------------------------------
        # Decision rules
        # --------------------------------------------------

        rules_path = (
            RESULTS_DIR
            / "decision_rules.txt"
        )

        if rules_path.exists():

            with st.expander(
                "View Decision Tree Rules"
            ):

                st.code(
                    rules_path.read_text(
                        encoding="utf-8"
                    ),
                    language="text",
                )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "InternMatch AI • Smart Internship Recommendation System"
)