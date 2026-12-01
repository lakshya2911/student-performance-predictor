 import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Page configuration (must be the first Streamlit command)
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
)

FEATURE_COLS = ["Hours", "Attendance", "Previous Marks", "Assignments"]
TARGET_COL = "Final Marks"

PRESETS = {
    "Custom": None,
    "Top Performer": {"hours": 8.5, "attendance": 95.0, "previous": 88.0, "assignments": 92.0},
    "Average Student": {"hours": 5.0, "attendance": 75.0, "previous": 65.0, "assignments": 70.0},
    "Needs Support": {"hours": 2.0, "attendance": 55.0, "previous": 45.0, "assignments": 50.0},
}

# 2. Custom CSS for cards, hero banner, and badges
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero-box h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .hero-box p {
        margin: 0.4rem 0 0 0;
        opacity: 0.9;
        font-size: 1rem;
    }
    .result-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .score-value {
        font-size: 3rem;
        font-weight: 800;
        color: #1e293b;
        line-height: 1.1;
    }
    .grade-pill {
        display: inline-block;
        padding: 0.25rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred_test = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, y_pred_test),
        "mae": mean_absolute_error(y_test, y_pred_test),
        "test_df": pd.DataFrame(
            {"Actual Marks": y_test.values, "Predicted Marks": y_pred_test}
        ),
    }
    return model, metrics


def get_grade_info(score: float):
    if score >= 90:
        return "Grade A+ (Outstanding)", "#dcfce7", "#166534"
    if score >= 80:
        return "Grade A (Excellent)", "#dbeafe", "#1e40af"
    if score >= 70:
        return "Grade B (Good)", "#e0f2fe", "#075985"
    if score >= 60:
        return "Grade C (Average)", "#fef9c3", "#854d0e"
    if score >= 50:
        return "Grade D (Pass)", "#ffedd5", "#9a3412"
    return "Needs Improvement", "#fee2e2", "#991b1b"


def apply_preset():
    preset_name = st.session_state["preset_choice"]
    values = PRESETS.get(preset_name)
    if values:
        st.session_state["hours"] = values["hours"]
        st.session_state["attendance"] = values["attendance"]
        st.session_state["previous"] = values["previous"]
        st.session_state["assignments"] = values["assignments"]


# Initialize slider defaults in session state
for key, default in [("hours", 5.0), ("attendance", 75.0), ("previous", 65.0), ("assignments", 70.0)]:
    if key not in st.session_state:
        st.session_state[key] = default

# Load data & model
df = load_data("student_data.csv")
model, metrics = train_model(df)

# --- Sidebar ---
with st.sidebar:
    st.header("Quick Settings")
    st.selectbox(
        "Load a Student Profile",
        options=list(PRESETS.keys()),
        key="preset_choice",
        on_change=apply_preset,
    )

    if st.button("Reset to Defaults", use_container_width=True):
        st.session_state["hours"] = 5.0
        st.session_state["attendance"] = 75.0
        st.session_state["previous"] = 65.0
        st.session_state["assignments"] = 70.0
        st.rerun()

    st.divider()
    st.subheader("Model Overview")
    st.metric("Test R² Score", f"{metrics['r2']:.2%}")
    st.metric("Mean Absolute Error", f"± {metrics['mae']:.2f} marks")
    st.caption(f"Trained on {len(df)} student records.")

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-box">
        <h1>🎓 Student Performance Predictor</h1>
        <p>Adjust the sliders below to see live final mark predictions, feature impacts, and what-if simulations.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Main Two-Column Section ---
col_inputs, col_results = st.columns([1.2, 1], gap="large")

with col_inputs:
    st.subheader("Student Details")
    hours = st.slider(
        "Daily Study Hours",
        min_value=0.0,
        max_value=24.0,
        step=0.5,
        key="hours",
        help="Average number of hours spent studying per day.",
    )
    attendance = st.slider(
        "Attendance (%)",
        min_value=0.0,
        max_value=100.0,
        step=1.0,
        key="attendance",
    )
    previous_marks = st.slider(
        "Previous Marks",
        min_value=0.0,
        max_value=100.0,
        step=1.0,
        key="previous",
    )
    assignments = st.slider(
        "Assignment Marks",
        min_value=0.0,
        max_value=100.0,
        step=1.0,
        key="assignments",
    )

# Predict using a DataFrame with matching feature names
input_df = pd.DataFrame(
    [[hours, attendance, previous_marks, assignments]],
    columns=FEATURE_COLS,
)
raw_pred = float(model.predict(input_df)[0])
clamped_pred = max(0.0, min(100.0, raw_pred))
grade_label, bg_color, text_color = get_grade_info(clamped_pred)
delta_from_prev = clamped_pred - previous_marks

with col_results:
    st.subheader("Prediction Result")
    st.markdown(
        f"""
        <div class="result-card">
            <div style="color:#64748b; font-size:0.9rem; font-weight:600; text-transform:uppercase;">
                Predicted Final Marks
            </div>
            <div class="score-value">{clamped_pred:.1f} <span style="font-size:1.2rem; color:#64748b;">/ 100</span></div>
            <span class="grade-pill" style="background:{bg_color}; color:{text_color};">
                {grade_label}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(int(round(clamped_pred)))

    m1, m2 = st.columns(2)
    m1.metric("Change vs. Previous", f"{clamped_pred:.1f}", f"{delta_from_prev:+.1f} marks")
    m2.metric("Raw Model Output", f"{raw_pred:.2f}")

    # Actionable suggestion based on potential gain
    max_values = {"Hours": 12.0, "Attendance": 100.0, "Previous Marks": 100.0, "Assignments": 100.0}
    current_values = {
        "Hours": hours,
        "Attendance": attendance,
        "Previous Marks": previous_marks,
        "Assignments": assignments,
    }
    actionable = ["Hours", "Attendance", "Assignments"]
    potential_gains = {
        col: max(0.0, (max_values[col] - current_values[col]) * coef)
        for col, coef in zip(FEATURE_COLS, model.coef_)
        if col in actionable
    }
    best_lever = max(potential_gains, key=potential_gains.get)
    if potential_gains[best_lever] > 0.5:
        st.info(f"**Tip:** Improving **{best_lever}** offers the highest potential score boost right now.")

# --- Interactive Analytics Tabs ---
st.divider()
tab1, tab2 = st.tabs(["📊 What-If & Feature Impact", "📈 Dataset & Model Insights"])

with tab1:
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown("**Feature Contributions to Current Prediction**")
        contributions = pd.DataFrame(
            {
                "Feature": FEATURE_COLS,
                "Contribution (Marks)": [
                    val * coef for val, coef in zip(input_df.iloc[0], model.coef_)
                ],
            }
        ).set_index("Feature")
        st.bar_chart(contributions)
        st.caption(f"Model base intercept: {model.intercept_:.2f} marks")

    with c2:
        st.markdown("**What-If: Impact of Study Hours**")
        hour_range = [float(h) for h in range(0, 15)]
        sim_df = pd.DataFrame(
            {
                "Hours": hour_range,
                "Attendance": [attendance] * len(hour_range),
                "Previous Marks": [previous_marks] * len(hour_range),
                "Assignments": [assignments] * len(hour_range),
            }
        )
        sim_preds = [max(0.0, min(100.0, p)) for p in model.predict(sim_df)]
        curve_df = pd.DataFrame(
            {"Study Hours": hour_range, "Predicted Final Marks": sim_preds}
        ).set_index("Study Hours")
        st.line_chart(curve_df)
        st.caption("Keeps attendance, previous marks, and assignments fixed at your current slider values.")

with tab2:
    c1, c2 = st.columns([1.2, 1], gap="large")

    with c1:
        st.markdown("**Actual vs. Predicted (Test Set)**")
        st.scatter_chart(metrics["test_df"], x="Actual Marks", y="Predicted Marks")

    with c2:
        st.markdown("**Learned Feature Weights**")
        weights_df = pd.DataFrame(
            {
                "Feature": FEATURE_COLS,
                "Weight per Unit": [round(c, 3) for c in model.coef_],
            }
        )
        st.dataframe(weights_df, use_container_width=True, hide_index=True)

    with st.expander("Preview Training Dataset (`student_data.csv`)"):
        st.dataframe(df, use_container_width=True)
