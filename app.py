import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Smart Attendance Analyzer",
    page_icon="🎓",
    layout="wide"
)

# =========================================================
# FLASH UI CSS
# =========================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(120deg, #EEF2FF, #F9FAFB);
}
.glass {
    background: rgba(255,255,255,0.78);
    backdrop-filter: blur(12px);
    border-radius: 20px;
    padding: 24px;
    box-shadow: 0 20px 45px rgba(0,0,0,0.08);
    margin-bottom: 18px;
}
.glass:hover {
    transform: translateY(-4px);
    transition: 0.3s ease;
}
.gradient-text {
    background: linear-gradient(90deg,#4F46E5,#6366F1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================
model = pickle.load(open("model.pkl", "rb"))

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def risk_label(score):
    if score >= 70:
        return "High Risk"
    elif score >= 40:
        return "Medium Risk"
    else:
        return "Low Risk"

def risk_badge(val):
    if val == "High Risk":
        return "background-color:#FEE2E2;color:#991B1B;font-weight:600;"
    elif val == "Medium Risk":
        return "background-color:#FEF3C7;color:#92400E;font-weight:600;"
    else:
        return "background-color:#DCFCE7;color:#166534;font-weight:600;"

def generate_suggestions(row):
    actions = []
    if row['Attendance'] < 75:
        actions.append("Improve attendance")
    if row['Internal_Marks'] < 50:
        actions.append("Provide academic mentoring")
    if row['Risk_Level'] == "High Risk":
        actions.append("Immediate counselor intervention")
    if row['Risk_Level'] == "Medium Risk":
        actions.append("Monitor progress with periodic reviews")
    return " | ".join(actions) if actions else "No action required"

# =========================================================
# HERO HEADER
# =========================================================
st.markdown("""
<div class="glass" style="text-align:center;">
    <h1 class="gradient-text">🎓 Smart Attendance & Performance Analyzer</h1>
    <p style="font-size:18px;color:#374151;">
        AI-powered insights to identify at-risk students early
    </p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("📌 Smart Analyzer")
mode = st.sidebar.radio(
    "Select Input Mode",
    ("Manual Student Input", "Upload CSV File")
)
st.sidebar.success("🚀 Live Analytics Dashboard")

# Sample CSV
sample_df = pd.DataFrame({
    "Student_ID": ["STU001"],
    "Student_Name": ["Sample Name"],
    "Department": ["CSE"],
    "Attendance": [75],
    "Internal_Marks": [60]
})

st.sidebar.download_button(
    "📥 Download Sample CSV",
    sample_df.to_csv(index=False),
    "sample_student_data.csv",
    "text/csv"
)

# =========================================================
# MANUAL INPUT MODE
# =========================================================
if mode == "Manual Student Input":

    st.subheader("🧑‍🎓 Student Details")
    c1, c2 = st.columns(2)

    with c1:
        student_id = st.text_input("Student ID")
        student_name = st.text_input("Student Name")
        department = st.selectbox(
            "Department",
            ["CSE","IT","ECE","EEE","MECH","CIVIL","AIML"]
        )

    with c2:
        attendance = st.slider("Attendance (%)", 0, 100, 75)
        internal_marks = st.slider("Internal Marks", 0, 100, 60)

    if st.button("⚡ Analyze Performance"):
        if not student_id or not student_name:
            st.warning("⚠️ Please enter Student ID and Name.")
        else:
            prob = model.predict_proba([[attendance, internal_marks]])[0][1]
            risk_score = round((1 - prob) * 100, 1)
            risk_level = risk_label(risk_score)

            st.markdown("<div class='glass'>", unsafe_allow_html=True)
            st.subheader(f"{student_name} ({student_id}) — {department}")
            st.write(f"**Risk Level:** {risk_level}")
            st.metric("📊 Risk Score", risk_score)
            st.info(generate_suggestions({
                "Attendance": attendance,
                "Internal_Marks": internal_marks,
                "Risk_Level": risk_level
            }))
            st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# CSV UPLOAD MODE
# =========================================================
else:
    uploaded_file = st.sidebar.file_uploader("📂 Upload Student CSV File", type="csv")

    if uploaded_file:
        try:
            with st.spinner("🔄 Analyzing student performance..."):
                df = pd.read_csv(uploaded_file)

                required_cols = {
                    'Student_ID','Student_Name','Department',
                    'Attendance','Internal_Marks'
                }
                if not required_cols.issubset(df.columns):
                    st.error("❌ Missing required columns in CSV")
                    st.stop()

                probs = model.predict_proba(df[['Attendance','Internal_Marks']])[:,1]
                df['Risk_Score'] = ((1 - probs) * 100).round(1)
                df['Risk_Level'] = df['Risk_Score'].apply(risk_label)
                df['Suggestions'] = df.apply(generate_suggestions, axis=1)

            st.success("✅ Analysis completed successfully!")

            # ---------------- KPIs ----------------
            total = len(df)
            at_risk = len(df[df['Risk_Level'].isin(["High Risk","Medium Risk"])])
            low_risk = total - at_risk

            k1, k2, k3 = st.columns(3)
            k1.metric("🎓 Total Students", total)
            k2.metric("⚠️ Need Attention", at_risk)
            k3.metric("✅ Low Risk", low_risk)

            # ---------------- FILTER ----------------
            st.markdown("### 🎯 Filter by Department")
            dept_list = ["All"] + sorted(df['Department'].unique())
            selected_dept = st.selectbox("Department", dept_list)

            if selected_dept != "All":
                df = df[df['Department'] == selected_dept]

            # ---------------- SEARCH ----------------
            st.markdown("### 🔍 Search Student")
            search_query = st.text_input(
                "Search by Student ID or Name",
                placeholder="e.g., STU002 or Manoj"
            )

            if search_query:
                df = df[
                    df['Student_ID'].str.contains(search_query, case=False, na=False) |
                    df['Student_Name'].str.contains(search_query, case=False, na=False)
                ]

            # ---------------- TABS ----------------
            tab1, tab2, tab3 = st.tabs(["📊 Overview", "📈 Analytics", "📄 Report"])

            with tab1:
                st.markdown(f"""
                <div class="glass">
                📌 <b>Insight:</b> {at_risk} students require academic attention.
                </div>
                """, unsafe_allow_html=True)

            with tab2:
                st.subheader("📊 Risk Distribution")
                risk_counts = df['Risk_Level'].value_counts()

                fig, ax = plt.subplots(figsize=(6,4))
                ax.bar(risk_counts.index, risk_counts.values)
                ax.set_ylabel("Number of Students")
                ax.set_title("Student Risk Overview")
                ax.grid(axis='y', linestyle='--', alpha=0.3)
                st.pyplot(fig)

            with tab3:
                st.subheader("📋 Student Performance Report")
                st.dataframe(
                    df[['Student_ID','Student_Name','Department',
                        'Attendance','Internal_Marks',
                        'Risk_Score','Risk_Level','Suggestions']]
                    .style.applymap(risk_badge, subset=['Risk_Level']),
                    use_container_width=True
                )

                st.download_button(
                    "⬇️ Download Full Report",
                    df.to_csv(index=False),
                    "student_performance_report.csv",
                    "text/csv"
                )

        except Exception:
            st.error("❌ Unable to process the uploaded file.")
            st.info(
                "Possible reasons:\n"
                "• Incorrect CSV format\n"
                "• Non-numeric values\n"
                "• Missing columns\n\n"
                "Please verify and try again."
            )

    else:
        st.info("👈 Upload a CSV file to start analysis.")
