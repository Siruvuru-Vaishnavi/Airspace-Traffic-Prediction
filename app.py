import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AeroTrack | Airspace Intelligence",
    page_icon="✈️",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #081525;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #10243a;
}

h1, h2, h3 {
    color: #ffffff;
}

p, label {
    color: #cbd5e1;
}

.metric-card {
    background: #142a42;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #24425f;
    margin-bottom: 12px;
}

.metric-title {
    color: #9fb4cc;
    font-size: 14px;
}

.metric-value {
    color: white;
    font-size: 30px;
    font-weight: bold;
}

.metric-sub {
    color: #36d6a3;
    font-size: 12px;
}

.section {
    background: #10243a;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #24425f;
    margin-bottom: 20px;
}

div.stButton > button {
    background-color: #087ea4;
    color: white;
    border-radius: 8px;
    border: none;
    height: 45px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #0ba5d1;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# GENERATE SAMPLE AIRCRAFT DATA
# ==========================================

@st.cache_data
def generate_data():

    np.random.seed(42)

    n = 5000

    df = pd.DataFrame({

        "Aircraft_Count": np.random.randint(1, 50, n),

        "Hour": np.random.randint(0, 24, n),

        "Day": np.random.randint(1, 8, n),

        "Altitude": np.random.randint(5000, 40000, n),

        "Speed": np.random.randint(200, 550, n),

        "Weather": np.random.randint(0, 2, n),

        "Runway_Capacity": np.random.randint(10, 40, n)

    })

    score = (

        df["Aircraft_Count"] / df["Runway_Capacity"] * 60

        + np.where(
            (df["Hour"] >= 7) & (df["Hour"] <= 10), 15, 0
        )

        + np.where(
            (df["Hour"] >= 17) & (df["Hour"] <= 21), 20, 0
        )

        + df["Weather"] * 10

        + np.random.normal(0, 5, n)

    )

    df["Congestion"] = np.where(
        score < 75,
        "Low",
        np.where(score < 115, "Moderate", "High")
    )

    return df


df = generate_data()


# ==========================================
# TRAIN AI MODEL
# ==========================================

X = df.drop("Congestion", axis=1)

y = df["Congestion"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("# ✈️ AEROTRACK")

st.sidebar.caption("AIRSPACE INTELLIGENCE SYSTEM")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Congestion Prediction",
        "Traffic Analytics",
        "Aircraft Database",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success("AI Model: ACTIVE")

st.sidebar.caption("Machine Learning Engine: Random Forest")

st.sidebar.caption("Data: Simulated demonstration dataset")


# ==========================================
# HEADER
# ==========================================

st.markdown("""
# ✈️ AEROTRACK
### AI-BASED AIRSPACE TRAFFIC CONGESTION PREDICTION

Intelligent aviation traffic monitoring and congestion forecasting system.
""")

st.markdown("---")


# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.subheader("AIRSPACE MONITORING OVERVIEW")

    st.caption("Demonstration dashboard using simulated aircraft traffic data.")

    total = len(df)

    high = len(df[df["Congestion"] == "High"])

    moderate = len(df[df["Congestion"] == "Moderate"])

    low = len(df[df["Congestion"] == "Low"])

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("TOTAL RECORDS", total, "Aircraft traffic samples"),
        ("LOW CONGESTION", low, "Low traffic samples"),
        ("MODERATE", moderate, "Moderate traffic samples"),
        ("HIGH CONGESTION", high, "High traffic samples")
    ]

    for col, (title, value, subtitle) in zip(
        [c1, c2, c3, c4], metrics
    ):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">{title}</div>
                <div class="metric-value">{value:,}</div>
                <div class="metric-sub">{subtitle}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.markdown("### Congestion Distribution")

        counts = df["Congestion"].value_counts().reset_index()

        counts.columns = ["Congestion", "Count"]

        fig = px.pie(
            counts,
            names="Congestion",
            values="Count",
            hole=0.55,
            color="Congestion",
            color_discrete_map={
                "Low": "#36d6a3",
                "Moderate": "#f4b942",
                "High": "#ef5350"
            }
        )

        fig.update_layout(
            paper_bgcolor="#10243a",
            plot_bgcolor="#10243a",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown("### Hourly Aircraft Traffic")

        hourly = df.groupby("Hour")["Aircraft_Count"].mean().reset_index()

        fig = px.area(
            hourly,
            x="Hour",
            y="Aircraft_Count",
            markers=True
        )

        fig.update_traces(
            line_color="#22b8e6",
            fillcolor="rgba(34,184,230,0.2)"
        )

        fig.update_layout(
            paper_bgcolor="#10243a",
            plot_bgcolor="#10243a",
            font_color="white",
            xaxis_title="Hour of Day",
            yaxis_title="Average Aircraft Count"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Machine Learning Performance")

    m1, m2 = st.columns(2)

    m1.metric("Random Forest Accuracy", f"{accuracy*100:.2f}%")

    m2.metric("Training Samples", len(X_train))


# ==========================================
# CONGESTION PREDICTION PAGE
# ==========================================

elif page == "Congestion Prediction":

    st.subheader("AI CONGESTION FORECASTING")

    st.write(
        "Enter air traffic conditions to estimate the congestion category."
    )

    col1, col2 = st.columns(2)

    with col1:

        aircraft = st.slider(
            "Aircraft Count",
            1, 50, 20
        )

        hour = st.slider(
            "Time of Day",
            0, 23, 12
        )

        day = st.selectbox(
            "Day of Week",
            [1, 2, 3, 4, 5, 6, 7]
        )

        altitude = st.number_input(
            "Average Altitude (feet)",
            5000, 40000, 25000, step=1000
        )

    with col2:

        speed = st.number_input(
            "Average Speed (km/h)",
            200, 550, 400
        )

        weather = st.selectbox(
            "Weather Condition",
            ["Clear", "Adverse"]
        )

        capacity = st.slider(
            "Traffic Handling Capacity",
            10, 40, 25
        )

    weather_value = 0 if weather == "Clear" else 1

    if st.button("GENERATE AI PREDICTION"):

        input_df = pd.DataFrame({

            "Aircraft_Count": [aircraft],

            "Hour": [hour],

            "Day": [day],

            "Altitude": [altitude],

            "Speed": [speed],

            "Weather": [weather_value],

            "Runway_Capacity": [capacity]

        })

        result = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        st.markdown("---")

        st.markdown("### PREDICTION RESULT")

        if result == "Low":

            st.success("LOW CONGESTION - Normal traffic conditions predicted.")

        elif result == "Moderate":

            st.warning("MODERATE CONGESTION - Increased traffic activity predicted.")

        else:

            st.error("HIGH CONGESTION - Heavy traffic conditions predicted.")

        st.markdown("### Prediction Confidence")

        probability_df = pd.DataFrame({

            "Category": model.classes_,

            "Probability": probabilities * 100

        })

        fig = px.bar(
            probability_df,
            x="Category",
            y="Probability",
            color="Category",
            text_auto=".1f",
            color_discrete_map={
                "Low": "#36d6a3",
                "Moderate": "#f4b942",
                "High": "#ef5350"
            }
        )

        fig.update_layout(
            paper_bgcolor="#10243a",
            plot_bgcolor="#10243a",
            font_color="white",
            yaxis_title="Probability (%)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "These probabilities represent model classification scores, "
            "not verified real-world congestion probabilities."
        )


# ==========================================
# TRAFFIC ANALYTICS
# ==========================================

elif page == "Traffic Analytics":

    st.subheader("AIRSPACE TRAFFIC ANALYSIS")

    left, right = st.columns(2)

    with left:

        fig = px.scatter(
            df.sample(500, random_state=42),
            x="Altitude",
            y="Speed",
            color="Congestion",
            color_discrete_map={
                "Low": "#36d6a3",
                "Moderate": "#f4b942",
                "High": "#ef5350"
            },
            title="Altitude vs Aircraft Speed"
        )

        fig.update_layout(
            paper_bgcolor="#10243a",
            plot_bgcolor="#10243a",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        fig = px.box(
            df,
            x="Congestion",
            y="Aircraft_Count",
            color="Congestion",
            title="Aircraft Density by Congestion"
        )

        fig.update_layout(
            paper_bgcolor="#10243a",
            plot_bgcolor="#10243a",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Hourly Traffic Pattern")

    hourly = df.groupby("Hour")["Aircraft_Count"].mean().reset_index()

    fig = px.line(
        hourly,
        x="Hour",
        y="Aircraft_Count",
        markers=True
    )

    fig.update_layout(
        paper_bgcolor="#10243a",
        plot_bgcolor="#10243a",
        font_color="white"
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# AIRCRAFT DATABASE
# ==========================================

elif page == "Aircraft Database":

    st.subheader("AIRCRAFT TRAFFIC DATABASE")

    st.write("Sample aircraft traffic records generated for demonstration.")

    st.dataframe(
        df.head(200),
        use_container_width=True,
        height=450
    )

    st.download_button(
        "DOWNLOAD AIRCRAFT DATA",
        df.to_csv(index=False),
        "aircraft_traffic.csv",
        "text/csv"
    )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.subheader("PROJECT INFORMATION")

    st.markdown("""
    ### AI-Based Airspace Traffic Congestion Prediction

    **Objective**

    To develop a machine learning system that classifies
    airspace traffic congestion using aircraft traffic parameters.

    **Machine Learning Algorithm**

    Random Forest Classifier.

    **Input Parameters**

    - Aircraft count
    - Time of day
    - Day of week
    - Aircraft altitude
    - Aircraft speed
    - Weather condition
    - Traffic handling capacity

    **Output**

    - Low congestion
    - Moderate congestion
    - High congestion

    **Technology Stack**

    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Plotly

    **Data Limitation**

    This demonstration uses synthetically generated data.
    Real-world validation requires historical aircraft trajectories,
    airspace sector capacities and actual traffic-flow information.
    """)


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    "<center style='color:#8298b2;'>"
    "AEROTRACK | AI-BASED AIRSPACE INTELLIGENCE SYSTEM"
    "<br>Academic Aerospace Engineering Project"
    "</center>",
    unsafe_allow_html=True
)