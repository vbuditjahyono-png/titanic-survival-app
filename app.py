
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Titanic Survival App",
    page_icon="🚢",
    layout="wide"
)

st.title("Titanic Survival App")
st.write("Explore the Titanic dataset and predict passenger survival.")

@st.cache_data
def load_data():
    df = pd.read_csv("data/train.csv")
    return df

df = load_data()

st.subheader("Titanic Dataset")
st.dataframe(df)

total_passengers = len(df)
survival_rate = df["Survived"].mean() * 100
missing_values = df.isnull().sum().sum()

col1, col2, col3 = st.columns(3)

col1.metric("Total Passengers", total_passengers)
col2.metric("Survival Rate", f"{survival_rate:.2f}%")
col3.metric("Missing Values", missing_values)

st.subheader("Survival Analysis")

tab1, tab2 = st.tabs(["Survival by Gender", "Survival by Class"])

with tab1:
    st.markdown("### Survival by Gender")
    st.write("WHY: To understand whether gender affected survival.")
    
    gender_survival = df.groupby(
        ["Sex", "Survived"]
    ).size().reset_index(name="Count")

    gender_survival["Survival Status"] = gender_survival["Survived"].map({
    0: "Did not survive",
    1: "Survived"
})

    fig1 = px.bar(
        gender_survival,
        x="Sex",
        y="Count",
        color="Survival Status",
        barmode="group",
        title="Survival Count by Gender",
        labels={
            "Sex": "Gender",
            "Count": "Number of Passengers",
            "Survived": "Survival Status"
        }
    )

    st.plotly_chart(fig1, use_container_width=True)
    st.write("WHAT: The chart compares the number of survivors and non-survivors by gender.")
    st.write("SO WHAT: This helps us identify differences in survival between male and female passengers.")

with tab2:
    st.markdown("### Survival by Passenger Class")
    st.write("WHY: To understand whether passenger class affected survival.")

    class_survival = df.groupby(
        ["Pclass", "Survived"]
    ).size().reset_index(name="Count")

    class_survival["Survival Status"] = class_survival["Survived"].map({
    0: "Did not survive",
    1: "Survived"
})

    fig2 = px.bar(
        class_survival,
        x="Pclass",
        y="Count",
        color="Survival Status",
        barmode="group",
        title="Survival Count by Passenger Class",
        labels={
            "Pclass": "Passenger Class",
            "Count": "Number of Passengers",
            "Survived": "Survival Status"
        }
    )

    st.plotly_chart(fig2, use_container_width=True)
    st.write("WHAT: The chart compares survival counts across passenger classes.")
    st.write("SO WHAT: This helps us understand how passenger class relates to survival.")

st.subheader("Predict Passenger Survival")
st.write("Enter passenger details to predict whether they would survive the Titanic disaster.")

with st.form("prediction_form"):
    st.markdown("### Passenger Information")

    pclass = st.selectbox(
        "Passenger Class",
        ["Select...", 1, 2, 3]
    )

    sex = st.selectbox(
        "Gender",
        ["Select...", "male", "female"]
    )

    age = st.text_input("Age (years)")
    sibsp = st.text_input("Number of Siblings/Spouses Aboard")
    parch = st.text_input("Number of Parents/Children Aboard")
    fare = st.text_input("Ticket Fare")

    embarked = st.selectbox(
        "Port of Embarkation",
        ["Select...", "C", "Q", "S"]
    )

    submitted = st.form_submit_button("Predict Survival")

if submitted:
    if (
        pclass == "Select..."
        or sex == "Select..."
        or embarked == "Select..."
        or not age.strip()
        or not sibsp.strip()
        or not parch.strip()
        or not fare.strip()
    ):
        st.error("Please fill in all fields.")

    else:
        try:
            passenger_data = pd.DataFrame({
                "Pclass": [int(pclass)],
                "Sex": [sex],
                "Age": [float(age)],
                "SibSp": [int(sibsp)],
                "Parch": [int(parch)],
                "Fare": [float(fare)],
                "Embarked": [embarked]
            })

            passenger_data = pd.get_dummies(passenger_data)

            artifact = joblib.load("models/titanic.joblib")
            model = artifact["model"]
            model_columns = artifact["columns"]

            passenger_data = passenger_data.reindex(
                columns=model_columns,
                fill_value=0
            )

            prediction = model.predict(passenger_data)

            if prediction[0] == 1:
                st.success("Survived")
            else:
                st.success("Did not survive")

        except ValueError:
            st.error("Please enter valid numerical values.")