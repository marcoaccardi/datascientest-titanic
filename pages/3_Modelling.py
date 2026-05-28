import streamlit as st

from utils import get_score, load_data, preprocess, train_model

st.set_page_config(page_title="Modelling", page_icon="🤖")

df = load_data()
X_train, X_test, y_train, y_test = preprocess(df)

st.write("### Modelling")

choice = ["Random Forest", "SVC", "Logistic Regression"]
option = st.selectbox("Choice of the model", choice)
st.write("The chosen model is :", option)

with st.spinner(f"Training {option}..."):
    clf = train_model(option)

display = st.radio("What do you want to show ?", ("Accuracy", "Confusion matrix"))
result = get_score(clf, display, X_test, y_test)

if display == "Accuracy":
    st.metric(label="Test accuracy", value=f"{result:.4f}")
else:
    st.dataframe(result)
