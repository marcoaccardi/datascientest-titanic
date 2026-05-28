import streamlit as st

st.set_page_config(
    page_title="Titanic — Binary Classification",
    page_icon="🚢",
    layout="wide",
)

st.title("Titanic : binary classification project")

st.markdown(
    """
    Welcome to the Titanic survival prediction project.

    Use the **sidebar** to navigate between project stages:

    - **Exploration** — dataset overview, shape, stats, missing values
    - **DataVizualization** — descriptive plots and correlations
    - **Modelling** — train and compare classifiers interactively

    ---
    **Stack**: Streamlit, pandas, scikit-learn, matplotlib, seaborn.
    Data: Titanic `train.csv` (Kaggle schema, datasciencedojo mirror).
    """
)
