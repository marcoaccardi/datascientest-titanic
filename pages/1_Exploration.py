import streamlit as st

from utils import load_data

st.set_page_config(page_title="Exploration", page_icon="🔎")

df = load_data()

st.write("### Presentation of data")
st.dataframe(df.head(10))
st.write(df.shape)
st.dataframe(df.describe())

if st.checkbox("Show NA"):
    st.dataframe(df.isna().sum())
