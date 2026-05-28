import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils import load_data

st.set_page_config(page_title="DataVizualization", page_icon="📊")

df = load_data()

st.write("### DataVizualization")

fig = plt.figure()
sns.countplot(x="Survived", data=df)
plt.title("Distribution of the target variable")
st.pyplot(fig)

fig = plt.figure()
sns.countplot(x="Sex", data=df)
plt.title("Distribution of the passengers gender")
st.pyplot(fig)

fig = plt.figure()
sns.countplot(x="Pclass", data=df)
plt.title("Distribution of the passengers class")
st.pyplot(fig)

fig = sns.displot(x="Age", data=df)
plt.title("Distribution of the passengers age")
st.pyplot(fig)

fig = plt.figure()
sns.countplot(x="Survived", hue="Sex", data=df)
plt.title("Survival by gender")
st.pyplot(fig)

fig = sns.catplot(x="Pclass", y="Survived", data=df, kind="point")
plt.title("Survival by class")
st.pyplot(fig)

fig = sns.lmplot(x="Age", y="Survived", hue="Pclass", data=df)
plt.title("Survival by age and class")
st.pyplot(fig)

fig, ax = plt.subplots()
sns.heatmap(
    df.select_dtypes(include=[np.number]).corr(),
    ax=ax,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
)
plt.title("Correlation matrix")
st.write(fig)
