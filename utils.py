import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix


@st.cache_data
def load_data():
    return pd.read_csv("train.csv")


@st.cache_data
def preprocess(df):
    df_m = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)
    y = df_m["Survived"]
    X_cat = df_m[["Pclass", "Sex", "Embarked"]].copy()
    X_num = df_m[["Age", "Fare", "SibSp", "Parch"]].copy()
    for col in X_cat.columns:
        X_cat[col] = X_cat[col].fillna(X_cat[col].mode()[0])
    for col in X_num.columns:
        X_num[col] = X_num[col].fillna(X_num[col].median())
    X_cat_scaled = pd.get_dummies(X_cat, columns=X_cat.columns)
    X = pd.concat([X_cat_scaled, X_num], axis=1)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=123
    )
    scaler = StandardScaler()
    X_train[X_num.columns] = scaler.fit_transform(X_train[X_num.columns])
    X_test[X_num.columns] = scaler.transform(X_test[X_num.columns])
    return X_train, X_test, y_train, y_test


@st.cache_resource
def train_model(name):
    df = load_data()
    X_train, _, y_train, _ = preprocess(df)
    if name == "Random Forest":
        clf = RandomForestClassifier(random_state=0)
    elif name == "SVC":
        clf = SVC()
    elif name == "Logistic Regression":
        clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    return clf


def get_score(clf, choice, X_test, y_test):
    if choice == "Accuracy":
        return clf.score(X_test, y_test)
    if choice == "Confusion matrix":
        return confusion_matrix(y_test, clf.predict(X_test))
