import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
import numpy as np

def plot_correlation(df):
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        plt.title("Correlation Matrix Heatmap")
        st.pyplot(fig)
    else:
        st.warning("Aucune donnée numérique pour la corrélation.")

def plot_histogram(df, column):
    fig, ax = plt.subplots()
    sns.histplot(df[column], kde=True, ax=ax, color='skyblue')
    plt.title(f"Distribution de {column}")
    st.pyplot(fig)

def plot_boxplot(df, column):
    fig, ax = plt.subplots()
    sns.boxplot(y=df[column], ax=ax, color='lightgreen')
    plt.title(f"Boxplot de {column}")
    st.pyplot(fig)

def plot_scatter(df, x_col, y_col):
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x=x_col, y=y_col, ax=ax)
    plt.title(f"Relation entre {x_col} et {y_col}")
    st.pyplot(fig)
