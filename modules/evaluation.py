from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score, silhouette_score
)
import streamlit as st
import pandas as pd

import numpy as np

def evaluate_classification(y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    return acc, pd.DataFrame(report).transpose(), cm

def evaluate_regression(y_test, y_pred):
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    return rmse, r2

def evaluate_clustering(df, features, clusters):
    X = df[features]
    try:
        # Silhouette score requires at least 2 clusters and not all points in one
        if len(set(clusters)) > 1:
            score = silhouette_score(X, clusters)
            return score
        return "N/A (1 Cluster)"
    except Exception as e:
        return f"Error: {str(e)}"
