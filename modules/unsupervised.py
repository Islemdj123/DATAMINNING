from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pandas as pd

def run_clustering(df, features, algo="K-Means", n_clusters=3):
    X = df[features].copy()
    
    # 1. الترميز الآلي للأعمدة النصية (مثل Class_2)
    le = LabelEncoder()
    for col in X.select_dtypes(include=['object', 'category', 'string']).columns:
        X[col] = le.fit_transform(X[col].astype(str))
    
    # 2. القياس الآلي (Scaling) - ضروري جداً لحساب المسافات في الكلاسترينغ
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. اختيار الخوارزمية
    if algo == "K-Means":
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    elif algo == "Hierarchical Clustering":
        model = AgglomerativeClustering(n_clusters=n_clusters)
    elif algo == "DBSCAN":
        model = DBSCAN()
    
    clusters = model.fit_predict(X_scaled)
    
    # 4. PCA لتقليل الأبعاد من أجل العرض البياني
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)
    
    return clusters, components, model
