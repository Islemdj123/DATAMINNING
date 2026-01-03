import streamlit as st
import pandas as pd
import numpy as np
from modules.data_loader import load_data
from modules.preprocessing import Preprocessor
from modules.visualization import plot_correlation, plot_histogram, plot_boxplot, plot_scatter
from modules.supervised import train_supervised_model
from modules.unsupervised import run_clustering
from modules.evaluation import evaluate_classification, evaluate_regression, evaluate_clustering
import plotly.express as px

# Configuration de la page
st.set_page_config(page_title="AI Data Mining Studio", layout="wide", page_icon="🧠")

# Custom CSS for an Ultra-Modern UI
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Gradient Background */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #f8fafc !important;
        border-right: 1px solid #e2e8f0;
    }

    /* Main Title Styling */
    h1 {
        color: #1e3a8a !important;
        font-size: 2.5rem !important;
        font-weight: 800 !important;
        text-align: center;
        margin-bottom: 30px !important;
    }

    /* Animated Buttons */
    div.stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%);
        color: white !important;
        border-radius: 12px;
        padding: 12px 0px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        border: none;
        transition: 0.4s;
    }

    div.stButton > button:hover {
        transform: scale(1.02);
        box-shadow: 0 10px 20px rgba(59, 130, 246, 0.3);
    }

    /* Metrics Styling */
    div[data-testid="metric-container"] {
        background: #ffffff;
        border-left: 5px solid #3b82f6;
        border-radius: 12px;
        padding: 15px !important;
        transition: 0.3s;
    }
    
    div[data-testid="metric-container"]:hover {
        transform: translateY(-5px);
    }

    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

def main():
    # Sidebar Enhancement with better icons
    with st.sidebar:
        st.markdown("<h1 style='text-align: center; font-size: 1.5rem !important;'>🧠 AI STUDIO</h1>", unsafe_allow_html=True)
        st.image("https://img.icons8.com/fluency/96/brain--v1.png", width=100)
        st.markdown("<p style='text-align: center; color: #64748b;'>No-Code Data Mining Platform</p>", unsafe_allow_html=True)
        st.markdown("---")
        
        page = st.selectbox("📂 NAVIGATION", 
            ["📥 1. Data Ingestion", "📊 2. EDA Analysis", "⚙️ 3. Preprocessing", "🤖 4. AI Modeling", "📈 5. Evaluation"])
        
        st.markdown("---")
        st.success("Status: Operationnel")
        st.info("Master 2 IA - Univ. 2024")

    if "raw_data" not in st.session_state:
        st.session_state.raw_data = None
    if "processed_data" not in st.session_state:
        st.session_state.processed_data = None

    # --- Page 1: Data Ingestion ---
    if "1. Data Ingestion" in page:
        st.header("📂 Data Ingestion")
        file = st.file_uploader("Upload Dataset", type=['csv', 'xlsx'])
        if file:
            df = load_data(file)
            st.session_state.raw_data = df
            st.session_state.processed_data = df.copy()
            st.success("Data Loaded!")
            st.dataframe(df.head())

    # --- Page 2: EDA ---
    elif "2. EDA" in page:
        st.header("📊 Exploratory Data Analysis")
        if st.session_state.raw_data is not None:
            df = st.session_state.raw_data
            
            tab1, tab2, tab3 = st.tabs(["📋 Infos & Stats", "🔗 Correlations", "🎨 Visualizations"])
            
            with tab1:
                st.subheader("Data Information")
                col_info = pd.DataFrame({
                    "Type": df.dtypes,
                    "Non-Null Count": df.notnull().sum(),
                    "Null Count": df.isnull().sum(),
                    "Unique Values": df.nunique()
                })
                st.dataframe(col_info, use_container_width=True)
                
                st.subheader("Descriptive Statistics")
                st.dataframe(df.describe(), use_container_width=True)

            with tab2:
                st.subheader("Correlation Heatmap")
                plot_correlation(df)

            with tab3:
                st.subheader("Interactive Plots")
                cols = df.columns.tolist()
                num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                
                viz_choice = st.selectbox("Select Visualization", ["Histogram", "Boxplot", "Scatter Plot"])
                
                if viz_choice == "Histogram":
                    target_col = st.selectbox("Select Column", cols)
                    plot_histogram(df, target_col)
                elif viz_choice == "Boxplot":
                    target_col = st.selectbox("Select Column", num_cols)
                    plot_boxplot(df, target_col)
                elif viz_choice == "Scatter Plot":
                    col_x = st.selectbox("X Axis", num_cols)
                    col_y = st.selectbox("Y Axis", num_cols)
                    plot_scatter(df, col_x, col_y)
        else:
            st.warning("Please upload data first.")

    # --- Page 3: Preprocessing ---
    elif "3. Preprocessing" in page:
        st.header("⚙️ Data Preprocessing & Cleaning")
        if st.session_state.raw_data is not None:
            df = st.session_state.raw_data.copy()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Data Cleaning")
                do_drop_na = st.checkbox("Drop rows with missing values")
                impute_strategy = st.selectbox("Impute missing values strategy", ["None", "mean", "median", "most_frequent"])
                do_drop_duplicates = st.checkbox("Remove duplicate rows")
                
            with col2:
                st.subheader("Feature Engineering")
                target_col = st.selectbox("Select Target Column (Optional)", [None] + df.columns.tolist())
                encode_cat = st.checkbox("Auto-Encode Categorical Variables", value=True)
                
                st.markdown("---")
                st.write("**Discrétisation (Binning)**")
                col_to_bin = st.selectbox("Convertir un chiffre en catégories (pour Classification)", [None] + df.select_dtypes(include=np.number).columns.tolist())
                bins = st.slider("Nombre de catégories (Bins)", 2, 5, 3)

            if st.button("Apply Cleaning & Preprocessing"):
                prep = Preprocessor(df)
                
                if do_drop_na:
                    df = prep.handle_missing_values(strategy="drop")
                elif impute_strategy != "None":
                    df = prep.handle_missing_values(strategy=impute_strategy)
                
                if do_drop_duplicates:
                    df = prep.drop_duplicates()
                
                # Discretization for classification targets
                if col_to_bin:
                    df = prep.discretize_column(col_to_bin, n_bins=bins)
                    st.info(f"Column {col_to_bin} transformed into {bins} classes.")

                if encode_cat:
                    df = prep.encode_categorical()
                
                st.session_state.processed_data = df
                st.session_state.target_column = target_col
                
                st.success("Data Processing Complete!")
                st.dataframe(df.head())
                st.write(f"New Dimensions: {df.shape}")
        else:
            st.warning("Upload data first.")

    # --- Page 4: Modeling ---
    elif "4. AI Modeling" in page:
        st.header("🤖 Machine Learning Models")
        if st.session_state.processed_data is not None:
            df = st.session_state.processed_data
            mode = st.radio("Learning Type", ["Supervised", "Unsupervised"])
            
            if mode == "Supervised":
                st.subheader("Apprentissage Supervisé")
                
                col1, col2 = st.columns(2)
                with col1:
                    task = st.selectbox("Type de tâche", ["Classification", "Regression"])
                    
                    # Algorithm Selection based on professor's strict classification
                    if task == "Classification":
                        algo = st.selectbox("Algorithme", 
                                           ["KNN", "SVM", "Arbre de Décision", "Random Forest"],
                                           key="cls_algo")
                    else:
                        algo = st.selectbox("Algorithme", 
                                           ["Régression Linéaire", "SVR"],
                                           key="reg_algo")
                
                with col2:
                    test_size = st.slider("Taille du test (Test Split %)", 10, 50, 20) / 100
                    
                    # Use pre-selected target if available
                    default_target = st.session_state.get("target_column", None)
                    if default_target not in df.columns:
                        default_target = None
                    
                    target = st.selectbox("Variable Cible (Y)", df.columns, 
                                         index=df.columns.get_loc(default_target) if default_target else 0)
                
                features = st.multiselect("Variables Explicatives (X)", [c for c in df.columns if c != target], 
                                         default=[c for c in df.columns if c != target])
                
                if st.button("Lancer l'entraînement"):
                    with st.spinner('Entraînement en cours...'):
                        model, xt, yt, yp = train_supervised_model(df, target, features, task, algo, test_size=test_size)
                        st.session_state.results = {"yt": yt, "yp": yp, "task": task, "model": model, "X_test": xt, "algo": algo}
                        st.success(f"Modèle {algo} entraîné avec succès !")
            
            else: # Unsupervised
                st.subheader("Apprentissage Non-Supervisé (Clustering)")
                
                col1, col2 = st.columns(2)
                with col1:
                    algo = st.selectbox("Algorithme de Clustering", ["K-Means", "Hierarchical Clustering", "DBSCAN"])
                    features = st.multiselect("Variables pour le Clustering", df.columns.tolist(), default=df.columns.tolist())
                
                with col2:
                    if algo != "DBSCAN":
                        k = st.slider("Nombre de clusters (K)", 2, 10, 3)
                    else:
                        st.info("DBSCAN détermine le nombre de clusters automatiquement.")
                        k = None
                
                if st.button("Lancer le Clustering"):
                    with st.spinner('Calcul des clusters...'):
                        clusters, components, model = run_clustering(df, features, algo=algo, n_clusters=k)
                        st.session_state.cluster_results = {
                            "clusters": clusters, 
                            "components": components, 
                            "features": features,
                            "algo": algo
                        }
                        st.success(f"Clustering {algo} terminé !")
                        
                        # Display preview of data with clusters
                        df_clustered = df.copy()
                        df_clustered['Cluster'] = clusters
                        st.dataframe(df_clustered.head())
        else:
            st.warning("Preprocess data first.")

    # --- Page 5: Evaluation ---
    elif "5. Evaluation" in page:
        st.header("📈 Évaluation des Modèles")
        
        # Supervised Evaluation
        if "results" in st.session_state:
            res = st.session_state.results
            st.subheader(f"Résultats de l'apprentissage Supervisé ({res['algo']})")
            
            if res["task"] == "Classification":
                acc, report, cm = evaluate_classification(res["yt"], res["yp"])
                
                # Metrics
                st.metric("Précision (Accuracy)", f"{acc:.2%}")
                
                # Report & Confusion Matrix
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Rapport de Classification**")
                    st.dataframe(report.style.format("{:.2f}"))
                with col2:
                    st.write("**Matrice de Confusion**")
                    import seaborn as sns
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots()
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                    plt.xlabel("Prédit")
                    plt.ylabel("Réel")
                    st.pyplot(fig)
            
            else: # Regression
                rmse, r2 = evaluate_regression(res["yt"], res["yp"])
                
                col1, col2 = st.columns(2)
                col1.metric("RMSE (Erreur quadratique moyenne)", f"{rmse:.4f}")
                col2.metric("Score R²", f"{r2:.4f}")
                
                st.subheader("Graphique de Prédiction")
                fig_reg = px.scatter(x=res["yt"], y=res["yp"], labels={'x': 'Valeurs Réelles', 'y': 'Prédictions'},
                                     title="Réel vs Prédit")
                fig_reg.add_shape(type="line", x0=res["yt"].min(), y0=res["yt"].min(), x1=res["yt"].max(), y1=res["yt"].max(), 
                                  line=dict(color="Red", dash="dash"))
                st.plotly_chart(fig_reg)
        
        # Unsupervised Evaluation
        if "cluster_results" in st.session_state:
            st.markdown("---")
            cres = st.session_state.cluster_results
            st.subheader(f"Analyse du Clustering ({cres['algo']})")
            
            # Silhouette Score
            score = evaluate_clustering(st.session_state.processed_data, cres["features"], cres["clusters"])
            if isinstance(score, float):
                st.metric("Score de Silhouette", f"{score:.4f}")
            else:
                st.info(f"Score de Silhouette : {score}")

            # Visualisation
            st.subheader("Visualisation des Clusters")
            tab1, tab2 = st.tabs(["Projection PCA (2D)", "Distribution des Clusters"])
            
            with tab1:
                fig_plotly = px.scatter(x=cres["components"][:,0], y=cres["components"][:,1], 
                                 color=cres["clusters"].astype(str), 
                                 labels={'x': 'PC1', 'y': 'PC2'},
                                 title="Visualisation PCA")
                st.plotly_chart(fig_plotly)
            
            with tab2:
                cluster_counts = pd.Series(cres["clusters"]).value_counts().reset_index()
                cluster_counts.columns = ['Cluster', 'Count']
                fig_bar = px.bar(cluster_counts, x='Cluster', y='Count', color='Cluster', title="Répartition des points par cluster")
                st.plotly_chart(fig_bar)
        
        if "results" not in st.session_state and "cluster_results" not in st.session_state:
            st.warning("Aucun modèle n'a été entraîné. Veuillez passer à l'étape 'Modeling'.")

if __name__ == "__main__":
    main()
