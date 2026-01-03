from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pandas as pd

def train_supervised_model(df, target, features, task, model_type, test_size=0.2, params={}):
    X = df[features].copy()
    y = df[target].copy()
    
    # 1. الترميز الآلي للميزات (Features Encoding)
    le_x = LabelEncoder()
    for col in X.select_dtypes(include=['object', 'category']).columns:
        X[col] = le_x.fit_transform(X[col].astype(str))

    # 2. الترميز الآلي للهدف (Target Encoding) إذا كان نصياً (مثل Class_2)
    if y.dtype == 'object' or hasattr(y, 'cat'):
        le_y = LabelEncoder()
        y = le_y.fit_transform(y.astype(str))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    # 3. المعايرة (Scaling)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if task == "Classification":
        y_train = y_train.astype(int)
        y_test = y_test.astype(int)
        
        if model_type == "KNN":
            model = KNeighborsClassifier()
        elif model_type == "SVM":
            model = SVC(probability=True)
        elif model_type == "Arbre de Décision":
            model = DecisionTreeClassifier()
        elif model_type == "Random Forest":
            model = RandomForestClassifier(**params)
    else:  # Regression
        if model_type == "Régression Linéaire":
            model = LinearRegression()
        elif model_type == "SVR":
            model = SVR()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    return model, X_test, y_test, y_pred
