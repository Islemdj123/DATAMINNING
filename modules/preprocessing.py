import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler

class Preprocessor:
    def __init__(self, df):
        self.df = df.copy()

    def handle_missing_values(self, strategy="mean"):
        if strategy == "None":
            return self.df
        
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        cat_cols = self.df.select_dtypes(exclude=[np.number]).columns

        if strategy == "drop":
            self.df = self.df.dropna()
        else:
            if len(num_cols) > 0:
                imputer = SimpleImputer(strategy=strategy)
                self.df[num_cols] = imputer.fit_transform(self.df[num_cols])
            
            if len(cat_cols) > 0:
                cat_imputer = SimpleImputer(strategy="most_frequent")
                self.df[cat_cols] = cat_imputer.fit_transform(self.df[cat_cols])
        
        return self.df

    def drop_duplicates(self):
        self.df = self.df.drop_duplicates()
        return self.df

    def encode_categorical(self):
        le = LabelEncoder()
        for col in self.df.select_dtypes(include=['object']).columns:
            self.df[col] = le.fit_transform(self.df[col].astype(str))
        return self.df

    def scale_features(self, columns):
        scaler = StandardScaler()
        self.df[columns] = scaler.fit_transform(self.df[columns])
        return self.df

    def discretize_column(self, column, n_bins=3, labels=None):
        """تحويل عمود رقمي مستمر إلى فئات (Bins) لتمكين التصنيف"""
        if labels is None:
            labels = [f"Class_{i}" for i in range(n_bins)]
        self.df[column] = pd.qcut(self.df[column], q=n_bins, labels=labels, duplicates='drop')
        return self.df
