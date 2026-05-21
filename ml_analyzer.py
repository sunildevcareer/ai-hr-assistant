import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error
import matplotlib.pyplot as plt
import json

class MLAnalyzer:
    def __init__(self):
        self.models = {}
        self.encoders = {}
        
    def analyze_data(self, df):
        """Quick data analysis"""
        analysis = {
            'shape': df.shape,
            'columns': list(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.astype(str).to_dict(),
            'numeric_summary': {}
        }
        
        # Numeric columns summary
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            analysis['numeric_summary'] = df[numeric_cols].describe().to_dict()
        
        return analysis
    
    def train_model(self, df, target_column, task_type='auto'):
        """Train ML model quickly"""
        if target_column not in df.columns:
            return {'error': f'Column {target_column} not found'}
        
        # Prepare data
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle categorical variables
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.encoders[col] = le
        
        # Auto-detect task type
        if task_type == 'auto':
            if y.dtype == 'object' or y.nunique() < 10:
                task_type = 'classification'
            else:
                task_type = 'regression'
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        if task_type == 'classification':
            if y.dtype == 'object':
                le = LabelEncoder()
                y_train = le.fit_transform(y_train)
                y_test = le.transform(y_test)
                self.encoders[f'{target_column}_target'] = le
            
            model = RandomForestClassifier(n_estimators=50, random_state=42)
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred)
            metric_name = 'accuracy'
            
        else:  # regression
            model = RandomForestRegressor(n_estimators=50, random_state=42)
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            score = 1 - (mean_squared_error(y_test, y_pred) / np.var(y_test))  # R² approximation
            metric_name = 'r2_score'
        
        # Store model
        model_name = f'{task_type}_{target_column}'
        self.models[model_name] = model
        
        # Feature importance
        feature_importance = dict(zip(X.columns, model.feature_importances_))
        
        return {
            'model_name': model_name,
            'task_type': task_type,
            metric_name: round(score, 3),
            'feature_importance': {k: round(v, 3) for k, v in feature_importance.items()}
        }
    
    def predict(self, model_name, input_data):
        """Make prediction"""
        if model_name not in self.models:
            return {'error': 'Model not found'}
        
        model = self.models[model_name]
        
        # Convert input to DataFrame
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = input_data
        
        # Apply encoders
        for col in df.columns:
            if col in self.encoders:
                df[col] = self.encoders[col].transform(df[col].astype(str))
        
        prediction = model.predict(df)
        return {'prediction': prediction.tolist()}
    
    def create_sample_data(self):
        """Create sample dataset for demo"""
        np.random.seed(42)
        
        data = {
            'age': np.random.randint(18, 80, 200),
            'income': np.random.normal(50000, 20000, 200),
            'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 200),
            'experience': np.random.randint(0, 40, 200),
            'city': np.random.choice(['New York', 'London', 'Tokyo', 'Paris'], 200)
        }
        
        # Create target based on features
        df = pd.DataFrame(data)
        df['salary'] = (df['income'] + df['experience'] * 1000 + 
                       np.where(df['education'] == 'PhD', 20000, 0) +
                       np.random.normal(0, 5000, 200))
        
        df['category'] = np.where(df['salary'] > df['salary'].median(), 'High', 'Low')
        
        return df