import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import joblib

class MLPipeline:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.model_metrics = {}
        
    def load_data(self, filepath):
        """Load data from various formats"""
        filepath = Path(filepath)
        
        if filepath.suffix == '.csv':
            return pd.read_csv(filepath)
        elif filepath.suffix == '.json':
            return pd.read_json(filepath)
        elif filepath.suffix in ['.xlsx', '.xls']:
            return pd.read_excel(filepath)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")
    
    def analyze_data(self, df):
        """Comprehensive data analysis"""
        analysis = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_summary': df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {},
            'categorical_summary': {}
        }
        
        # Analyze categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            analysis['categorical_summary'][col] = {
                'unique_values': df[col].nunique(),
                'top_values': df[col].value_counts().head().to_dict()
            }
        
        return analysis
    
    def create_visualizations(self, df, target_column=None):
        """Create comprehensive visualizations"""
        visualizations = {}
        
        # Correlation heatmap for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            plt.figure(figsize=(10, 8))
            correlation_matrix = df[numeric_cols].corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
            plt.title('Feature Correlation Heatmap')
            plt.tight_layout()
            plt.savefig('data/correlation_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
            visualizations['correlation_heatmap'] = 'data/correlation_heatmap.png'
        
        # Distribution plots
        if target_column and target_column in df.columns:
            plt.figure(figsize=(12, 6))
            
            if df[target_column].dtype in ['int64', 'float64']:
                plt.subplot(1, 2, 1)
                df[target_column].hist(bins=30, alpha=0.7)
                plt.title(f'Distribution of {target_column}')
                plt.xlabel(target_column)
                plt.ylabel('Frequency')
                
                plt.subplot(1, 2, 2)
                df.boxplot(column=target_column)
                plt.title(f'Box Plot of {target_column}')
            else:
                df[target_column].value_counts().plot(kind='bar')
                plt.title(f'Distribution of {target_column}')
                plt.xticks(rotation=45)
            
            plt.tight_layout()
            plt.savefig('data/target_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
            visualizations['target_distribution'] = 'data/target_distribution.png'
        
        return visualizations
    
    def train_classification_model(self, df, target_column, test_size=0.2):
        """Train a classification model"""
        # Prepare data
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle categorical variables
        X_processed = self._preprocess_features(X, 'classification')
        
        # Encode target if it's categorical
        if y.dtype == 'object':
            le = LabelEncoder()
            y_encoded = le.fit_transform(y)
            self.encoders[f'{target_column}_encoder'] = le
        else:
            y_encoded = y
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y_encoded, test_size=test_size, random_state=42
        )
        
        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Store model and metrics
        model_name = f'classification_{target_column}'
        self.models[model_name] = model
        self.model_metrics[model_name] = {
            'accuracy': accuracy,
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        return {
            'model_name': model_name,
            'accuracy': accuracy,
            'feature_importance': dict(zip(X.columns, model.feature_importances_))
        }
    
    def train_regression_model(self, df, target_column, test_size=0.2):
        """Train a regression model"""
        # Prepare data
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle categorical variables
        X_processed = self._preprocess_features(X, 'regression')
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=test_size, random_state=42
        )
        
        # Train model
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        # Store model and metrics
        model_name = f'regression_{target_column}'
        self.models[model_name] = model
        self.model_metrics[model_name] = {
            'mse': mse,
            'rmse': rmse,
            'r2_score': model.score(X_test, y_test)
        }
        
        return {
            'model_name': model_name,
            'rmse': rmse,
            'r2_score': model.score(X_test, y_test),
            'feature_importance': dict(zip(X.columns, model.feature_importances_))
        }
    
    def _preprocess_features(self, X, task_type):
        """Preprocess features for ML"""
        X_processed = X.copy()
        
        # Handle categorical variables
        categorical_cols = X_processed.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X_processed[col] = le.fit_transform(X_processed[col].astype(str))
            self.encoders[f'{col}_encoder'] = le
        
        # Scale numerical features
        numerical_cols = X_processed.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            scaler = StandardScaler()
            X_processed[numerical_cols] = scaler.fit_transform(X_processed[numerical_cols])
            self.scalers[f'{task_type}_scaler'] = scaler
        
        return X_processed
    
    def make_prediction(self, model_name, input_data):
        """Make prediction using trained model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        
        # Preprocess input data (simplified)
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data
        
        prediction = model.predict(input_df)
        return prediction[0] if len(prediction) == 1 else prediction
    
    def save_models(self, directory='models'):
        """Save all trained models"""
        Path(directory).mkdir(exist_ok=True)
        
        saved_files = []
        for name, model in self.models.items():
            filepath = Path(directory) / f'{name}.joblib'
            joblib.dump(model, filepath)
            saved_files.append(str(filepath))
        
        return saved_files
    
    def get_model_summary(self):
        """Get summary of all trained models"""
        return {
            'total_models': len(self.models),
            'model_names': list(self.models.keys()),
            'metrics': self.model_metrics
        }