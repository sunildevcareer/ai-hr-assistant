import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from assistant import MultiModalAssistant
from ml_pipeline import MLPipeline
from utils.text_processor import TextProcessor
import json
from datetime import datetime
import base64
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="AI Assistant Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
    }
</style>
""", unsafe_allow_html=True)

class WebInterface:
    def __init__(self):
        self.assistant = None
        self.ml_pipeline = MLPipeline()
        self.text_processor = TextProcessor()
        
    def initialize_assistant(self):
        """Initialize assistant with caching"""
        if 'assistant' not in st.session_state:
            with st.spinner("Loading AI models..."):
                st.session_state.assistant = MultiModalAssistant()
        return st.session_state.assistant
    
    def main_dashboard(self):
        """Main dashboard interface"""
        st.markdown('<h1 class="main-header">🤖 AI Assistant Dashboard</h1>', unsafe_allow_html=True)
        
        # Sidebar navigation
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox(
            "Choose a feature:",
            ["Chat Assistant", "Data Analysis", "Text Processing", "Model Training", "Analytics"]
        )
        
        if page == "Chat Assistant":
            self.chat_interface()
        elif page == "Data Analysis":
            self.data_analysis_interface()
        elif page == "Text Processing":
            self.text_processing_interface()
        elif page == "Model Training":
            self.model_training_interface()
        elif page == "Analytics":
            self.analytics_interface()
    
    def chat_interface(self):
        """Chat interface with the AI assistant"""
        st.header("💬 Chat with AI Assistant")
        
        # Initialize assistant
        assistant = self.initialize_assistant()
        
        # Initialize chat history
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        
        # Chat input
        col1, col2 = st.columns([4, 1])
        with col1:
            user_input = st.text_input("Ask me anything:", key="chat_input")
        with col2:
            send_button = st.button("Send", type="primary")
        
        # Process chat
        if send_button and user_input:
            with st.spinner("Thinking..."):
                response_data = assistant.get_response(user_input)
                
                st.session_state.chat_history.append({
                    'user': user_input,
                    'assistant': response_data['response'],
                    'sentiment': response_data['sentiment'],
                    'timestamp': response_data['timestamp']
                })
        
        # Display chat history
        if st.session_state.chat_history:
            st.subheader("Conversation")
            for i, exchange in enumerate(reversed(st.session_state.chat_history[-10:])):
                # User message
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You:</strong> {exchange['user']}
                    <br><small>Sentiment: {exchange['sentiment']['label']} ({exchange['sentiment']['confidence']})</small>
                </div>
                """, unsafe_allow_html=True)
                
                # Assistant message
                st.markdown(f"""
                <div class="chat-message assistant-message">
                    <strong>Assistant:</strong> {exchange['assistant']}
                    <br><small>{exchange['timestamp']}</small>
                </div>
                """, unsafe_allow_html=True)
        
        # Chat statistics
        if st.session_state.chat_history:
            st.sidebar.subheader("Chat Statistics")
            stats = assistant.get_conversation_stats()
            st.sidebar.metric("Total Exchanges", stats['total_exchanges'])
            st.sidebar.metric("Session Duration", stats['session_duration'])
            st.sidebar.metric("Average Sentiment", stats['avg_sentiment'])
    
    def data_analysis_interface(self):
        """Data analysis interface"""
        st.header("📊 Data Analysis")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload your dataset",
            type=['csv', 'xlsx', 'json'],
            help="Upload a CSV, Excel, or JSON file for analysis"
        )
        
        if uploaded_file:
            try:
                # Load data
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                elif uploaded_file.name.endswith(('.xlsx', '.xls')):
                    df = pd.read_excel(uploaded_file)
                elif uploaded_file.name.endswith('.json'):
                    df = pd.read_json(uploaded_file)
                
                # Display basic info
                st.subheader("Dataset Overview")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Rows", df.shape[0])
                with col2:
                    st.metric("Columns", df.shape[1])
                with col3:
                    st.metric("Missing Values", df.isnull().sum().sum())
                with col4:
                    st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")
                
                # Data preview
                st.subheader("Data Preview")
                st.dataframe(df.head(10))
                
                # Statistical summary
                st.subheader("Statistical Summary")
                st.dataframe(df.describe())
                
                # Visualizations
                st.subheader("Data Visualizations")
                
                numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
                categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
                
                if numeric_columns:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        selected_column = st.selectbox("Select column for histogram:", numeric_columns)
                        fig = px.histogram(df, x=selected_column, title=f"Distribution of {selected_column}")
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        if len(numeric_columns) > 1:
                            x_col = st.selectbox("X-axis:", numeric_columns, key="scatter_x")
                            y_col = st.selectbox("Y-axis:", numeric_columns, key="scatter_y", index=1)
                            fig = px.scatter(df, x=x_col, y=y_col, title=f"{x_col} vs {y_col}")
                            st.plotly_chart(fig, use_container_width=True)
                
                # Correlation heatmap
                if len(numeric_columns) > 1:
                    st.subheader("Correlation Heatmap")
                    corr_matrix = df[numeric_columns].corr()
                    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto", title="Feature Correlations")
                    st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error loading data: {str(e)}")
    
    def text_processing_interface(self):
        """Text processing interface"""
        st.header("📝 Text Processing")
        
        # Text input
        text_input = st.text_area(
            "Enter text to analyze:",
            height=200,
            placeholder="Paste your text here for analysis..."
        )
        
        if text_input:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Text Statistics")
                stats = self.text_processor.get_text_stats(text_input)
                
                st.metric("Word Count", stats['word_count'])
                st.metric("Sentence Count", stats['sentence_count'])
                st.metric("Avg Word Length", f"{stats['avg_word_length']:.1f}")
                st.metric("Readability Score", f"{stats['readability_score']:.1f}")
            
            with col2:
                st.subheader("Analysis Results")
                
                # Keywords
                keywords = self.text_processor.extract_keywords(text_input)
                st.write("**Key Phrases:**")
                st.write(", ".join(keywords))
                
                # Intent
                intent = self.text_processor.detect_intent(text_input)
                st.write(f"**Detected Intent:** {intent}")
                
                # Sentiment (if assistant is loaded)
                if 'assistant' in st.session_state:
                    sentiment = st.session_state.assistant.analyze_sentiment(text_input)
                    st.write(f"**Sentiment:** {sentiment['label']} ({sentiment['confidence']:.3f})")
                
                # Summary (if assistant is loaded and text is long enough)
                if 'assistant' in st.session_state and len(text_input.split()) > 50:
                    st.subheader("Summary")
                    summary = st.session_state.assistant.summarize_text(text_input)
                    st.write(summary)
    
    def model_training_interface(self):
        """Model training interface"""
        st.header("🧠 Model Training")
        
        uploaded_file = st.file_uploader(
            "Upload training dataset",
            type=['csv', 'xlsx'],
            help="Upload a dataset for model training"
        )
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
            
            st.subheader("Dataset Preview")
            st.dataframe(df.head())
            
            # Model configuration
            st.subheader("Model Configuration")
            
            target_column = st.selectbox("Select target column:", df.columns.tolist())
            task_type = st.radio("Task Type:", ["Classification", "Regression"])
            
            if st.button("Train Model", type="primary"):
                with st.spinner("Training model..."):
                    try:
                        if task_type == "Classification":
                            results = self.ml_pipeline.train_classification_model(df, target_column)
                            st.success(f"Model trained successfully! Accuracy: {results['accuracy']:.3f}")
                        else:
                            results = self.ml_pipeline.train_regression_model(df, target_column)
                            st.success(f"Model trained successfully! R² Score: {results['r2_score']:.3f}")
                        
                        # Feature importance
                        st.subheader("Feature Importance")
                        importance_df = pd.DataFrame(
                            list(results['feature_importance'].items()),
                            columns=['Feature', 'Importance']
                        ).sort_values('Importance', ascending=False)
                        
                        fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                                   title="Feature Importance")
                        st.plotly_chart(fig, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Error training model: {str(e)}")
    
    def analytics_interface(self):
        """Analytics and insights interface"""
        st.header("📈 Analytics Dashboard")
        
        # Generate sample analytics data
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
        analytics_data = pd.DataFrame({
            'date': dates,
            'chat_interactions': np.random.poisson(50, len(dates)),
            'sentiment_score': np.random.normal(0.6, 0.2, len(dates)),
            'model_accuracy': np.random.normal(0.85, 0.05, len(dates))
        })
        
        # Metrics overview
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Interactions", f"{analytics_data['chat_interactions'].sum():,}")
        with col2:
            st.metric("Avg Sentiment", f"{analytics_data['sentiment_score'].mean():.2f}")
        with col3:
            st.metric("Model Performance", f"{analytics_data['model_accuracy'].mean():.1%}")
        with col4:
            st.metric("Active Days", len(analytics_data))
        
        # Time series charts
        st.subheader("Interaction Trends")
        fig = px.line(analytics_data, x='date', y='chat_interactions', 
                     title="Daily Chat Interactions")
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Sentiment Analysis Over Time")
        fig = px.line(analytics_data, x='date', y='sentiment_score',
                     title="Average Daily Sentiment Score")
        st.plotly_chart(fig, use_container_width=True)

def main():
    """Main application entry point"""
    interface = WebInterface()
    interface.main_dashboard()

if __name__ == "__main__":
    main()