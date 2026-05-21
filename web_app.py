import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from smart_assistant import SmartAssistant
from ml_analyzer import MLAnalyzer
import json

# Page config
st.set_page_config(
    page_title="🚀 Smart AI Assistant",
    page_icon="🤖",
    layout="wide"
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
    .chat-user {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #2196f3;
    }
    .chat-bot {
        background-color: #f3e5f5;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #9c27b0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<h1 class="main-header">🚀 Smart AI Assistant</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'assistant' not in st.session_state:
        st.session_state.assistant = SmartAssistant()
    if 'ml_analyzer' not in st.session_state:
        st.session_state.ml_analyzer = MLAnalyzer()
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Sidebar
    st.sidebar.title("🎯 Features")
    page = st.sidebar.selectbox(
        "Choose a feature:",
        ["💬 Smart Chat", "📊 Data Analysis", "🧠 ML Training", "📈 Analytics"]
    )
    
    if page == "💬 Smart Chat":
        chat_interface()
    elif page == "📊 Data Analysis":
        data_analysis()
    elif page == "🧠 ML Training":
        ml_training()
    elif page == "📈 Analytics":
        analytics_dashboard()

def chat_interface():
    st.header("💬 Smart Chat Assistant")
    
    # Chat input
    col1, col2 = st.columns([4, 1])
    with col1:
        user_input = st.text_input("Ask me anything:", key="chat_input")
    with col2:
        send_button = st.button("Send", type="primary")
    
    # Process chat
    if send_button and user_input:
        response_data = st.session_state.assistant.generate_response(user_input)
        st.session_state.chat_history.append(response_data)
    
    # Display chat
    if st.session_state.chat_history:
        st.subheader("Conversation")
        for exchange in reversed(st.session_state.chat_history[-10:]):
            st.markdown(f"""
            <div class="chat-user">
                <strong>You:</strong> {exchange['user_input']}
                <br><small>Intent: {exchange['intent']} | Sentiment: {exchange['sentiment']['label']}</small>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="chat-bot">
                <strong>Assistant:</strong> {exchange['response']}
                <br><small>Keywords: {', '.join(exchange['keywords'])}</small>
            </div>
            """, unsafe_allow_html=True)
    
    # Chat stats
    if st.session_state.chat_history:
        st.sidebar.subheader("📊 Chat Stats")
        stats = st.session_state.assistant.get_stats()
        st.sidebar.metric("Total Messages", stats['total_exchanges'])
        st.sidebar.metric("Positive", stats['positive_sentiment'])
        st.sidebar.metric("Negative", stats['negative_sentiment'])

def data_analysis():
    st.header("📊 Data Analysis")
    
    # File upload
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        # Basic info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Rows", df.shape[0])
        with col2:
            st.metric("Columns", df.shape[1])
        with col3:
            st.metric("Missing", df.isnull().sum().sum())
        with col4:
            st.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")
        
        # Data preview
        st.subheader("Data Preview")
        st.dataframe(df.head())
        
        # Analysis
        analysis = st.session_state.ml_analyzer.analyze_data(df)
        
        st.subheader("Statistical Summary")
        if analysis['numeric_summary']:
            st.dataframe(pd.DataFrame(analysis['numeric_summary']))
        
        # Visualizations
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            st.subheader("Visualizations")
            
            col1, col2 = st.columns(2)
            with col1:
                selected_col = st.selectbox("Select column:", numeric_cols)
                fig = px.histogram(df, x=selected_col, title=f"Distribution of {selected_col}")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if len(numeric_cols) > 1:
                    x_col = st.selectbox("X-axis:", numeric_cols, key="x")
                    y_col = st.selectbox("Y-axis:", numeric_cols, key="y", index=1)
                    fig = px.scatter(df, x=x_col, y=y_col, title=f"{x_col} vs {y_col}")
                    st.plotly_chart(fig, use_container_width=True)
    
    else:
        # Demo with sample data
        if st.button("📊 Try with Sample Data"):
            df = st.session_state.ml_analyzer.create_sample_data()
            st.success("Sample data loaded!")
            st.dataframe(df.head())
            
            # Quick visualization
            fig = px.scatter(df, x='age', y='salary', color='category', 
                           title="Age vs Salary by Category")
            st.plotly_chart(fig, use_container_width=True)

def ml_training():
    st.header("🧠 ML Model Training")
    
    uploaded_file = st.file_uploader("Upload training data", type=['csv'])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        st.subheader("Dataset Preview")
        st.dataframe(df.head())
        
        # Model configuration
        target_col = st.selectbox("Select target column:", df.columns.tolist())
        task_type = st.radio("Task type:", ["auto", "classification", "regression"])
        
        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Training model..."):
                results = st.session_state.ml_analyzer.train_model(df, target_col, task_type)
                
                if 'error' not in results:
                    st.success(f"✅ Model trained successfully!")
                    
                    # Show results
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("Model Performance")
                        for key, value in results.items():
                            if key not in ['feature_importance']:
                                st.metric(key.replace('_', ' ').title(), value)
                    
                    with col2:
                        st.subheader("Feature Importance")
                        importance_df = pd.DataFrame(
                            list(results['feature_importance'].items()),
                            columns=['Feature', 'Importance']
                        ).sort_values('Importance', ascending=False)
                        
                        fig = px.bar(importance_df, x='Importance', y='Feature', 
                                   orientation='h', title="Feature Importance")
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error(results['error'])
    
    else:
        # Demo option
        if st.button("🎯 Try ML Demo"):
            df = st.session_state.ml_analyzer.create_sample_data()
            st.success("Sample data created!")
            
            results = st.session_state.ml_analyzer.train_model(df, 'category', 'classification')
            st.json(results)

def analytics_dashboard():
    st.header("📈 Analytics Dashboard")
    
    # Generate sample analytics
    dates = pd.date_range('2024-01-01', periods=30, freq='D')
    analytics_data = pd.DataFrame({
        'date': dates,
        'users': np.random.poisson(100, 30),
        'messages': np.random.poisson(500, 30),
        'accuracy': np.random.normal(0.85, 0.05, 30)
    })
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Users", f"{analytics_data['users'].sum():,}")
    with col2:
        st.metric("Total Messages", f"{analytics_data['messages'].sum():,}")
    with col3:
        st.metric("Avg Accuracy", f"{analytics_data['accuracy'].mean():.1%}")
    with col4:
        st.metric("Active Days", len(analytics_data))
    
    # Charts
    st.subheader("Usage Trends")
    fig = px.line(analytics_data, x='date', y='users', title="Daily Active Users")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Message Volume")
    fig = px.bar(analytics_data, x='date', y='messages', title="Daily Messages")
    st.plotly_chart(fig, use_container_width=True)
    
    # Performance metrics
    st.subheader("Model Performance")
    fig = px.line(analytics_data, x='date', y='accuracy', title="Model Accuracy Over Time")
    st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()