#!/usr/bin/env python3
"""
Smart AI Assistant - Lightweight but Impressive AI Project
Perfect for showcasing AI skills without heavy dependencies
"""

import argparse
import sys
import subprocess
from smart_assistant import SmartAssistant
from ml_analyzer import MLAnalyzer
import pandas as pd

def run_chat():
    """Run command-line chat"""
    print("🤖 Smart AI Assistant")
    print("=" * 40)
    
    assistant = SmartAssistant()
    print("✅ Assistant ready! Type 'exit' to quit, 'stats' for statistics")
    
    while True:
        user_input = input("\n💬 You: ").strip()
        
        if user_input.lower() == 'exit':
            print("👋 Goodbye!")
            break
        elif user_input.lower() == 'stats':
            stats = assistant.get_stats()
            print(f"\n📊 Statistics:")
            for key, value in stats.items():
                print(f"   {key}: {value}")
            continue
        elif not user_input:
            continue
        
        response = assistant.generate_response(user_input)
        print(f"\n🤖 Assistant: {response['response']}")
        print(f"   Intent: {response['intent']} | Sentiment: {response['sentiment']['label']}")

def run_web():
    """Run web interface"""
    print("🌐 Starting Web Interface...")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "web_app.py"], check=True)
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Install streamlit: pip install streamlit")

def run_api():
    """Run API server"""
    print("🚀 Starting API Server...")
    try:
        subprocess.run([sys.executable, "-m", "uvicorn", "quick_api:app", "--reload"], check=True)
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Install uvicorn: pip install uvicorn")

def run_demo():
    """Run quick demo"""
    print("🎯 Smart AI Demo")
    print("=" * 40)
    
    # Chat demo
    print("\n💬 Chat Demo:")
    assistant = SmartAssistant()
    
    test_messages = [
        "Hello there!",
        "Tell me a joke",
        "What's an AI fact?",
        "Thanks for the help"
    ]
    
    for msg in test_messages:
        response = assistant.generate_response(msg)
        print(f"User: {msg}")
        print(f"Bot: {response['response']} (Intent: {response['intent']})")
        print()
    
    # ML demo
    print("🧠 ML Demo:")
    ml = MLAnalyzer()
    
    # Create and analyze sample data
    df = ml.create_sample_data()
    print(f"✅ Created dataset with {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Train model
    results = ml.train_model(df, 'category', 'classification')
    print(f"✅ Trained model with {results['accuracy']:.1%} accuracy")
    
    # Show feature importance
    print("📊 Top features:")
    for feature, importance in list(results['feature_importance'].items())[:3]:
        print(f"   {feature}: {importance:.3f}")

def show_info():
    """Show project information"""
    print("""
🚀 Smart AI Assistant - Lightweight AI Project
==============================================

🎯 FEATURES:
• Smart Chat with Intent Detection
• Sentiment Analysis using TextBlob
• Machine Learning with Scikit-learn
• Interactive Web Dashboard
• REST API with FastAPI
• Data Analysis & Visualization

🛠️ TECH STACK:
• Python, Pandas, NumPy
• Scikit-learn for ML
• TextBlob for NLP
• Streamlit for Web UI
• FastAPI for API
• Plotly for Charts

📊 RESUME IMPACT:
✅ AI/ML Development
✅ Web Application Development
✅ API Development
✅ Data Science & Analytics
✅ Modern Python Stack

🚀 USAGE:
python main.py --chat    # Command-line chat
python main.py --web     # Web interface (http://localhost:8501)
python main.py --api     # API server (http://localhost:8000)
python main.py --demo    # Quick demo

💡 LIGHTWEIGHT & FAST:
• No heavy AI models (PyTorch/Transformers)
• Quick installation & startup
• Works on any system
• Professional results
""")

def main():
    parser = argparse.ArgumentParser(description="Smart AI Assistant")
    parser.add_argument("--chat", action="store_true", help="Run chat interface")
    parser.add_argument("--web", action="store_true", help="Run web interface")
    parser.add_argument("--api", action="store_true", help="Run API server")
    parser.add_argument("--demo", action="store_true", help="Run quick demo")
    parser.add_argument("--info", action="store_true", help="Show project info")
    
    args = parser.parse_args()
    
    if args.chat:
        run_chat()
    elif args.web:
        run_web()
    elif args.api:
        run_api()
    elif args.demo:
        run_demo()
    elif args.info:
        show_info()
    else:
        show_info()
        print("\n" + "="*50)
        print("Starting Chat Interface...")
        print("="*50)
        run_chat()

if __name__ == "__main__":
    main()