#!/usr/bin/env python3
"""
Simple AI Assistant - No External Dependencies Required
Works with just built-in Python libraries
"""

import argparse
import sys
from simple_assistant import SimpleAssistant

def run_chat():
    """Run command-line chat"""
    print("🤖 Simple AI Assistant")
    print("=" * 40)
    print("✅ Ready! (No downloads needed)")
    print("Commands: 'exit' to quit, 'stats' for statistics")
    print("-" * 40)
    
    assistant = SimpleAssistant()
    
    while True:
        user_input = input("\n💬 You: ").strip()
        
        if user_input.lower() == 'exit':
            print("👋 Goodbye!")
            break
        elif user_input.lower() == 'stats':
            stats = assistant.get_stats()
            print(f"\n📊 Chat Statistics:")
            for key, value in stats.items():
                print(f"   {key.replace('_', ' ').title()}: {value}")
            continue
        elif not user_input:
            continue
        
        response = assistant.generate_response(user_input)
        print(f"\n🤖 Assistant: {response['response']}")
        print(f"   📊 Intent: {response['intent']} | Sentiment: {response['sentiment']['label']}")
        if response['keywords']:
            print(f"   🔑 Keywords: {', '.join(response['keywords'])}")

def run_demo():
    """Run a quick demo"""
    print("🎯 Simple AI Demo")
    print("=" * 40)
    
    assistant = SimpleAssistant()
    
    test_messages = [
        "Hello there!",
        "Tell me a joke please",
        "What's an interesting AI fact?",
        "What time is it?",
        "This is awesome!",
        "Thanks for your help"
    ]
    
    print("🤖 Demo Conversation:")
    for msg in test_messages:
        response = assistant.generate_response(msg)
        print(f"\n👤 User: {msg}")
        print(f"🤖 Bot: {response['response']}")
        print(f"   📊 Intent: {response['intent']} | Sentiment: {response['sentiment']['label']}")
    
    print(f"\n📈 Final Stats:")
    stats = assistant.get_stats()
    for key, value in stats.items():
        print(f"   {key.replace('_', ' ').title()}: {value}")

def create_sample_data():
    """Create sample data for demonstration"""
    print("📊 Creating Sample Data...")
    
    # Create simple CSV data
    sample_data = """Name,Age,City,Salary,Department
John,25,New York,50000,IT
Sarah,30,London,60000,Marketing
Mike,35,Tokyo,70000,IT
Lisa,28,Paris,55000,Sales
Tom,32,Berlin,65000,Marketing
Anna,27,Sydney,52000,Sales"""
    
    with open('sample_data.csv', 'w') as f:
        f.write(sample_data)
    
    print("✅ Created sample_data.csv")
    print("📄 Sample data preview:")
    print(sample_data)

def show_info():
    """Show project information"""
    print("""
🚀 Simple AI Assistant - Zero Dependencies!
==========================================

🎯 WHAT IT DOES:
✅ Smart Chat with Intent Detection
✅ Sentiment Analysis (Positive/Negative/Neutral)
✅ Keyword Extraction
✅ Conversation Statistics
✅ Time & Date Queries
✅ AI Facts & Jokes

💡 WHY IT'S IMPRESSIVE:
✅ Built from scratch with pure Python
✅ No external libraries needed
✅ Instant startup (no downloads)
✅ Shows AI/NLP understanding
✅ Professional code structure

🛠️ TECHNOLOGIES DEMONSTRATED:
✅ Natural Language Processing
✅ Pattern Recognition
✅ Data Analysis
✅ Object-Oriented Programming
✅ Regular Expressions

🎮 USAGE:
python simple_main.py --chat    # Interactive chat
python simple_main.py --demo    # Quick demonstration
python simple_main.py --data    # Create sample data

🏆 RESUME IMPACT:
"Built AI assistant from scratch using pure Python, 
implementing NLP techniques for intent detection, 
sentiment analysis, and conversational AI"

💪 PERFECT FOR BEGINNERS:
• No complex installations
• Easy to understand code
• Immediate results
• Professional presentation
""")

def main():
    parser = argparse.ArgumentParser(description="Simple AI Assistant")
    parser.add_argument("--chat", action="store_true", help="Run interactive chat")
    parser.add_argument("--demo", action="store_true", help="Run quick demo")
    parser.add_argument("--data", action="store_true", help="Create sample data")
    parser.add_argument("--info", action="store_true", help="Show project info")
    
    args = parser.parse_args()
    
    if args.chat:
        run_chat()
    elif args.demo:
        run_demo()
    elif args.data:
        create_sample_data()
    elif args.info:
        show_info()
    else:
        show_info()
        print("\n" + "="*50)
        print("🚀 Starting Interactive Chat...")
        print("="*50)
        run_chat()

if __name__ == "__main__":
    main()