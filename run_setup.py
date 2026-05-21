#!/usr/bin/env python3
"""
Setup script for AI Assistant Project
Handles initial setup, dependency installation, and environment configuration
"""

import subprocess
import sys
import os
from pathlib import Path
import platform

def print_header(title):
    """Print formatted header"""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def check_python_version():
    """Check if Python version is compatible"""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required!")
        print("Please upgrade Python and try again.")
        return False
    
    print("✅ Python version is compatible")
    return True

def create_directories():
    """Create necessary project directories"""
    print_header("Creating Project Directories")
    
    directories = ['data', 'models', 'logs', 'temp']
    
    for directory in directories:
        path = Path(directory)
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            print(f"✅ Created directory: {directory}")
        else:
            print(f"📁 Directory exists: {directory}")

def install_dependencies():
    """Install required Python packages"""
    print_header("Installing Dependencies")
    
    print("📦 Installing packages from requirements.txt...")
    print("This may take several minutes...")
    
    try:
        # Upgrade pip first
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], 
                      check=True, capture_output=True)
        print("✅ Pip upgraded successfully")
        
        # Install requirements
        result = subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                              check=True, capture_output=True, text=True)
        print("✅ All dependencies installed successfully!")
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        print("Error output:", e.stderr if hasattr(e, 'stderr') else "No error details")
        return False
    
    return True

def download_nltk_data():
    """Download required NLTK data"""
    print_header("Downloading NLTK Data")
    
    try:
        import nltk
        
        # Download required NLTK data
        nltk_downloads = ['punkt', 'stopwords', 'vader_lexicon', 'wordnet']
        
        for item in nltk_downloads:
            try:
                nltk.download(item, quiet=True)
                print(f"✅ Downloaded NLTK data: {item}")
            except Exception as e:
                print(f"⚠️  Warning: Could not download {item}: {e}")
        
        print("✅ NLTK data download completed")
        return True
        
    except ImportError:
        print("⚠️  NLTK not installed, skipping data download")
        return False

def create_sample_data():
    """Create sample datasets for testing"""
    print_header("Creating Sample Data")
    
    try:
        import pandas as pd
        import numpy as np
        
        # Create sample CSV data
        sample_data = pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100),
            'feature3': np.random.randint(0, 5, 100),
            'category': np.random.choice(['A', 'B', 'C'], 100),
            'target': np.random.randint(0, 2, 100)
        })
        
        sample_data.to_csv('data/sample_dataset.csv', index=False)
        print("✅ Created sample_dataset.csv")
        
        # Create sample text document
        sample_text = """
        Artificial Intelligence and Machine Learning Project
        
        This is a comprehensive AI application that demonstrates various capabilities:
        
        1. Natural Language Processing
        2. Machine Learning Pipeline
        3. Document Processing
        4. Web Interface Development
        5. API Development
        
        The project uses modern technologies like:
        - Python and PyTorch
        - Transformers library
        - Streamlit for web interface
        - FastAPI for REST API
        - Scikit-learn for ML
        
        Contact information:
        Email: demo@aiproject.com
        Phone: 555-123-4567
        Date: 01/15/2024
        Budget: $10,000
        """
        
        with open('data/sample_document.txt', 'w', encoding='utf-8') as f:
            f.write(sample_text)
        print("✅ Created sample_document.txt")
        
        return True
        
    except Exception as e:
        print(f"⚠️  Could not create sample data: {e}")
        return False

def test_imports():
    """Test if all required packages can be imported"""
    print_header("Testing Package Imports")
    
    required_packages = [
        ('transformers', 'Transformers'),
        ('torch', 'PyTorch'),
        ('streamlit', 'Streamlit'),
        ('fastapi', 'FastAPI'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('sklearn', 'Scikit-learn'),
        ('nltk', 'NLTK'),
        ('matplotlib', 'Matplotlib'),
        ('plotly', 'Plotly')
    ]
    
    failed_imports = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name}")
            failed_imports.append(name)
    
    if failed_imports:
        print(f"\n⚠️  Failed to import: {', '.join(failed_imports)}")
        print("Try running: pip install -r requirements.txt")
        return False
    
    print("\n✅ All packages imported successfully!")
    return True

def check_system_requirements():
    """Check system requirements"""
    print_header("System Requirements Check")
    
    # Check OS
    os_name = platform.system()
    print(f"Operating System: {os_name}")
    
    # Check available memory (simplified)
    try:
        import psutil
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        print(f"Available RAM: {memory_gb:.1f} GB")
        
        if memory_gb < 4:
            print("⚠️  Warning: Less than 4GB RAM detected. Some models may run slowly.")
        else:
            print("✅ Sufficient RAM available")
            
    except ImportError:
        print("⚠️  Could not check memory (psutil not installed)")
    
    # Check disk space
    try:
        disk_usage = os.statvfs('.') if hasattr(os, 'statvfs') else None
        if disk_usage:
            free_space_gb = (disk_usage.f_frsize * disk_usage.f_bavail) / (1024**3)
            print(f"Free disk space: {free_space_gb:.1f} GB")
            
            if free_space_gb < 5:
                print("⚠️  Warning: Less than 5GB free space. Model downloads may fail.")
            else:
                print("✅ Sufficient disk space available")
    except:
        print("⚠️  Could not check disk space")

def run_quick_test():
    """Run a quick functionality test"""
    print_header("Running Quick Test")
    
    try:
        # Test basic functionality
        print("Testing text processing...")
        from utils.text_processor import TextProcessor
        processor = TextProcessor()
        stats = processor.get_text_stats("This is a test sentence.")
        print("✅ Text processing works")
        
        print("Testing memory manager...")
        from utils.memory_manager import ConversationMemory
        memory = ConversationMemory()
        memory.add_exchange("test", "response")
        print("✅ Memory manager works")
        
        print("✅ Quick test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Quick test failed: {e}")
        return False

def show_next_steps():
    """Show next steps after setup"""
    print_header("Setup Complete! Next Steps")
    
    print("""
🎉 Setup completed successfully! Here's how to use your AI Assistant:

📋 AVAILABLE COMMANDS:

1. 💬 Chat Interface:
   python main.py --chat

2. 🌐 Web Dashboard:
   python main.py --web
   Then open: http://localhost:8501

3. 🚀 API Server:
   python main.py --api
   API docs: http://localhost:8000/docs

4. 🧪 Run Demos:
   python main.py --ml-demo      # Machine Learning demo
   python main.py --doc-demo     # Document processing demo

5. ℹ️  Project Info:
   python main.py --info

📁 SAMPLE FILES CREATED:
• data/sample_dataset.csv - For ML training
• data/sample_document.txt - For document processing

🔧 CONFIGURATION:
• Edit config.py to customize settings
• Add API keys for enhanced features

🆘 NEED HELP?
• Check README.md for detailed documentation
• Run python main.py --help for all options

🚀 Ready to showcase your AI skills!
""")

def main():
    """Main setup function"""
    print_header("AI Assistant Project Setup")
    print("Welcome! This script will set up your AI Assistant project.")
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create directories
    create_directories()
    
    # Install dependencies
    if not install_dependencies():
        print("\n❌ Setup failed during dependency installation.")
        return False
    
    # Download NLTK data
    download_nltk_data()
    
    # Test imports
    if not test_imports():
        print("\n❌ Setup failed during import testing.")
        return False
    
    # Create sample data
    create_sample_data()
    
    # Check system requirements
    check_system_requirements()
    
    # Run quick test
    if not run_quick_test():
        print("\n⚠️  Setup completed but quick test failed.")
        print("The application should still work, but there might be issues.")
    
    # Show next steps
    show_next_steps()
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 Setup completed successfully!")
    else:
        print("\n❌ Setup failed. Please check the errors above.")
        sys.exit(1)