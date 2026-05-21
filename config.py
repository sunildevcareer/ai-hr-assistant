import os
from pathlib import Path

# Project Configuration
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Model Configuration
MODELS = {
    "text_generation": "microsoft/DialoGPT-medium",
    "sentiment": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "summarization": "facebook/bart-large-cnn",
    "question_answering": "deepset/roberta-base-squad2",
    "image_caption": "Salesforce/blip-image-captioning-base",
    "embeddings": "sentence-transformers/all-MiniLM-L6-v2"
}

# API Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "your-api-key-here")

# Application Settings
MAX_CONVERSATION_HISTORY = 10
DEFAULT_MAX_LENGTH = 150
DEFAULT_TEMPERATURE = 0.7