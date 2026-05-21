import re
import nltk
from textblob import TextBlob
import string

class TextProcessor:
    def __init__(self):
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
        except:
            pass
    
    def preprocess(self, text):
        """Clean and preprocess text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\?\!\,\;\:]', '', text)
        
        return text
    
    def extract_keywords(self, text, num_keywords=5):
        """Extract key phrases from text"""
        blob = TextBlob(text)
        
        # Get noun phrases
        noun_phrases = list(blob.noun_phrases)
        
        # Get important words (longer than 3 characters)
        words = [word.lower() for word in blob.words if len(word) > 3]
        
        # Combine and return top keywords
        keywords = list(set(noun_phrases + words))
        return keywords[:num_keywords]
    
    def detect_intent(self, text):
        """Simple intent detection"""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['weather', 'temperature', 'rain', 'sunny']):
            return 'weather'
        elif any(word in text_lower for word in ['joke', 'funny', 'laugh']):
            return 'entertainment'
        elif any(word in text_lower for word in ['help', 'how to', 'tutorial']):
            return 'help'
        elif any(word in text_lower for word in ['remind', 'schedule', 'appointment']):
            return 'reminder'
        else:
            return 'general'
    
    def get_text_stats(self, text):
        """Get text statistics"""
        blob = TextBlob(text)
        
        return {
            'word_count': len(blob.words),
            'sentence_count': len(blob.sentences),
            'avg_word_length': sum(len(word) for word in blob.words) / len(blob.words) if blob.words else 0,
            'readability_score': self._calculate_readability(text)
        }
    
    def _calculate_readability(self, text):
        """Simple readability score (0-100, higher is easier)"""
        blob = TextBlob(text)
        
        if not blob.sentences or not blob.words:
            return 0
        
        avg_sentence_length = len(blob.words) / len(blob.sentences)
        avg_word_length = sum(len(word) for word in blob.words) / len(blob.words)
        
        # Simple formula (inverted for easier reading = higher score)
        score = max(0, 100 - (avg_sentence_length * 2) - (avg_word_length * 5))
        return round(score, 2)