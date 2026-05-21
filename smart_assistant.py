import random
import re
from datetime import datetime
from textblob import TextBlob
import json

class SmartAssistant:
    def __init__(self):
        self.conversation_history = []
        self.knowledge_base = {
            'greetings': ['Hello!', 'Hi there!', 'Hey!', 'Greetings!'],
            'farewells': ['Goodbye!', 'See you later!', 'Take care!', 'Bye!'],
            'thanks': ['You\'re welcome!', 'Happy to help!', 'No problem!', 'Anytime!'],
            'ai_facts': [
                'AI can process data 1000x faster than humans',
                'Machine learning models learn from patterns in data',
                'AI is used in everything from phones to cars',
                'Neural networks are inspired by the human brain'
            ],
            'tech_tips': [
                'Always backup your important data',
                'Use strong, unique passwords for each account',
                'Keep your software updated for security',
                'Learn a new programming language every year'
            ]
        }
        
    def analyze_sentiment(self, text):
        """Analyze sentiment using TextBlob"""
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            return {'label': 'POSITIVE', 'score': round(polarity, 3)}
        elif polarity < -0.1:
            return {'label': 'NEGATIVE', 'score': round(abs(polarity), 3)}
        else:
            return {'label': 'NEUTRAL', 'score': round(abs(polarity), 3)}
    
    def extract_keywords(self, text):
        """Extract keywords from text"""
        blob = TextBlob(text)
        words = [word.lower() for word in blob.words if len(word) > 3]
        return list(set(words))[:5]
    
    def detect_intent(self, text):
        """Detect user intent"""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['hello', 'hi', 'hey', 'greetings']):
            return 'greeting'
        elif any(word in text_lower for word in ['bye', 'goodbye', 'see you']):
            return 'farewell'
        elif any(word in text_lower for word in ['thank', 'thanks']):
            return 'thanks'
        elif any(word in text_lower for word in ['weather', 'temperature']):
            return 'weather'
        elif any(word in text_lower for word in ['joke', 'funny']):
            return 'joke'
        elif any(word in text_lower for word in ['ai', 'artificial intelligence', 'machine learning']):
            return 'ai_info'
        elif any(word in text_lower for word in ['tech', 'technology', 'programming']):
            return 'tech_tip'
        elif '?' in text:
            return 'question'
        else:
            return 'general'
    
    def generate_response(self, user_input):
        """Generate intelligent response"""
        intent = self.detect_intent(user_input)
        sentiment = self.analyze_sentiment(user_input)
        keywords = self.extract_keywords(user_input)
        
        # Generate response based on intent
        if intent == 'greeting':
            response = random.choice(self.knowledge_base['greetings'])
        elif intent == 'farewell':
            response = random.choice(self.knowledge_base['farewells'])
        elif intent == 'thanks':
            response = random.choice(self.knowledge_base['thanks'])
        elif intent == 'ai_info':
            response = f"Here's an AI fact: {random.choice(self.knowledge_base['ai_facts'])}"
        elif intent == 'tech_tip':
            response = f"Tech tip: {random.choice(self.knowledge_base['tech_tips'])}"
        elif intent == 'joke':
            jokes = [
                "Why do programmers prefer dark mode? Because light attracts bugs!",
                "How many programmers does it take to change a light bulb? None, that's a hardware problem!",
                "Why do Java developers wear glasses? Because they can't C#!"
            ]
            response = random.choice(jokes)
        elif intent == 'weather':
            response = "I don't have real-time weather data, but I recommend checking a weather app!"
        elif intent == 'question':
            if 'time' in user_input.lower():
                response = f"Current time is: {datetime.now().strftime('%H:%M:%S')}"
            elif 'date' in user_input.lower():
                response = f"Today's date is: {datetime.now().strftime('%Y-%m-%d')}"
            else:
                response = "That's an interesting question! I'm learning more every day."
        else:
            responses = [
                "That's interesting! Tell me more.",
                "I understand. How can I help you with that?",
                "Thanks for sharing that with me!",
                "I'm here to help. What would you like to know?"
            ]
            response = random.choice(responses)
        
        # Store conversation
        exchange = {
            'user_input': user_input,
            'response': response,
            'intent': intent,
            'sentiment': sentiment,
            'keywords': keywords,
            'timestamp': datetime.now().isoformat()
        }
        
        self.conversation_history.append(exchange)
        
        return exchange
    
    def get_stats(self):
        """Get conversation statistics"""
        if not self.conversation_history:
            return {'total_exchanges': 0}
        
        sentiments = [ex['sentiment']['label'] for ex in self.conversation_history]
        intents = [ex['intent'] for ex in self.conversation_history]
        
        return {
            'total_exchanges': len(self.conversation_history),
            'positive_sentiment': sentiments.count('POSITIVE'),
            'negative_sentiment': sentiments.count('NEGATIVE'),
            'neutral_sentiment': sentiments.count('NEUTRAL'),
            'most_common_intent': max(set(intents), key=intents.count) if intents else 'none'
        }