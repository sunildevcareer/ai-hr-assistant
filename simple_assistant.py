import random
import re
from datetime import datetime
import json

class SimpleAssistant:
    def __init__(self):
        self.conversation_history = []
        self.responses = {
            'greeting': ['Hello!', 'Hi there!', 'Hey!', 'Nice to meet you!'],
            'farewell': ['Goodbye!', 'See you later!', 'Take care!', 'Bye!'],
            'thanks': ['You\'re welcome!', 'Happy to help!', 'No problem!', 'Anytime!'],
            'ai_facts': [
                'AI can process data much faster than humans',
                'Machine learning finds patterns in data automatically',
                'AI is used in phones, cars, and websites',
                'Python is the most popular language for AI'
            ],
            'jokes': [
                'Why do programmers prefer dark mode? Because light attracts bugs!',
                'How many programmers does it take to change a light bulb? None, that\'s hardware!',
                'Why do Java developers wear glasses? Because they can\'t C#!'
            ]
        }
        
    def analyze_sentiment(self, text):
        """Simple sentiment analysis"""
        positive_words = ['good', 'great', 'awesome', 'excellent', 'amazing', 'love', 'like', 'happy', 'wonderful']
        negative_words = ['bad', 'terrible', 'awful', 'hate', 'dislike', 'sad', 'angry', 'horrible']
        
        text_lower = text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        if positive_count > negative_count:
            return {'label': 'POSITIVE', 'score': 0.8}
        elif negative_count > positive_count:
            return {'label': 'NEGATIVE', 'score': 0.8}
        else:
            return {'label': 'NEUTRAL', 'score': 0.6}
    
    def extract_keywords(self, text):
        """Extract important words"""
        words = re.findall(r'\b\w{4,}\b', text.lower())
        return list(set(words))[:5]
    
    def detect_intent(self, text):
        """Detect what user wants"""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['hello', 'hi', 'hey']):
            return 'greeting'
        elif any(word in text_lower for word in ['bye', 'goodbye']):
            return 'farewell'
        elif any(word in text_lower for word in ['thank', 'thanks']):
            return 'thanks'
        elif any(word in text_lower for word in ['joke', 'funny']):
            return 'joke'
        elif any(word in text_lower for word in ['ai', 'artificial', 'machine']):
            return 'ai_info'
        elif '?' in text:
            return 'question'
        else:
            return 'general'
    
    def generate_response(self, user_input):
        """Generate smart response"""
        intent = self.detect_intent(user_input)
        sentiment = self.analyze_sentiment(user_input)
        keywords = self.extract_keywords(user_input)
        
        # Generate response based on intent
        if intent == 'greeting':
            response = random.choice(self.responses['greeting'])
        elif intent == 'farewell':
            response = random.choice(self.responses['farewell'])
        elif intent == 'thanks':
            response = random.choice(self.responses['thanks'])
        elif intent == 'ai_info':
            response = f"AI Fact: {random.choice(self.responses['ai_facts'])}"
        elif intent == 'joke':
            response = random.choice(self.responses['jokes'])
        elif intent == 'question':
            if 'time' in user_input.lower():
                response = f"Current time: {datetime.now().strftime('%H:%M:%S')}"
            elif 'date' in user_input.lower():
                response = f"Today is: {datetime.now().strftime('%Y-%m-%d')}"
            else:
                response = "That's a great question! I'm learning more every day."
        else:
            responses = [
                "That's interesting! Tell me more.",
                "I understand. How can I help?",
                "Thanks for sharing!",
                "What else would you like to know?"
            ]
            response = random.choice(responses)
        
        # Store conversation
        exchange = {
            'user_input': user_input,
            'response': response,
            'intent': intent,
            'sentiment': sentiment,
            'keywords': keywords,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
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
            'positive_messages': sentiments.count('POSITIVE'),
            'negative_messages': sentiments.count('NEGATIVE'),
            'neutral_messages': sentiments.count('NEUTRAL'),
            'most_common_intent': max(set(intents), key=intents.count) if intents else 'none'
        }