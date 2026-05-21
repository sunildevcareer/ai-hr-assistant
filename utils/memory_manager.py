from datetime import datetime
import json
from collections import deque
from pathlib import Path

class ConversationMemory:
    def __init__(self, max_history=10):
        self.max_history = max_history
        self.conversations = deque(maxlen=max_history)
        self.session_start = datetime.now()
        self.total_exchanges = 0
        
    def add_exchange(self, user_input, assistant_response, sentiment=None):
        """Add a conversation exchange to memory"""
        exchange = {
            'timestamp': datetime.now().isoformat(),
            'user_input': user_input,
            'assistant_response': assistant_response,
            'sentiment': sentiment,
            'exchange_id': self.total_exchanges
        }
        
        self.conversations.append(exchange)
        self.total_exchanges += 1
    
    def get_context(self, num_exchanges=3):
        """Get recent conversation context"""
        if not self.conversations:
            return ""
        
        recent_exchanges = list(self.conversations)[-num_exchanges:]
        context_parts = []
        
        for exchange in recent_exchanges:
            context_parts.append(f"User: {exchange['user_input']}")
            context_parts.append(f"Assistant: {exchange['assistant_response']}")
        
        return "\n".join(context_parts)
    
    def get_stats(self):
        """Get conversation statistics"""
        if not self.conversations:
            return {
                'total_exchanges': 0,
                'session_duration': '0 minutes',
                'avg_sentiment': 'neutral'
            }
        
        # Calculate session duration
        duration = datetime.now() - self.session_start
        duration_minutes = int(duration.total_seconds() / 60)
        
        # Calculate average sentiment
        sentiments = [ex['sentiment'] for ex in self.conversations if ex['sentiment']]
        avg_sentiment = self._calculate_avg_sentiment(sentiments)
        
        return {
            'total_exchanges': self.total_exchanges,
            'session_duration': f"{duration_minutes} minutes",
            'avg_sentiment': avg_sentiment,
            'memory_usage': f"{len(self.conversations)}/{self.max_history}"
        }
    
    def _calculate_avg_sentiment(self, sentiments):
        """Calculate average sentiment from list of sentiment objects"""
        if not sentiments:
            return 'neutral'
        
        positive_count = sum(1 for s in sentiments if s['label'] == 'POSITIVE')
        negative_count = sum(1 for s in sentiments if s['label'] == 'NEGATIVE')
        
        if positive_count > negative_count:
            return 'positive'
        elif negative_count > positive_count:
            return 'negative'
        else:
            return 'neutral'
    
    def save_conversation(self, filename=None):
        """Save conversation to file"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"conversation_{timestamp}.json"
        
        filepath = Path("logs") / filename
        filepath.parent.mkdir(exist_ok=True)
        
        conversation_data = {
            'session_start': self.session_start.isoformat(),
            'total_exchanges': self.total_exchanges,
            'conversations': list(self.conversations)
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(conversation_data, f, indent=2, ensure_ascii=False)
        
        return str(filepath)
    
    def clear_memory(self):
        """Clear conversation memory"""
        self.conversations.clear()
        self.total_exchanges = 0
        self.session_start = datetime.now()