from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch
from datetime import datetime
import json
from config import MODELS, MAX_CONVERSATION_HISTORY, DEFAULT_MAX_LENGTH, DEFAULT_TEMPERATURE
from utils.text_processor import TextProcessor
from utils.memory_manager import ConversationMemory

class MultiModalAssistant:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Initialize models
        self._load_models()
        
        # Initialize utilities
        self.text_processor = TextProcessor()
        self.memory = ConversationMemory(max_history=MAX_CONVERSATION_HISTORY)
        
    def _load_models(self):
        """Load all AI models"""
        print("Loading AI models...")
        
        # Text generation
        self.chat_model = pipeline(
            'text-generation', 
            model=MODELS["text_generation"],
            device=0 if self.device == "cuda" else -1
        )
        
        # Sentiment analysis
        self.sentiment_model = pipeline(
            "sentiment-analysis", 
            model=MODELS["sentiment"]
        )
        
        # Summarization
        self.summarizer = pipeline(
            "summarization", 
            model=MODELS["summarization"]
        )
        
        # Question answering
        self.qa_model = pipeline(
            "question-answering", 
            model=MODELS["question_answering"]
        )
        
        print("All models loaded successfully!")
    
    def get_response(self, query, context=None):
        """Generate response with context awareness"""
        # Process and analyze the query
        processed_query = self.text_processor.preprocess(query)
        sentiment = self.analyze_sentiment(query)
        
        # Build conversation context
        conversation_context = self.memory.get_context()
        
        # Generate response based on query type
        if self._is_question(query):
            response = self._handle_question(query, context)
        else:
            response = self._generate_chat_response(query, conversation_context)
        
        # Store in memory
        self.memory.add_exchange(query, response, sentiment)
        
        return {
            "response": response,
            "sentiment": sentiment,
            "timestamp": datetime.now().isoformat(),
            "context_used": bool(context)
        }
    
    def _generate_chat_response(self, query, context):
        """Generate conversational response"""
        input_text = f"{context}\nUser: {query}\nAssistant:"
        
        response = self.chat_model(
            input_text,
            max_length=len(input_text.split()) + DEFAULT_MAX_LENGTH,
            temperature=DEFAULT_TEMPERATURE,
            num_return_sequences=1,
            pad_token_id=self.chat_model.tokenizer.eos_token_id,
            do_sample=True
        )
        
        generated_text = response[0]['generated_text']
        assistant_response = generated_text.split("Assistant:")[-1].strip()
        
        return assistant_response
    
    def _handle_question(self, question, context=None):
        """Handle question-answering with context"""
        if context:
            result = self.qa_model(question=question, context=context)
            return result['answer']
        else:
            return self._generate_chat_response(question, "")
    
    def _is_question(self, text):
        """Determine if text is a question"""
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'which']
        return text.strip().endswith('?') or any(text.lower().startswith(word) for word in question_words)
    
    def analyze_sentiment(self, text):
        """Analyze sentiment of text"""
        result = self.sentiment_model(text)[0]
        return {
            "label": result['label'],
            "confidence": round(result['score'], 3)
        }
    
    def summarize_text(self, text, max_length=130):
        """Summarize long text"""
        if len(text.split()) < 50:
            return text
        
        summary = self.summarizer(text, max_length=max_length, min_length=30, do_sample=False)
        return summary[0]['summary_text']
    
    def get_conversation_stats(self):
        """Get conversation statistics"""
        return self.memory.get_stats()