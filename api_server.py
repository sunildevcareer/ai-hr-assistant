from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
from assistant import MultiModalAssistant
from ml_pipeline import MLPipeline
from document_processor import DocumentProcessor
import pandas as pd
import io
import json
from datetime import datetime

# Initialize FastAPI app
app = FastAPI(
    title="AI Assistant API",
    description="Comprehensive AI Assistant with multiple capabilities",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
assistant = None
ml_pipeline = MLPipeline()
doc_processor = DocumentProcessor()

# Pydantic models
class ChatRequest(BaseModel):
    message: str
    context: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    sentiment: dict
    timestamp: str
    context_used: bool

class TextAnalysisRequest(BaseModel):
    text: str

class QuestionRequest(BaseModel):
    document_id: str
    question: str

class PredictionRequest(BaseModel):
    model_name: str
    input_data: dict

@app.on_event("startup")
async def startup_event():
    """Initialize AI models on startup"""
    global assistant
    print("Initializing AI Assistant...")
    assistant = MultiModalAssistant()
    print("AI Assistant ready!")

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "AI Assistant API",
        "version": "1.0.0",
        "endpoints": {
            "chat": "/chat",
            "analyze_text": "/analyze-text",
            "upload_document": "/upload-document",
            "train_model": "/train-model",
            "predict": "/predict",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "assistant_loaded": assistant is not None
    }

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Chat with the AI assistant"""
    if not assistant:
        raise HTTPException(status_code=503, detail="Assistant not initialized")
    
    try:
        response_data = assistant.get_response(request.message, request.context)
        return ChatResponse(**response_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")

@app.post("/analyze-text")
async def analyze_text(request: TextAnalysisRequest):
    """Analyze text for sentiment, summary, and key information"""
    if not assistant:
        raise HTTPException(status_code=503, detail="Assistant not initialized")
    
    try:
        # Analyze sentiment
        sentiment = assistant.analyze_sentiment(request.text)
        
        # Generate summary
        summary = assistant.summarize_text(request.text)
        
        # Extract keywords (simplified)
        words = request.text.split()
        keywords = [word for word in words if len(word) > 5][:10]
        
        return {
            "sentiment": sentiment,
            "summary": summary,
            "keywords": keywords,
            "word_count": len(words),
            "character_count": len(request.text)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")

@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process documents"""
    try:
        # Save uploaded file temporarily
        content = await file.read()
        temp_file_path = f"temp_{file.filename}"
        
        with open(temp_file_path, "wb") as f:
            f.write(content)
        
        # Process based on file type
        if file.filename.endswith('.pdf'):
            result = doc_processor.process_pdf(temp_file_path)
        elif file.filename.endswith('.docx'):
            result = doc_processor.process_docx(temp_file_path)
        elif file.filename.endswith('.txt'):
            result = doc_processor.process_text_file(temp_file_path)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        
        # Clean up temp file
        import os
        os.remove(temp_file_path)
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Document processing error: {str(e)}")

@app.post("/ask-document")
async def ask_document(request: QuestionRequest):
    """Ask questions about uploaded documents"""
    try:
        result = doc_processor.answer_question(request.document_id, request.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Question answering error: {str(e)}")

@app.get("/documents")
async def list_documents():
    """List all processed documents"""
    try:
        stats = doc_processor.get_document_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving documents: {str(e)}")

@app.post("/train-model")
async def train_model(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: str = Form(...)
):
    """Train ML model on uploaded dataset"""
    try:
        # Read uploaded file
        content = await file.read()
        
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        elif file.filename.endswith('.xlsx'):
            df = pd.read_excel(io.BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type for training")
        
        # Train model
        if task_type.lower() == 'classification':
            result = ml_pipeline.train_classification_model(df, target_column)
        elif task_type.lower() == 'regression':
            result = ml_pipeline.train_regression_model(df, target_column)
        else:
            raise HTTPException(status_code=400, detail="Task type must be 'classification' or 'regression'")
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model training error: {str(e)}")

@app.post("/predict")
async def make_prediction(request: PredictionRequest):
    """Make predictions using trained models"""
    try:
        prediction = ml_pipeline.make_prediction(request.model_name, request.input_data)
        return {
            "model_name": request.model_name,
            "input_data": request.input_data,
            "prediction": prediction,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/models")
async def list_models():
    """List all trained models"""
    try:
        summary = ml_pipeline.get_model_summary()
        return summary
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving models: {str(e)}")

@app.get("/conversation-stats")
async def get_conversation_stats():
    """Get conversation statistics"""
    if not assistant:
        raise HTTPException(status_code=503, detail="Assistant not initialized")
    
    try:
        stats = assistant.get_conversation_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving stats: {str(e)}")

@app.post("/process-url")
async def process_url(url: str = Form(...)):
    """Process content from a URL"""
    try:
        result = doc_processor.process_url(url)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"URL processing error: {str(e)}")

@app.get("/search-documents")
async def search_documents(query: str):
    """Search through processed documents"""
    try:
        results = doc_processor.search_documents(query)
        return {
            "query": query,
            "results": results,
            "total_results": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )