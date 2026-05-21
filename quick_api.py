from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
import pandas as pd
import io
from smart_assistant import SmartAssistant
from ml_analyzer import MLAnalyzer

app = FastAPI(title="Smart AI API", description="Lightweight AI Assistant API", version="1.0.0")

# Initialize components
assistant = SmartAssistant()
ml_analyzer = MLAnalyzer()

class ChatRequest(BaseModel):
    message: str

class PredictRequest(BaseModel):
    model_name: str
    input_data: dict

@app.get("/")
def root():
    return {
        "message": "Smart AI Assistant API",
        "endpoints": ["/chat", "/analyze", "/train", "/predict", "/health"]
    }

@app.get("/health")
def health():
    return {"status": "healthy", "assistant": "ready"}

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        response = assistant.generate_response(request.message)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze")
def analyze_text(request: ChatRequest):
    try:
        sentiment = assistant.analyze_sentiment(request.message)
        keywords = assistant.extract_keywords(request.message)
        intent = assistant.detect_intent(request.message)
        
        return {
            "text": request.message,
            "sentiment": sentiment,
            "keywords": keywords,
            "intent": intent,
            "word_count": len(request.message.split())
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_model(file: UploadFile = File(...), target_column: str = "target"):
    try:
        content = await file.read()
        df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        
        results = ml_analyzer.train_model(df, target_column)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
def predict(request: PredictRequest):
    try:
        result = ml_analyzer.predict(request.model_name, request.input_data)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
def get_stats():
    try:
        chat_stats = assistant.get_stats()
        return {
            "chat_stats": chat_stats,
            "models_trained": len(ml_analyzer.models)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)