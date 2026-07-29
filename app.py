from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from agent import AIAgent
import uvicorn
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

app = FastAPI(title="AI Agent with Web and Biodata Access API")

# Global AI Agent instance
ai_agent = None

class ChatRequest(BaseModel):
    question: str

@app.on_event("startup")
def startup_event():
    global ai_agent
    print("[INFO] Initializing AI Agent with Web and Biodata Access...")
    try:
        ai_agent = AIAgent()
        print("[SUCCESS] AI Agent Initialized Successfully!")
    except Exception as e:
        print(f"[ERROR] Critical Error Initializing AI Agent: {e}")

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    global ai_agent
    if not ai_agent:
        raise HTTPException(status_code=503, detail="AI Agent is not initialized.")
    try:
        answer = ai_agent.run_agent(request.question)
        return {"answer": answer}
    except Exception as e:
        print(f"Error during agent execution: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = "index.html"
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend file index.html not found.")
    
    with open(index_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    print("[INFO] Starting server at http://127.0.0.1:8000")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
