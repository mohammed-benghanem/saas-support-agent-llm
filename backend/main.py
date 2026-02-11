import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.schema import TicketRequest, TicketAnalysis
from backend.model_service import SupportAgentModel

ADAPTER_DIR = os.getenv("ADAPTER_DIR", "outputs/qwen25-3b-saas-support-qlora-v2")

app = FastAPI(title="SaaS Support Agent API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model: SupportAgentModel | None = None

@app.on_event("startup")
def startup():
    global model
    model = SupportAgentModel(adapter_dir=ADAPTER_DIR)

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/analyze-ticket", response_model=TicketAnalysis)
def analyze_ticket(req: TicketRequest):
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        result = model.analyze(req.ticket_text, tier=req.customer_tier or "pro")
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
