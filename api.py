# api.py  ── FIXED: error handling, 422 details surfaced, health check
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from schemas import FlightRequest, FlightResponse
from service import predict_flight

app = FastAPI(title="Flight Risk API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"status": "running", "version": "2.0"}


@app.get("/health")
def health():
    """Quick liveness probe."""
    return {"ok": True}


@app.post("/predict", response_model=FlightResponse)
def predict(payload: FlightRequest):
    try:
        result = predict_flight(payload.dict())
        return result
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact missing — run main.py first. ({exc})",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.exception_handler(Exception)
async def generic_handler(request, exc):
    return JSONResponse(status_code=500, content={"detail": str(exc)})