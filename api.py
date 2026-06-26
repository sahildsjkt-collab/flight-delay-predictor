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

@app.get("/atc")
def atc_status():
    """Live FAA ATC advisory status for EWR and connected hubs."""
    from atc_status import get_atc_status, format_atc_summary
    status = get_atc_status()
    return {
        "ewr_status":        status["ewr_status"],
        "ewr_avg_delay_min": status["ewr_avg_delay_min"],
        "ewr_reason":        status["ewr_reason"],
        "summary":           format_atc_summary(status),
        "hub_delays":        status["hub_delays"],
        "delay_multiplier":  status["delay_multiplier"],
        "any_active_gdp":    status["any_active_gdp"],
    }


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