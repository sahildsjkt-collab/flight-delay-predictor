# schemas.py  ── minor: added Optional for explanations, tighter types
from typing import List, Optional
from pydantic import BaseModel, Field


class FlightRequest(BaseModel):
    airline:     str = Field(..., example="UA")
    destination: str = Field(..., example="LAX")
    date:        str = Field(..., example="2026-06-01")
    time:        str = Field(..., example="08:30")


class WeatherResponse(BaseModel):
    temp:       float
    wind:       float
    precip:     float
    visibility: float
    severity:   float


class FeatureSnapshot(BaseModel):
    hour:    int
    minute:  int
    weekday: int


class Explanation(BaseModel):
    feature: str
    value:   float
    impact:  float


class FlightResponse(BaseModel):
    probability:  float
    final_risk:   float
    risk:         str                          # LOW | MEDIUM | HIGH
    weather:      WeatherResponse
    features:     FeatureSnapshot
    explanations: List[Explanation] = []