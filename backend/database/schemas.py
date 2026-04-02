"""
Pydantic schemas for database I/O — used by history, analytics, and export routers.
"""
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


# ── History ──────────────────────────────────────────

class SubResultOut(BaseModel):
    modality: str
    sentiment: str
    confidence: float

    model_config = {"from_attributes": True}

class AnalysisOut(BaseModel):
    id: int
    modality: str
    sentiment: str
    confidence: float
    input_preview: str
    full_input_text: Optional[str] = None
    input_file_path: Optional[str] = None
    reasoning_json: str
    user_corrected_label: Optional[str] = None
    created_at: datetime
    sub_results: List[SubResultOut] = []

    model_config = {"from_attributes": True}


class CorrectionRequest(BaseModel):
    correct_label: str


class HistoryResponse(BaseModel):
    items: List[AnalysisOut]
    total: int


# ── Analytics ────────────────────────────────────────

class SentimentCount(BaseModel):
    sentiment: str
    count: int

class ModalityCount(BaseModel):
    modality: str
    count: int

class AnalyticsSummary(BaseModel):
    total_analyses: int
    avg_confidence: float
    sentiment_distribution: List[SentimentCount]
    modality_distribution: List[ModalityCount]


class TrendPoint(BaseModel):
    date: str
    positive: int = 0
    negative: int = 0
    neutral: int = 0
