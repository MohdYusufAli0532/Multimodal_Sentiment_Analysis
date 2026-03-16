"""
SQLAlchemy ORM models for persisting analysis results.
"""
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from backend.database import Base


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    modality = Column(String(20), nullable=False, index=True)       # text | audio | vision | fused | video
    sentiment = Column(String(50), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    input_preview = Column(String(300), default="")                 # first N chars of input or filename
    reasoning_json = Column(Text, default="[]")                     # JSON string of reasoning / math_breakdown
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)

    # One-to-many: fused / video analyses store per-modality sub-results
    sub_results = relationship("ModalityResult", back_populates="analysis", cascade="all, delete-orphan")


class ModalityResult(Base):
    __tablename__ = "modality_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False)
    modality = Column(String(20), nullable=False)
    sentiment = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)

    analysis = relationship("Analysis", back_populates="sub_results")
