"""
SQLAlchemy ORM models for persisting analysis results.
"""
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, ForeignKey, LargeBinary
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from database import Base


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    modality = Column(String(20), nullable=False, index=True)       # text | audio | vision | fused | video
    sentiment = Column(String(50), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    input_preview = Column(String(300), default="")                 # first N chars of input or filename
    full_input_text = Column(Text, nullable=True)                   # complete input text (for retraining)
    input_file_path = Column(String(500), nullable=True)            # saved file path for audio/image/video inputs
    reasoning_json = Column(Text, default="[]")                     # JSON string of reasoning / math_breakdown
    user_corrected_label = Column(String(50), nullable=True)        # human-corrected sentiment for gold-standard data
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
