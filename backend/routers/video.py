from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Dict, Optional
from sqlalchemy.ext.asyncio import AsyncSession
import logging
import os
import uuid

from src.models.text_model import predict_text_sentiment
from src.models.audio_model import predict_audio_sentiment
from src.models.vision_model import predict_vision_sentiment
from src.utils.preprocessing import (
    extract_frames_from_video,
    extract_audio_from_video,
    transcribe_audio
)
from src.config.settings import SENTIMENT_UNIFICATION
from database import get_db
from database import crud

router = APIRouter(prefix="/analyze", tags=["Video Max Fusion"])
logger = logging.getLogger(__name__)

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads", "video")
os.makedirs(UPLOAD_DIR, exist_ok=True)

class ModalityResult(BaseModel):
    sentiment: str
    confidence: float
    details: Optional[str] = None
    reasoning: list = []

class VideoResponse(BaseModel):
    video_sentiment: str
    video_confidence: float
    modalities: Dict[str, ModalityResult]
    frames_analyzed: int
    transcription: str
    math_breakdown: list = []

@router.post("/video", response_model=VideoResponse)
async def analyze_video(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    if not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="File must be a video file")
    
    try:
        video_bytes = await file.read()
        results = {}
        
        # 1. Audio and Text Analysis
        logger.info("Extracting audio from video...")
        audio_bytes = extract_audio_from_video(video_bytes)
        
        if audio_bytes:
            audio_sentiment, audio_conf = predict_audio_sentiment(audio_bytes)
            results["audio"] = ModalityResult(sentiment=audio_sentiment, confidence=audio_conf)
            
            transcription = transcribe_audio(audio_bytes)
            if transcription and transcription.strip():
                text_sentiment, text_conf, text_reasoning = predict_text_sentiment(transcription)
                results["text"] = ModalityResult(
                    sentiment=text_sentiment, 
                    confidence=text_conf,
                    details=transcription,
                    reasoning=text_reasoning
                )
            else:
                transcription = ""
        else:
            transcription = ""
            
        # 2. Vision Analysis (Frame-based)
        logger.info("Extracting frames from video...")
        frames = extract_frames_from_video(video_bytes, max_frames=5)
        
        vision_results = []
        if frames:
            for frame in frames:
                s, c = predict_vision_sentiment(frame)
                vision_results.append((s, c))
            
            sentiment_counts = {}
            for s, c in vision_results:
                if s not in sentiment_counts:
                    sentiment_counts[s] = 0.0
                sentiment_counts[s] += c
            
            best_vision_sentiment = max(sentiment_counts.items(), key=lambda x: x[1])[0]
            winning_confs = [c for s, c in vision_results if s == best_vision_sentiment]
            avg_vision_conf = sum(winning_confs) / len(winning_confs) if winning_confs else 0.0
            
            results["vision"] = ModalityResult(sentiment=best_vision_sentiment, confidence=avg_vision_conf)
            
        # 3. Fusion Logic
        weights = {"text": 0.3, "audio": 0.35, "vision": 0.35}
        
        final_scores = {}
        total_weight_used = 0.0
        math_breakdown = []
        
        for modality, result in results.items():
            s = result.sentiment
            c = result.confidence
            w = weights.get(modality, 0.33)
            
            unified_s = SENTIMENT_UNIFICATION.get(s, "Neutral")
            
            if unified_s not in final_scores:
                final_scores[unified_s] = 0.0
                
            contribution = c * w
            final_scores[unified_s] += contribution
            total_weight_used += w
            
            math_breakdown.append({
                "modality": modality.capitalize(),
                "original_sentiment": s.capitalize(),
                "confidence": round(c * 100, 1),
                "weight": w,
                "contribution": round(contribution * 100, 1),
                "maps_to": unified_s
            })
            
        if final_scores:
            final_sentiment = max(final_scores.items(), key=lambda x: x[1])[0]
            final_confidence = final_scores[final_sentiment] / (total_weight_used if total_weight_used > 0 else 1.0)
            final_confidence = min(final_confidence, 1.0)
        else:
            final_sentiment = "Unknown"
            final_confidence = 0.0

        # Auto-save to database
        sub_results = []
        for modality_name, result in results.items():
            sub_results.append({
                "modality": modality_name,
                "sentiment": result.sentiment,
                "confidence": result.confidence,
            })

        # Save uploaded file for retraining
        ext = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
        saved_name = f"{uuid.uuid4().hex}{ext}"
        saved_path = os.path.join(UPLOAD_DIR, saved_name)
        with open(saved_path, "wb") as f:
            f.write(video_bytes)

        await crud.save_analysis(
            db,
            modality="video",
            sentiment=final_sentiment,
            confidence=final_confidence,
            input_preview=file.filename or "video_upload",
            input_file_path=saved_path,
            reasoning=math_breakdown,
            sub_results=sub_results if sub_results else None,
        )

        return VideoResponse(
            video_sentiment=final_sentiment,
            video_confidence=final_confidence,
            modalities=results,
            frames_analyzed=len(frames) if frames else 0,
            transcription=transcription,
            math_breakdown=math_breakdown
        )

    except Exception as e:
        logger.error(f"Error analyzing video: {e}")
        raise HTTPException(status_code=500, detail=str(e))
