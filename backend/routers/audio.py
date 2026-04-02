from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from src.models.audio_model import predict_audio_sentiment
from database import get_db
from database import crud
import logging
import os
import uuid

router = APIRouter(prefix="/analyze", tags=["Audio Analysis"])
logger = logging.getLogger(__name__)

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads", "audio")
os.makedirs(UPLOAD_DIR, exist_ok=True)

class AudioResponse(BaseModel):
    sentiment: str
    confidence: float

@router.post("/audio", response_model=AudioResponse)
async def analyze_audio(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    if not file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="File must be an audio file")
    
    try:
        audio_bytes = await file.read()
        sentiment, confidence = predict_audio_sentiment(audio_bytes)

        # Save uploaded file for retraining
        ext = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
        saved_name = f"{uuid.uuid4().hex}{ext}"
        saved_path = os.path.join(UPLOAD_DIR, saved_name)
        with open(saved_path, "wb") as f:
            f.write(audio_bytes)

        # Auto-save to database
        await crud.save_analysis(
            db,
            modality="audio",
            sentiment=sentiment,
            confidence=confidence,
            input_preview=file.filename or "audio_upload",
            input_file_path=saved_path,
        )

        return AudioResponse(sentiment=sentiment, confidence=confidence)
    except Exception as e:
        logger.error(f"Error analyzing audio: {e}")
        raise HTTPException(status_code=500, detail=str(e))

