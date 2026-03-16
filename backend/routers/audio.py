from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from backend.src.models.audio_model import predict_audio_sentiment
from backend.database import get_db
from backend.database import crud
import logging

router = APIRouter(prefix="/analyze", tags=["Audio Analysis"])
logger = logging.getLogger(__name__)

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

        # Auto-save to database
        await crud.save_analysis(
            db,
            modality="audio",
            sentiment=sentiment,
            confidence=confidence,
            input_preview=file.filename or "audio_upload",
        )

        return AudioResponse(sentiment=sentiment, confidence=confidence)
    except Exception as e:
        logger.error(f"Error analyzing audio: {e}")
        raise HTTPException(status_code=500, detail=str(e))
