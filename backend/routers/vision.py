from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from backend.src.models.vision_model import predict_vision_sentiment
from backend.database import get_db
from backend.database import crud
from PIL import Image
import io
import logging

router = APIRouter(prefix="/analyze", tags=["Vision Analysis"])
logger = logging.getLogger(__name__)

class VisionResponse(BaseModel):
    sentiment: str
    confidence: float

@router.post("/vision", response_model=VisionResponse)
async def analyze_vision(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image file")
    
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        sentiment, confidence = predict_vision_sentiment(image)

        # Auto-save to database
        await crud.save_analysis(
            db,
            modality="vision",
            sentiment=sentiment,
            confidence=confidence,
            input_preview=file.filename or "image_upload",
        )

        return VisionResponse(sentiment=sentiment, confidence=confidence)
    except Exception as e:
        logger.error(f"Error analyzing vision: {e}")
        raise HTTPException(status_code=500, detail=str(e))
