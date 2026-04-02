from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from src.models.text_model import predict_text_sentiment
from database import get_db
from database import crud
import logging

router = APIRouter(prefix="/analyze", tags=["Text Analysis"])
logger = logging.getLogger(__name__)

class TextRequest(BaseModel):
    text: str

class TextResponse(BaseModel):
    sentiment: str
    confidence: float
    reasoning: list = []

@router.post("/text", response_model=TextResponse)
async def analyze_text(request: TextRequest, db: AsyncSession = Depends(get_db)):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        sentiment, confidence, reasoning = predict_text_sentiment(request.text)

        # Auto-save to database
        await crud.save_analysis(
            db,
            modality="text",
            sentiment=sentiment,
            confidence=confidence,
            input_preview=request.text[:200],
            full_input_text=request.text,
            reasoning=reasoning,
        )

        return TextResponse(sentiment=sentiment, confidence=confidence, reasoning=reasoning)
    except Exception as e:
        logger.error(f"Error analyzing text: {e}")
        raise HTTPException(status_code=500, detail=str(e))
