from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from typing import Optional
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from backend.src.models.fused_model import predict_fused_sentiment
from backend.database import get_db
from backend.database import crud
from PIL import Image
import io
import logging

router = APIRouter(prefix="/analyze", tags=["Fused Analysis"])
logger = logging.getLogger(__name__)

class FusedResponse(BaseModel):
    sentiment: str
    confidence: float
    details: Optional[dict] = None
    reasoning: list = []
    math_breakdown: list = []

@router.post("/fused", response_model=FusedResponse)
async def analyze_fused(
    text: Optional[str] = Form(None),
    audio_file: Optional[UploadFile] = File(None),
    image_file: Optional[UploadFile] = File(None),
    db: AsyncSession = Depends(get_db),
):
    if not any([text, audio_file, image_file]):
        raise HTTPException(status_code=400, detail="At least one input (text, audio, or image) must be provided")
    
    try:
        audio_bytes = None
        if audio_file:
            audio_bytes = await audio_file.read()
            
        image = None
        if image_file:
            image_bytes = await image_file.read()
            image = Image.open(io.BytesIO(image_bytes))
            
        sentiment, confidence, reasoning, math_breakdown = predict_fused_sentiment(
            text=text,
            audio_bytes=audio_bytes,
            image=image
        )

        # Build sub-results from math_breakdown
        sub_results = []
        for entry in math_breakdown:
            sub_results.append({
                "modality": entry.get("modality", "").lower(),
                "sentiment": entry.get("original_sentiment", "Unknown"),
                "confidence": entry.get("confidence", 0) / 100.0,
            })

        # Auto-save to database
        preview_parts = []
        if text:
            preview_parts.append(f"text: {text[:80]}")
        if audio_file:
            preview_parts.append(f"audio: {audio_file.filename}")
        if image_file:
            preview_parts.append(f"image: {image_file.filename}")

        await crud.save_analysis(
            db,
            modality="fused",
            sentiment=sentiment,
            confidence=confidence,
            input_preview=" | ".join(preview_parts),
            reasoning=math_breakdown,
            sub_results=sub_results if sub_results else None,
        )

        return FusedResponse(sentiment=sentiment, confidence=confidence, reasoning=reasoning, math_breakdown=math_breakdown)
    except Exception as e:
        logger.error(f"Error analyzing fused input: {e}")
        raise HTTPException(status_code=500, detail=str(e))
