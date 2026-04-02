from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from typing import Optional
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from src.models.fused_model import predict_fused_sentiment
from database import get_db
from database import crud
from PIL import Image
import io
import os
import uuid
import logging

router = APIRouter(prefix="/analyze", tags=["Fused Analysis"])
logger = logging.getLogger(__name__)

AUDIO_UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads", "audio")
IMAGE_UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads", "image")
os.makedirs(AUDIO_UPLOAD_DIR, exist_ok=True)
os.makedirs(IMAGE_UPLOAD_DIR, exist_ok=True)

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
        saved_file_paths = []
        if text:
            preview_parts.append(f"text: {text[:80]}")
        if audio_file and audio_bytes:
            preview_parts.append(f"audio: {audio_file.filename}")
            ext = os.path.splitext(audio_file.filename or "audio.wav")[1] or ".wav"
            saved_name = f"{uuid.uuid4().hex}{ext}"
            saved_path = os.path.join(AUDIO_UPLOAD_DIR, saved_name)
            with open(saved_path, "wb") as f:
                f.write(audio_bytes)
            saved_file_paths.append(saved_path)
        if image_file:
            preview_parts.append(f"image: {image_file.filename}")
            # Re-read image bytes for saving (image_bytes exists from earlier read)
            img_ext = os.path.splitext(image_file.filename or "image.jpg")[1] or ".jpg"
            img_saved_name = f"{uuid.uuid4().hex}{img_ext}"
            img_saved_path = os.path.join(IMAGE_UPLOAD_DIR, img_saved_name)
            with open(img_saved_path, "wb") as f:
                f.write(image_bytes)
            saved_file_paths.append(img_saved_path)

        await crud.save_analysis(
            db,
            modality="fused",
            sentiment=sentiment,
            confidence=confidence,
            input_preview=" | ".join(preview_parts),
            full_input_text=text,
            input_file_path=";".join(saved_file_paths) if saved_file_paths else None,
            reasoning=math_breakdown,
            sub_results=sub_results if sub_results else None,
        )

        return FusedResponse(sentiment=sentiment, confidence=confidence, reasoning=reasoning, math_breakdown=math_breakdown)
    except Exception as e:
        logger.error(f"Error analyzing fused input: {e}")
        raise HTTPException(status_code=500, detail=str(e))
