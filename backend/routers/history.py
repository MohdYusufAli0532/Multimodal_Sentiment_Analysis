"""
History endpoints — list, detail, delete past analyses.
"""
from fastapi import APIRouter, HTTPException, Depends, Query
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from database import get_db
from database import crud
from database.schemas import AnalysisOut, HistoryResponse, CorrectionRequest
from database.crud import VALID_EMOTION_LABELS
import logging
import traceback

router = APIRouter(prefix="/history", tags=["History"])
logger = logging.getLogger(__name__)


@router.patch("/{analysis_id}/correct", response_model=AnalysisOut)
async def correct_label(
    analysis_id: int,
    body: CorrectionRequest,
    db: AsyncSession = Depends(get_db),
):
    """Allow users to correct a prediction, creating gold-standard training data."""
    label = body.correct_label.strip().lower()
    if label not in VALID_EMOTION_LABELS:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid label '{body.correct_label}'. Must be one of: {', '.join(sorted(VALID_EMOTION_LABELS))}",
        )
    try:
        entry = await crud.update_corrected_label(db, analysis_id, label)
        if not entry:
            raise HTTPException(status_code=404, detail="Analysis not found")
        return AnalysisOut.model_validate(entry)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Label correction error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("", response_model=HistoryResponse)
async def list_history(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    modality: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    try:
        items, total = await crud.get_analyses(db, skip=skip, limit=limit, modality=modality)
        return HistoryResponse(
            items=[AnalysisOut.model_validate(a) for a in items],
            total=total,
        )
    except Exception as e:
        logger.error(f"History list error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{analysis_id}", response_model=AnalysisOut)
async def get_history_detail(analysis_id: int, db: AsyncSession = Depends(get_db)):
    try:
        entry = await crud.get_analysis(db, analysis_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Analysis not found")
        return AnalysisOut.model_validate(entry)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"History detail error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{analysis_id}")
async def delete_history_entry(analysis_id: int, db: AsyncSession = Depends(get_db)):
    try:
        deleted = await crud.delete_analysis(db, analysis_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Analysis not found")
        return {"ok": True}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"History delete error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))
