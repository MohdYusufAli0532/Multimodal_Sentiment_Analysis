"""
History endpoints — list, detail, delete past analyses.
"""
from fastapi import APIRouter, HTTPException, Depends, Query
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from backend.database import get_db
from backend.database import crud
from backend.database.schemas import AnalysisOut, HistoryResponse
import logging
import traceback

router = APIRouter(prefix="/history", tags=["History"])
logger = logging.getLogger(__name__)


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
