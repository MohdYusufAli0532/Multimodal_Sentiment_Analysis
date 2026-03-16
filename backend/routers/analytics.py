"""
Analytics endpoints — summary stats and daily trends.
"""
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from backend.database import get_db
from backend.database import crud
from backend.database.schemas import AnalyticsSummary, TrendPoint
from typing import List

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/summary", response_model=AnalyticsSummary)
async def get_summary(db: AsyncSession = Depends(get_db)):
    stats = await crud.get_summary_stats(db)
    return AnalyticsSummary(**stats)


@router.get("/trends", response_model=List[TrendPoint])
async def get_trends(
    days: int = Query(30, ge=1, le=365),
    db: AsyncSession = Depends(get_db),
):
    data = await crud.get_trend_data(db, days=days)
    return [TrendPoint(**d) for d in data]
