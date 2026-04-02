"""
CRUD helpers for the sentiment analysis database.
"""
import json
from typing import List, Optional
from datetime import datetime, timedelta, timezone
from sqlalchemy import select, func, delete as sa_delete, case
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from database.models import Analysis, ModalityResult


# ── Save ─────────────────────────────────────────────

async def save_analysis(
    db: AsyncSession,
    *,
    modality: str,
    sentiment: str,
    confidence: float,
    input_preview: str = "",
    full_input_text: str | None = None,
    input_file_path: str | None = None,
    reasoning: list | None = None,
    sub_results: list[dict] | None = None,
) -> Analysis:
    """Persist a single analysis (and optional sub-results for fused/video)."""
    entry = Analysis(
        modality=modality,
        sentiment=sentiment,
        confidence=confidence,
        input_preview=input_preview[:300],
        full_input_text=full_input_text,
        input_file_path=input_file_path,
        reasoning_json=json.dumps(reasoning or []),
    )
    if sub_results:
        for sr in sub_results:
            entry.sub_results.append(
                ModalityResult(
                    modality=sr["modality"],
                    sentiment=sr["sentiment"],
                    confidence=sr["confidence"],
                )
            )
    db.add(entry)
    await db.commit()
    await db.refresh(entry)
    return entry


# ── Read ─────────────────────────────────────────────

async def get_analyses(
    db: AsyncSession,
    *,
    skip: int = 0,
    limit: int = 50,
    modality: Optional[str] = None,
) -> tuple[List[Analysis], int]:
    """Return paginated list + total count."""
    q = select(Analysis).options(selectinload(Analysis.sub_results)).order_by(Analysis.created_at.desc())
    count_q = select(func.count(Analysis.id))

    if modality:
        q = q.where(Analysis.modality == modality)
        count_q = count_q.where(Analysis.modality == modality)

    total = (await db.execute(count_q)).scalar() or 0
    rows = (await db.execute(q.offset(skip).limit(limit))).scalars().all()
    return list(rows), total


async def get_analysis(db: AsyncSession, analysis_id: int) -> Optional[Analysis]:
    q = select(Analysis).options(selectinload(Analysis.sub_results)).where(Analysis.id == analysis_id)
    return (await db.execute(q)).scalar_one_or_none()


# ── Delete ───────────────────────────────────────────

async def delete_analysis(db: AsyncSession, analysis_id: int) -> bool:
    result = await db.execute(sa_delete(Analysis).where(Analysis.id == analysis_id))
    await db.commit()
    return result.rowcount > 0


# ── Update (label correction) ───────────────────────

VALID_EMOTION_LABELS = {"joy", "sadness", "anger", "fear", "surprise", "disgust"}

async def update_corrected_label(
    db: AsyncSession,
    analysis_id: int,
    correct_label: str,
) -> Analysis | None:
    """Set the user-corrected emotion label for gold-standard retraining data."""
    entry = await get_analysis(db, analysis_id)
    if not entry:
        return None
    entry.user_corrected_label = correct_label
    await db.commit()
    await db.refresh(entry)
    return entry


# ── Analytics ────────────────────────────────────────

async def get_summary_stats(db: AsyncSession) -> dict:
    total = (await db.execute(select(func.count(Analysis.id)))).scalar() or 0
    avg_conf = (await db.execute(select(func.avg(Analysis.confidence)))).scalar() or 0.0

    # Sentiment distribution
    sent_rows = (
        await db.execute(
            select(Analysis.sentiment, func.count(Analysis.id))
            .group_by(Analysis.sentiment)
        )
    ).all()

    # Modality distribution
    mod_rows = (
        await db.execute(
            select(Analysis.modality, func.count(Analysis.id))
            .group_by(Analysis.modality)
        )
    ).all()

    return {
        "total_analyses": total,
        "avg_confidence": round(float(avg_conf), 4),
        "sentiment_distribution": [{"sentiment": s, "count": c} for s, c in sent_rows],
        "modality_distribution": [{"modality": m, "count": c} for m, c in mod_rows],
    }


async def get_trend_data(db: AsyncSession, days: int = 30) -> list[dict]:
    """Daily sentiment counts for the last N days."""
    since = datetime.now(timezone.utc) - timedelta(days=days)

    # We'll bucket sentiments into positive / negative / neutral
    positive_labels = {"Positive", "Happy", "Joy", "Love", "Surprise", "Admiration", "Amusement",
                       "Approval", "Caring", "Desire", "Excitement", "Gratitude", "Optimism", "Pride", "Relief"}
    negative_labels = {"Negative", "Sad", "Sadness", "Anger", "Annoyance", "Disappointment",
                       "Disapproval", "Disgust", "Embarrassment", "Fear", "Grief", "Nervousness", "Remorse"}

    rows = (
        await db.execute(
            select(
                func.date(Analysis.created_at).label("day"),
                Analysis.sentiment,
                func.count(Analysis.id).label("cnt"),
            )
            .where(Analysis.created_at >= since)
            .group_by("day", Analysis.sentiment)
        )
    ).all()

    # Pivot into {date: {positive, negative, neutral}}
    pivot: dict[str, dict] = {}
    for day, sentiment, cnt in rows:
        d = str(day)
        if d not in pivot:
            pivot[d] = {"date": d, "positive": 0, "negative": 0, "neutral": 0}
        if sentiment in positive_labels:
            pivot[d]["positive"] += cnt
        elif sentiment in negative_labels:
            pivot[d]["negative"] += cnt
        else:
            pivot[d]["neutral"] += cnt

    return sorted(pivot.values(), key=lambda x: x["date"])


async def get_all_analyses(db: AsyncSession) -> List[Analysis]:
    """Return ALL analyses for export (no pagination)."""
    q = select(Analysis).options(selectinload(Analysis.sub_results)).order_by(Analysis.created_at.desc())
    return list((await db.execute(q)).scalars().all())
