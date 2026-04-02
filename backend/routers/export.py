"""
Export endpoints — download history as CSV or PDF.
"""
import csv
import io
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from database import get_db
from database import crud

router = APIRouter(prefix="/export", tags=["Export"])


@router.get("/csv")
async def export_csv(db: AsyncSession = Depends(get_db)):
    analyses = await crud.get_all_analyses(db)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Modality", "Sentiment", "Confidence", "Input Preview", "Full Input Text", "Corrected Label", "Created At"])

    for a in analyses:
        writer.writerow([
            a.id,
            a.modality,
            a.sentiment,
            round(a.confidence, 4),
            a.input_preview,
            a.full_input_text or "",
            a.user_corrected_label or "",
            a.created_at.isoformat() if a.created_at else "",
        ])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sentiment_history.csv"},
    )


@router.get("/pdf")
async def export_pdf(db: AsyncSession = Depends(get_db)):
    from fpdf import FPDF

    analyses = await crud.get_all_analyses(db)
    stats = await crud.get_summary_stats(db)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Title
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Sentiment Analysis Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(4)

    # Summary Section
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Total Analyses: {stats['total_analyses']}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Average Confidence: {stats['avg_confidence']:.2%}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # Sentiment Distribution
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Sentiment Distribution", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for item in stats["sentiment_distribution"]:
        pdf.cell(0, 6, f"  {item['sentiment']}: {item['count']}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # History Table
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Analysis History", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 9)
    col_widths = [15, 25, 30, 25, 65, 35]
    headers = ["ID", "Modality", "Sentiment", "Confidence", "Input", "Date"]
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 7, h, border=1)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8)
    for a in analyses[:200]:  # Cap at 200 rows for PDF
        pdf.cell(col_widths[0], 6, str(a.id), border=1)
        pdf.cell(col_widths[1], 6, a.modality, border=1)
        pdf.cell(col_widths[2], 6, a.sentiment[:18], border=1)
        pdf.cell(col_widths[3], 6, f"{a.confidence:.2%}", border=1)
        pdf.cell(col_widths[4], 6, (a.input_preview or "")[:40], border=1)
        pdf.cell(col_widths[5], 6, a.created_at.strftime("%Y-%m-%d %H:%M") if a.created_at else "", border=1)
        pdf.ln()

    pdf_bytes = pdf.output()
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=sentiment_report.pdf"},
    )
