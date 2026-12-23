"""Reports are built in memory from the selected persistent record."""
import csv
import io
import json
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from config import NOTICE


def outcome(record):
    if record["detections"]:
        return "Detections - human review required"
    screening = record.get("screening") or {}
    return screening.get("label", "No detections above selected threshold")


def safe_cell(value):
    # Spreadsheet programs interpret leading formula characters even in CSV cells.
    value = str(value)
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")) else value


def csv_report(record):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["inspection_id", "timestamp_utc", "filename", "outcome", "threshold", "model_sha256",
                     "inference_ms", "detection_number", "category", "confidence", "xyxy_pixels", "review_status", "note", "reviewed_at", "class_name_provenance", "screening_confidence", "screening_model_sha256"])
    items = record["detections"] or [{}]
    for number, item in enumerate(items, 1):
        writer.writerow([safe_cell(value) for value in [record["id"], record["timestamp"], record["filename"],
            outcome(record), record["threshold"], record["model_hash"], round(record["elapsed_ms"], 2),
            number if item else "", item.get("category", ""), item.get("confidence", ""),
            item.get("box", ""), item.get("status", ""), item.get("note", ""), item.get("reviewed_at") or "", record.get("label_note", ""),
            (record.get("screening") or {}).get("confidence", ""), (record.get("screening") or {}).get("model_hash", "")]])
    return buffer.getvalue().encode("utf-8-sig")


def pdf_report(record):
    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    def paragraph(value, style="BodyText"):
        # Standard PDF fonts cover Latin-1. Preserve full Unicode in the CSV export.
        text = str(value).encode("latin-1", "replace").decode("latin-1")
        return Paragraph(escape(text), styles[style])
    doc = SimpleDocTemplate(buffer, pagesize=(8.27 * inch, 11.69 * inch),
                            rightMargin=42, leftMargin=42, topMargin=38, bottomMargin=38)
    story = [paragraph("RAILGUARD | INSPECTION REPORT", "Title"), Spacer(1, 14)]
    for label, value in [("Inspection ID", record["id"]), ("Timestamp (UTC)", record["timestamp"]),
                         ("Image", record["filename"]), ("Outcome", outcome(record)),
                         ("Confidence threshold", f'{record["threshold"]:.0%}'),
                         ("Detection count", len(record["detections"])),
                         ("Inference time", f'{record["elapsed_ms"]:.1f} ms'),
                         ("Model SHA-256", record["model_hash"])]:
        story.append(paragraph(f"{label}: {value}"))
    story.extend([Spacer(1, 14), paragraph(NOTICE), Spacer(1, 14)])
    if record.get("label_note"):
        story.extend([paragraph(record["label_note"]), Spacer(1, 10)])
    screening = record.get("screening") or {}
    if screening.get("model_hash"):
        story.extend([paragraph(f'Condition screening: {screening["label"]}; model score {screening["confidence"]:.1%}. Screening model SHA-256: {screening["model_hash"]}'), Spacer(1, 10)])
    names = json.loads(record["model_names"])
    if names and all(name.startswith("Class ") and name[6:].isdigit() for name in names):
        story.extend([paragraph("Classes use the original numeric dataset IDs. Semantic defect names have not been assigned."), Spacer(1, 10)])
    image = Image(io.BytesIO(record["annotated"]))
    image._restrictSize(6.9 * inch, 3.5 * inch)
    story.extend([image, Spacer(1, 16)])
    if record["detections"]:
        rows = [[paragraph(x) for x in ["#", "Category", "Confidence", "Review"]]]
        for number, item in enumerate(record["detections"], 1):
            rows.append([paragraph(x) for x in [number, item["category"], f'{item["confidence"]:.1%}', item["status"]]])
        table = Table(rows, colWidths=[28, 178, 78, 174], repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                                   ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1"))]))
        story.append(table)
        for number, item in enumerate(record["detections"], 1):
            story.append(paragraph(f'{number}. Box (xyxy pixels): {item["box"]}. Review note: {item["note"] or "None"}'))
    else:
        story.append(paragraph("No defects were detected above the selected confidence threshold. This is not a safety clearance."))
    doc.build(story)
    return buffer.getvalue()
