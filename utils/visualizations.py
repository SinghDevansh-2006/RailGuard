"""Summaries are computed from saved records, never from sample data."""
from collections import Counter
import pandas as pd


def summarize(inspections, detections):
    with_detections = sum(row["detection_count"] > 0 for row in inspections)
    return {"inspections": len(inspections), "defects": len(detections),
            "with_detections": with_detections, "without_detections": len(inspections) - with_detections,
            "pending": sum(row["status"] == "Pending review" for row in detections)}


def categories(detections):
    counts = Counter(row["category"] for row in detections)
    return pd.DataFrame(counts.most_common(), columns=["Category", "Detections"])


def trends(inspections):
    if not inspections:
        return pd.DataFrame(columns=["Date (UTC)", "Inspections", "Detections"])
    data = pd.DataFrame(inspections)
    data["Date (UTC)"] = pd.to_datetime(data["timestamp"], utc=True).dt.date
    return data.groupby("Date (UTC)").agg(Inspections=("id", "count"), Detections=("detection_count", "sum")).reset_index()


def queue_items(detections, threshold, first_categories):
    rows = []
    for detection in detections:
        item = dict(detection)
        if item["status"] != "Pending review":
            item["queue"] = "Reviewed"
            rank = 3
        elif item["confidence"] < threshold:
            item["queue"] = "Manual verification"
            rank = 2
        elif item["category"] in first_categories:
            item["queue"] = "Selected category first"
            rank = 0
        else:
            item["queue"] = "Initial review"
            rank = 1
        item["rank"] = rank
        rows.append(item)
    return sorted(rows, key=lambda x: (x["rank"], -x["confidence"], x["id"]))
