"""RailGuard's workspace shares persistent inspection records across pages."""
import json
import pandas as pd
import streamlit as st
from config import MODEL_DIR, REVIEW_STATUSES
from model.predict import checkpoint_info, load_detector, predict, read_image
from utils import database as db
from utils.report_generator import csv_report, pdf_report, outcome
from utils.visualizations import summarize, categories, trends, queue_items

st.set_page_config(page_title="RailGuard | Inspection workspace", page_icon="🛤️", layout="wide")
from utils import ui

ui.apply_styles()

PAGES = ["Overview", "Image Inspection", "Inspection History", "Review Queue", "Analytics"]
PAGE_ALIASES = {
    "Detection Results": "Inspection History",
    "Inspection Reports": "Inspection History",
    "About Project": "Analytics",
}


def go(page):
    st.session_state["nav"] = page
    st.session_state["url_page"] = page
    st.query_params["page"] = page


def sync_navigation():
    go(st.session_state["nav"])


@st.cache_resource(show_spinner=False)
def cached_detector(checksum):
    return load_detector()


def metrics_cards(summary):
    columns = st.columns(4)
    for column, (label, key) in zip(columns, [("Total inspections", "inspections"), ("Detected objects", "defects"),
                                             ("With detections", "with_detections"), ("Pending human review", "pending")]):
        column.metric(label, summary[key])


def inspection_table(records):
    data = []
    for record in records:
        data.append({"Inspection": record["id"][:12], "Timestamp (UTC)": record["timestamp"],
                     "Image": record["filename"], "Objects": record["detection_count"],
                     "Categories": record["categories"] or "—",
                     "Outcome": "Review required" if record["detection_count"] else (record.get("screening") or {}).get("label", "No detections above threshold")})
    st.dataframe(pd.DataFrame(data), hide_index=True, use_container_width=True)


def select_record(records, key="record"):
    if not records:
        st.info("No completed inspections yet. Upload an image on the Image Inspection page to begin.")
        return None
    labels = {row["id"]: f'{row["timestamp"]} · {row["filename"]} · {row["id"][:8]}' for row in records}
    selected = st.selectbox("Select an inspection", list(labels), format_func=labels.get, key=key)
    record = db.get_inspection(selected)
    if record is None:
        st.info("This record was deleted. Select another inspection.")
    return record


def download_record(record):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button("Annotated PNG", record["annotated"], f'{record["id"]}.png', "image/png", use_container_width=True)
    with col2:
        st.download_button("Inspection CSV", csv_report(record), f'{record["id"]}.csv', "text/csv", use_container_width=True)
    with col3:
        st.download_button("Inspection PDF", pdf_report(record), f'{record["id"]}.pdf', "application/pdf", use_container_width=True)


def show_record(record):
    st.caption(f'INSPECTION {record["id"]} · UTC {record["timestamp"]}')
    st.subheader(record["filename"])
    col1, col2, col3 = st.columns(3)
    col1.metric("Detected objects", len(record["detections"]))
    col2.metric("Confidence threshold", f'{record["threshold"]:.0%}')
    col3.metric("Model call time", f'{record["elapsed_ms"]:.1f} ms')
    st.image(record["annotated"], caption="Saved annotated result · bounding boxes in original image pixels", use_container_width=True)
    if record["detections"]:
        rows = [{"#": index, "Category": item["category"], "Confidence": item["confidence"],
                 "Box [x1, y1, x2, y2]": str(item["box"]), "Review": item["status"], "Review note": item["note"]}
                for index, item in enumerate(record["detections"], 1)]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                     column_config={"Confidence": st.column_config.NumberColumn(format="%.3f")})
    else:
        screening = record.get("screening") or {}
        score = screening.get("confidence")
        suffix = f' · model score {score:.0%}' if score is not None else ""
        st.info(outcome(record) + suffix + ". Image screening is not a safety clearance.")
    with st.expander("Download inspection"):
        download_record(record)
    with st.expander("Inspection provenance"):
        st.write("Outcome:", outcome(record))
        st.write("Checkpoint SHA-256:", record["model_hash"])
        st.write("Model classes:", json.loads(record["model_names"]))
        if record.get("label_note"):
            st.write(record["label_note"])
        st.caption("Time measures the model call including preprocessing/postprocessing; it excludes report generation and database writes.")


def overview(records, detections, info, model_error):
    ui.hero()
    with st.container(key="landing-console"):
        with st.container(key="console-body"):
            inspect_page(info, model_error, landing=True)
    if records:
        with st.container(key="overview-body"):
            st.subheader("Recent inspections")
            metrics_cards(summarize(records, detections))
            inspection_table(records[:5])


def inspect_page(info, model_error, landing=False):
    if landing:
        st.subheader("Start a track inspection")
    else:
        st.title("Image Inspection")
    if model_error:
        st.warning(model_error)
    if info and info.get("label_semantics") == "numeric":
        st.info("Predictions use the original dataset IDs: Class 0, Class 1, and so on. Their defect names have not been assigned. The boxes and scores are real model outputs.")
    elif info and info.get("label_semantics") == "user_assigned":
        st.caption("Category names were assigned by the project user in original annotation-ID order.")
    elif info and info.get("label_semantics") == "project_assigned_visual":
        st.caption(info["class_name_note"])
    files = st.file_uploader("Railway inspection photographs", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                             help="JPEG or PNG; up to 15 MB and 20 megapixels per image; up to 20 images per batch.")
    default_confidence = float((info or {}).get("recommended_confidence", 0.20))
    default_confidence = min(0.95, max(0.05, round(default_confidence * 20) / 20))
    threshold = st.slider("Detection confidence threshold", 0.05, 0.95, default_confidence, 0.05,
                          help="Only predictions at or above this threshold are saved for review.")
    valid_files = []
    if len(files) > 20:
        st.error("Select at most 20 images per batch.")
    else:
        for file in files:
            try:
                image = read_image(file.getvalue(), file.name)
                valid_files.append(file)
                with st.expander(f"Preview · {file.name}", expanded=len(files) == 1):
                    st.image(image, caption=f"Original · {image.width} × {image.height} pixels", width=650)
            except ValueError as error:
                st.error(f"{file.name}: {error}")
    run = st.button("Run and save inspection" if len(valid_files) <= 1 else f"Inspect and save {len(valid_files)} images",
                    key="run-inspection", type="primary", disabled=not valid_files or not info or len(files) > 20)
    if run:
        completed = []
        try:
            with st.spinner("Loading the railway detector…"):
                detector, metadata = cached_detector(info["checkpoint_sha256"])
            progress = st.progress(0)
            for index, file in enumerate(valid_files):
                try:
                    with st.spinner(f"Inspecting {file.name}…"):
                        image = read_image(file.getvalue(), file.name)
                        result = predict(image, detector, metadata, threshold)
                        filename = "".join(c for c in file.name.replace("\\", "/").split("/")[-1] if c.isprintable())[:180]
                        inspection_id = db.save_inspection(filename, threshold, result)
                        completed.append(inspection_id)
                    condition = (result.get("screening") or {}).get("label", "Review required")
                    st.success(f'{file.name}: {len(result["detections"])} detections. {condition}. Inspection saved.')
                    original, annotated = st.columns(2)
                    original.image(image, caption="Original", use_container_width=True)
                    annotated.image(result["annotated"], caption="Annotated result", use_container_width=True)
                except Exception as error:
                    st.error(f"{file.name}: inspection failed and was not saved. {error}")
                progress.progress((index + 1) / len(valid_files))
            if completed:
                st.session_state["last_batch"] = completed
                st.button("Open saved inspections", on_click=go, args=("Inspection History",))
        except Exception as error:
            st.error(f"Cannot load the detector. Check the local trained checkpoint and installed dependencies. {error}")


def history_page(records):
    st.title("Inspection Records")
    if not records:
        st.info("Saved inspections will appear here after you inspect an image.")
        return
    query = st.text_input("Search filename, category, or inspection ID").strip().lower()
    outcome_filter = st.selectbox("Outcome", ["All", "With detections", "Without detections"])
    filtered = [r for r in records if query in f'{r["filename"]} {r["categories"]} {r["id"]}'.lower()]
    if outcome_filter != "All":
        filtered = [r for r in filtered if bool(r["detection_count"]) == (outcome_filter == "With detections")]
    if not filtered:
        st.info("No inspections match these filters.")
        return
    record = select_record(filtered, "history_record")
    if record:
        show_record(record)
        with st.expander("Delete this inspection"):
            agreed = st.checkbox("Delete this inspection, its annotated image, and all associated review decisions.")
            if st.button("Delete selected inspection", disabled=not agreed):
                db.delete_inspection(record["id"])
                st.rerun()


def inspection_bar_chart(data, category, count, color, horizontal=False):
    category_axis = {"field": category, "type": "ordinal", "axis": {"grid": False}}
    count_axis = {"field": count, "type": "quantitative", "axis": {"grid": True, "tickMinStep": 1}}
    x_axis, y_axis = (count_axis, category_axis) if horizontal else (category_axis, count_axis)
    st.vega_lite_chart(data, {
        "mark": {"type": "bar", "color": color, "tooltip": True},
        "encoding": {"x": x_axis, "y": y_axis},
        "params": [{"name": "zoom", "select": "interval", "bind": "scales"}],
    }, use_container_width=True)


def analytics_page(records, detections):
    st.title("Inspection Analytics")
    st.caption("Operational counts from saved model predictions. These are not ground-truth defect or safety measurements.")
    summary = summarize(records, detections)
    metrics_cards(summary)
    if not records:
        st.info("Complete an inspection to begin building your analytics dashboard.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Detected category distribution")
        counts = categories(detections)
        if len(counts):
            inspection_bar_chart(counts, "Category", "Detections", "#e8742c", horizontal=True)
            st.caption(f'Most frequently detected: {counts.iloc[0]["Category"]} ({counts.iloc[0]["Detections"]} objects).')
        else:
            st.info("No objects have been detected in the saved inspections.")
    with right:
        st.subheader("Inspection outcomes")
        outcomes = pd.DataFrame({"Outcome": ["With detections", "Without detections"],
                                 "Inspections": [summary["with_detections"], summary["without_detections"]]})
        inspection_bar_chart(outcomes, "Outcome", "Inspections", "#28466d")
    st.subheader("Inspection trend over time")
    st.vega_lite_chart(trends(records), {
        "transform": [{"fold": ["Inspections", "Detections"], "as": ["Series", "Count"]}],
        "mark": {"type": "line", "point": True, "tooltip": True},
        "encoding": {
            "x": {"field": "Date (UTC)", "type": "temporal", "scale": {"type": "utc"}, "axis": {"grid": False}},
            "y": {"field": "Count", "type": "quantitative", "axis": {"grid": True, "tickMinStep": 1}},
            "color": {"field": "Series", "type": "nominal", "legend": {"orient": "bottom", "title": None},
                      "scale": {"domain": ["Inspections", "Detections"], "range": ["#28466d", "#e8742c"]}},
        },
        "params": [{"name": "zoom", "select": "interval", "bind": "scales"}],
    }, use_container_width=True)
    st.caption("Counts include predictions later rejected by reviewers. Review decisions are shown separately below.")
    if detections:
        status_counts = pd.Series([d["status"] for d in detections]).value_counts().rename_axis("Review status").reset_index(name="Objects")
        st.dataframe(status_counts, hide_index=True, use_container_width=True)


def review_page(detections):
    st.title("Maintenance Review Queue")
    if not detections:
        st.info("No detected objects are available for review. Saved predictions will appear here.")
        return
    status = st.selectbox("Review status", REVIEW_STATUSES + ["All"])
    with st.expander("Queue ordering"):
        threshold = st.slider("Initial review confidence cutoff", 0.05, 0.95, 0.70, 0.05, key="review_cutoff")
        first = st.multiselect("Prioritize categories", sorted({d["category"] for d in detections}))
        st.caption("Confidence and category only change the review order.")
    items = queue_items(detections, threshold, first)
    if status != "All":
        items = [r for r in items if r["status"] == status]
    if not items:
        st.info("No detections match this review status.")
        return
    labels = {r["id"]: f'#{r["id"]} · {r["category"]} · {r["confidence"]:.0%} · {r["filename"]}' for r in items}
    selected = st.selectbox("Detection to review", list(labels), format_func=labels.get)
    row = next(r for r in items if r["id"] == selected)
    record = db.get_inspection(row["inspection_id"])
    if record is None:
        st.info("This inspection was deleted. Refresh to continue.")
        return
    left, right = st.columns([1.5, 1])
    left.image(record["annotated"], caption=f'Inspection {record["id"][:12]} · all saved detections numbered', use_container_width=True)
    number = next(i for i, d in enumerate(record["detections"], 1) if d["id"] == selected)
    with right:
        st.subheader(f'Detection {number}: {row["category"]}')
        st.write(f'Confidence: {row["confidence"]:.1%}')
        status_key = f"review_status_{selected}"
        note_key = f"review_note_{selected}"

        def save_review():
            db.review_detection(selected, st.session_state[status_key], st.session_state[note_key])

        with st.form(f"review_form_{selected}"):
            st.selectbox("Review decision", REVIEW_STATUSES, index=REVIEW_STATUSES.index(row["status"]), key=status_key)
            st.text_area("Reviewer note", value=row["note"], max_chars=2000, key=note_key)
            st.form_submit_button("Save review decision", type="primary", on_click=save_review)


def model_details(info):
    if info:
        st.write(info["architecture"] + " detects " + ", ".join(info["names"]) + ".")
    st.link_button("RSD-YOLO dataset", "https://github.com/camellia6497/RSD-YOLO-Dataset")
    st.caption("These metrics describe the dataset splits below. The detector can miss defects in photographs from other sites or viewpoints.")
    for split, title in [("val", "Validation results"), ("test", "Held-out test results")]:
        st.markdown(f"**{title}**")
        path = MODEL_DIR / f"{split}_metrics.json"
        if not info or not path.is_file():
            st.info(f"No verified {split} evaluation results are available.")
            continue
        try:
            report = json.loads(path.read_text())
            if report["checkpoint_sha256"] != info["checkpoint_sha256"] or report["dataset_signature"] != info["dataset_signature"]:
                st.warning("Stored metrics belong to a different model or dataset and are not displayed.")
                continue
            st.dataframe(pd.DataFrame([{key: report[key] for key in ["split", "precision", "recall", "map50", "map50_95"]}]), hide_index=True)
            st.dataframe(pd.DataFrame(report["per_class"]), hide_index=True, use_container_width=True)
        except (ValueError, KeyError, OSError) as error:
            st.warning(f"Cannot read stored evaluation: {error}")


def main():
    db.initialize()
    try:
        info, model_error = checkpoint_info(), None
    except (ValueError, OSError) as error:
        info, model_error = None, str(error)
    requested = st.query_params.get("page", "Overview")
    destination = PAGE_ALIASES.get(requested, requested)
    if st.session_state.get("nav") not in PAGES or requested != st.session_state.get("url_page"):
        st.session_state["nav"] = destination if destination in PAGES else "Overview"
        st.session_state["url_page"] = requested
    with st.container(key="site-header"):
        logo, navigation, status = st.columns([1.3, 4.5, 1], vertical_alignment="center")
        with logo:
            ui.brand()
        with navigation:
            page = st.radio("Workspace", PAGES, key="nav", format_func=ui.NAV_LABELS.get,
                            horizontal=True, label_visibility="collapsed", on_change=sync_navigation)
        with status:
            label = "● Model ready" if info else "○ Training required"
            st.markdown(f'<div class="site-status"><span>{label}</span><small>LOCAL INSPECTION WORKSPACE</small></div>', unsafe_allow_html=True)
    records = db.list_inspections()
    detections = db.list_detections()
    if page == "Overview":
        overview(records, detections, info, model_error)
    else:
        with st.container(key="page-content"):
            if page == "Image Inspection":
                inspect_page(info, model_error)
            elif page == "Inspection History":
                history_page(records)
            elif page == "Analytics":
                analytics_page(records, detections)
                with st.expander("Model details and evaluation", expanded=requested == "About Project"):
                    model_details(info)
            elif page == "Review Queue":
                review_page(detections)
    ui.footer()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        st.error(f"RailGuard could not complete this action: {error}")
        st.info("Check local storage permissions and installed dependencies, then reload. Existing completed inspections remain in SQLite.")
