from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
from config import DB_PATH
from utils import database as db

APP = Path(__file__).resolve().parents[1] / "app.py"
PAGES = ["Overview", "Image Inspection", "Inspection History", "Analytics", "Review Queue"]


@pytest.fixture(autouse=True)
def isolated_app_storage():
    # Run pytest with RAILGUARD_DATA_DIR pointing to disposable test storage.
    assert "test" in str(DB_PATH.parent), "Set RAILGUARD_DATA_DIR to an isolated test directory."
    db.initialize()
    for record in db.list_inspections():
        db.delete_inspection(record["id"])


@pytest.mark.parametrize("page", PAGES)
def test_empty_pages_and_missing_model(page):
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.radio[0].set_value(page).run()
    assert not app.exception and not app.error
    if page == "Image Inspection":
        assert app.warning and app.button[0].disabled


@pytest.mark.parametrize("page", PAGES)
def test_populated_pages(page, result):
    db.save_inspection("test-fixture.png", 0.4, result)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.radio[0].set_value(page).run()
    assert not app.exception and not app.error


def test_review_save_and_history_delete(result):
    inspection = db.save_inspection("test-fixture.png", 0.4, result)
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.radio[0].set_value("Review Queue").run()
    app.selectbox[2].set_value("Requires further inspection")
    app.text_area[0].set_value("Please inspect on site")
    app.button[0].click().run()
    assert not app.error and not app.exception
    assert db.get_inspection(inspection)["detections"][0]["status"] == "Requires further inspection"
    app.radio[0].set_value("Inspection History").run()
    app.checkbox[0].check().run()
    next(b for b in app.button if b.label == "Delete selected inspection").click().run()
    assert not app.error and not app.exception and db.get_inspection(inspection) is None


@pytest.mark.parametrize("bookmark", ["Detection Results", "Inspection Reports", "Inspection History"])
def test_direct_page_links_and_top_navigation(bookmark):
    app = AppTest.from_file(str(APP), default_timeout=20)
    app.query_params["page"] = bookmark
    app.run()
    assert app.radio[0].value == "Inspection History"
    assert app.title[0].value == "Inspection Records"
    app.radio[0].set_value("Analytics").run()
    assert app.query_params["page"] == ["Analytics"]
    assert app.title[0].value == "Inspection Analytics"
    assert not app.error and not app.exception


def test_healthy_screening_result_visible_in_existing_result_page(result):
    result['detections']=[]
    result['screening']={'label':'Healthy-looking (image screening)','confidence':.91,'model_hash':'software-fixture'}
    db.save_inspection('healthy-software-fixture.png',.4,result)
    app=AppTest.from_file(str(APP),default_timeout=20).run()
    app.radio[0].set_value('Inspection History').run()
    assert not app.error and not app.exception
    assert any('Healthy-looking' in item.value for item in app.info)


def test_inspection_default_matches_validated_operating_point():
    app=AppTest.from_file(str(APP),default_timeout=20).run()
    app.radio[0].set_value('Image Inspection').run()
    assert app.slider[0].value==0.20
