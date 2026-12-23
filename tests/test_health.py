import json
from pathlib import Path
import pytest
from PIL import Image
from model.health import screen
from utils import database as db
from utils.report_generator import outcome, csv_report, pdf_report


def test_defect_detections_override_screening(tmp_path):
    # Even an unavailable screening model cannot turn a located defect healthy.
    result = screen(Image.new('RGB',(32,32)), [{'category':'squat'}], tmp_path)
    assert result['label']=='Defect detected'


def test_absent_screening_never_claims_healthy(tmp_path):
    result=screen(Image.new('RGB',(32,32)),[],tmp_path)
    assert result['label']=='No detected defect; health unassessed'


@pytest.mark.parametrize('probabilities,label', [([.05,.95],'Healthy-looking (image screening)'),([.95,.05],'Defect suspected; type not localized'),([.5,.5],'Inconclusive; review required')])
def test_binary_screening_states(tmp_path,monkeypatch,probabilities,label):
    import torch
    import model.health as health
    (tmp_path/'health.pt').write_bytes(b'SOFTWARE FIXTURE')
    (tmp_path/'health_metadata.json').write_text(json.dumps({'names':['Defective','Non defective'],'checkpoint_sha256':'fixture','decision_threshold':.8}))
    class Model:
        def __call__(self,image):return torch.tensor([probabilities]).log()
    monkeypatch.setattr(health,'load_screening',lambda *args:Model())
    result=screen(Image.new('RGB',(32,32)),[],tmp_path)
    assert result['label']==label


def test_screening_persists_and_exports_without_fake_defect_boxes(tmp_path,result):
    database=tmp_path/'records.db';db.initialize(database)
    result['detections']=[]
    result['screening']={'label':'Healthy-looking (image screening)','confidence':.91,'model_hash':'screen-fixture'}
    identifier=db.save_inspection('software-fixture.png',.4,result,database)
    record=db.get_inspection(identifier,database)
    assert record['detections']==[] and record['screening']==result['screening']
    assert db.list_inspections(database)[0]['screening']==result['screening']
    assert outcome(record)=='Healthy-looking (image screening)'
    assert b'Healthy-looking' in csv_report(record)
    assert pdf_report(record).startswith(b'%PDF')
