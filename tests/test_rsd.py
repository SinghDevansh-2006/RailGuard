import json
import random
import zipfile
from pathlib import Path
import pytest
import yaml
from PIL import Image
from config import DATASET_INFO, DATASET_ID, DATASET_NAMES
from model.prepare_rsd import prepare_rsd, extract_checked
from model.predict import sha256, checkpoint_info


def fixture_archive(tmp_path):
    source = tmp_path / 'fixture'
    rng = random.Random(81)
    for split in ['train', 'val', 'test']:
        for category in range(3):
            image = source / 'images' / split / f'{category}.png'
            label = source / 'labels' / split / f'{category}.txt'
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            Image.frombytes('RGB', (64, 64), bytes(rng.randrange(256) for _ in range(64*64*3))).save(image)
            label.write_text(f'{category} 0.5 0.5 0.2 0.2\n')
    (source / 'data.yaml').write_text(yaml.safe_dump({'train':'/publisher/train','val':'/publisher/val','test':'/publisher/test','nc':3,'names':DATASET_NAMES}))
    archive = tmp_path / 'source.zip'
    def pack():
        with zipfile.ZipFile(archive, 'w') as zipped:
            for path in source.rglob('*'):
                if path.is_file(): zipped.write(path,path.relative_to(tmp_path))
    pack()
    profile = dict(DATASET_INFO, archive_sha256=sha256(archive), image_count=9)
    return source, archive, profile, pack


def test_source_annotations_preserved_and_changed_preparation_rejected(tmp_path):
    source, archive, profile, _ = fixture_archive(tmp_path)
    destination = tmp_path / 'prepared'
    config = prepare_rsd(archive, destination, profile)
    value = yaml.safe_load(config.read_text())
    assert value['names'] == DATASET_NAMES
    assert value['label_semantics'] == 'publisher_supplied'
    assert value['dataset_id'] == DATASET_ID
    manifest = json.loads((destination/'manifest.json').read_text())
    assert len(manifest) == 9
    for row in manifest:
        assert sha256(destination/row['prepared_image']) == row['image_sha256']
        label = (destination/row['prepared_image'].replace('images/','labels/')).with_suffix('.txt')
        assert sha256(label) == row['label_sha256']
    assert prepare_rsd(archive,destination,profile) == config
    label.write_text('0 0.5 0.5 0.3 0.3\n')
    with pytest.raises(ValueError,match='changed'):
        prepare_rsd(archive,destination,profile)


def test_wrong_archive_checksum_rejected(tmp_path):
    _, archive, profile, _ = fixture_archive(tmp_path)
    profile['archive_sha256'] = '0'*64
    with pytest.raises(ValueError,match='checksum'):
        prepare_rsd(archive,tmp_path/'prepared',profile)
    assert not (tmp_path/'prepared').exists()


def test_guessed_names_rejected(tmp_path):
    _, archive, profile, _ = fixture_archive(tmp_path)
    profile['names'] = ['invented','names','here']
    with pytest.raises(ValueError,match='No class names were assigned'):
        prepare_rsd(archive,tmp_path/'prepared',profile)


def test_archive_path_traversal_rejected(tmp_path):
    archive=tmp_path/'unsafe.zip'
    with zipfile.ZipFile(archive,'w') as zipped:zipped.writestr('../escape.txt','bad')
    with pytest.raises(ValueError,match='Unsafe'):
        extract_checked(archive,tmp_path/'extracted')
    assert not (tmp_path/'escape.txt').exists()


def test_duplicate_component_kept_together_without_deleting_samples(tmp_path):
    source,archive,profile,pack=fixture_archive(tmp_path)
    import shutil
    shutil.copy2(source/'images/train/0.png',source/'images/val/copy.png')
    shutil.copy2(source/'labels/train/0.txt',source/'labels/val/copy.txt')
    pack()
    profile.update(archive_sha256=sha256(archive),image_count=10)
    destination=tmp_path/'prepared'
    prepare_rsd(archive,destination,profile)
    report=json.loads((destination/'preparation.json').read_text())
    assert report['audit_passed'] and report['image_count']==10
    assert report['moved_images']
    rows=json.loads((destination/'manifest.json').read_text())
    matching=[r for r in rows if r['source_image'] in ['images/train/0.png','images/val/copy.png']]
    assert len(matching)==2 and len({r['prepared_split'] for r in matching})==1


def test_prior_dataset_checkpoint_rejected(tmp_path):
    weights=tmp_path/'best.pt'; weights.write_bytes(b'test-only fixture')
    metadata=tmp_path/'metadata.json'
    value={'task':'detect','names':['old name'],'dataset_id':'previous','checkpoint_sha256':sha256(weights), 'dataset_signature':'fixture', 'imgsz':64, 'architecture':'YOLOv8n'}
    metadata.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='older or different dataset'):
        checkpoint_info(weights,metadata)
    value.update(names=DATASET_NAMES,dataset_id=DATASET_ID)
    metadata.write_text(json.dumps(value))
    assert checkpoint_info(weights,metadata)['names']==DATASET_NAMES


@pytest.mark.parametrize('candidate_map50,candidate_f1,expected', [(0.70, 0.70, 'candidate'), (0.50, 0.70, 'baseline'), (0.70, 0.50, 'baseline'), (0.63, 0.70, 'baseline')])
def test_different_architecture_comparison_preserves_better_model(tmp_path, monkeypatch, candidate_map50, candidate_f1, expected):
    import sys
    from types import SimpleNamespace
    import model.train as train
    from model.dataset import audit_dataset
    _, archive, profile, _ = fixture_archive(tmp_path)
    data = prepare_rsd(archive, tmp_path/'data', profile)
    audit = audit_dataset(data)
    baseline_dir = tmp_path/'baseline'; baseline_dir.mkdir()
    weights=baseline_dir/'best.pt'; weights.write_bytes(b'BASELINE SOFTWARE FIXTURE')
    baseline={'task':'detect','names':DATASET_NAMES,'dataset_id':DATASET_ID,
              'dataset_signature':audit['signature'],'checkpoint_sha256':sha256(weights),
              'imgsz':640,'architecture':'YOLOv8n','run_dir':str(tmp_path/'old-run')}
    (baseline_dir/'metadata.json').write_text(json.dumps(baseline))
    calls=[]
    class Detector:
        def __init__(self,path):
            self.path=str(path);self.task='detect';self.names=dict(enumerate(DATASET_NAMES))
        def val(self,**kwargs):
            calls.append((self.path,kwargs['imgsz'],kwargs['split']))
            score=0.61 if Path(self.path)==weights else candidate_map50
            import numpy as np
            return SimpleNamespace(box=SimpleNamespace(map50=score,map=0.30,px=np.array([0.05,0.20,0.95]),f1_curve=np.array([[0.2,0.61 if Path(self.path)==weights else candidate_f1,0.0]])))
        def train(self,**kwargs):
            assert self.path=='yolov8s.pt'
            best=tmp_path/'candidate.pt';best.write_bytes(b'CANDIDATE SOFTWARE FIXTURE')
            self.trainer=SimpleNamespace(best=best)
    monkeypatch.setitem(sys.modules,'ultralytics',SimpleNamespace(YOLO=Detector,__version__='test fixture'))
    monkeypatch.setattr(train,'ROOT',tmp_path)
    monkeypatch.setattr(train,'MODEL_PATH',tmp_path/'registered/best.pt')
    monkeypatch.setattr(train,'METADATA_PATH',tmp_path/'registered/metadata.json')
    monkeypatch.setattr(sys,'argv',['train','--data',str(data),'--size','s','--imgsz','800',
                                    '--compare-weights',str(weights),'--selection-metric','map50','--epochs','1',
                                    '--minimum-map-gain','0.03','--minimum-f1-gain','0.03'])
    train.main()
    report=json.loads((tmp_path/'registered/improvement.json').read_text())
    info=json.loads(train.METADATA_PATH.read_text())
    assert report['selected']==expected and report['test_used_for_selection'] is False
    assert all(split=='val' for _,_,split in calls)
    assert calls[0][1]==640 and calls[-1][1]==800
    if expected=='candidate':
        assert info['architecture']=='YOLOv8s' and info['imgsz']==800
        assert info['pretrained_source']=='yolov8s.pt (COCO)'
        assert info['initial_checkpoint_sha256'] is None
        assert train.MODEL_PATH.read_bytes()==b'CANDIDATE SOFTWARE FIXTURE'
    else:
        assert info==baseline
        assert train.MODEL_PATH.read_bytes()==weights.read_bytes()
