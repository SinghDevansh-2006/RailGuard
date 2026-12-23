"""Run in the user's GPU-enabled Jupyter kernel; candidates stay isolated until accepted."""
import os
import sys
import json
import shutil
import hashlib
import subprocess
from pathlib import Path
import torch

SOURCE = Path(__file__).resolve().parent
CURRENT = SOURCE
DATA = CURRENT / 'dataset/rsd_yolo/data.yaml'
WORK = SOURCE / 'experiments/recovery'
BASELINE = WORK / 'baseline'
CANDIDATE = WORK / 'candidate'
PHASE1 = WORK / 'phase1'
DEVICE = '0' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else None
if DEVICE is None:
    raise RuntimeError('No usable GPU in this kernel. Use the local Jupyter kernel that previously printed MPS, or a CUDA notebook. CPU training will not start accidentally.')
if '--minimum-map-gain' not in (SOURCE / 'model/train.py').read_text():
    raise RuntimeError('Use the updated recovery application code.')
assert DATA.is_file(), 'Keep the prepared dataset in the existing Downloads/RailGuard folder.'
for folder in [BASELINE, CANDIDATE, PHASE1]:folder.mkdir(parents=True, exist_ok=True)

def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()

for name in ['best.pt','metadata.json','val_metrics.json','test_metrics.json']:
    source=CURRENT/'model'/name
    if source.is_file() and not (BASELINE/name).exists():shutil.copy2(source,BASELINE/name)
reference=json.loads((BASELINE/'metadata.json').read_text())
assert digest(BASELINE/'best.pt')==reference['checkpoint_sha256']
environment=dict(os.environ, RAILGUARD_MODEL_DIR=str(CANDIDATE))

def run(module,*arguments):
    subprocess.run([sys.executable,'-m',module,*map(str,arguments)],cwd=SOURCE,env=environment,check=True)

print('GPU:',DEVICE,'Baseline preserved:',reference['checkpoint_sha256'],flush=True)
print('Training YOLOv8s at native 416 resolution. This is a new model, not another nano warm start. It can take hours; progress gives the actual speed.',flush=True)
# The frozen-backbone phase initializes the new detection head with less backward compute.
if not (PHASE1/'metadata.json').exists():
    run('model.train','--data',DATA,'--size','s','--imgsz',416,'--epochs',8,
        '--batch',4,'--device',DEVICE,'--lr0',0.001,'--freeze',10,'--patience',8)
    for name in ['best.pt','metadata.json']:shutil.copy2(CANDIDATE/name,PHASE1/name)
# Unfreeze and compare against the immutable completed nano model on validation only.
run('model.train','--data',DATA,'--size','s','--imgsz',416,'--epochs',32,
    '--batch',4,'--device',DEVICE,'--lr0',0.0003,'--freeze',0,'--patience',8,
    '--initial-weights',PHASE1/'best.pt','--compare-weights',BASELINE/'best.pt',
    '--selection-metric','map50','--minimum-map-gain',0.03,'--minimum-f1-gain',0.03)
selection=json.loads((CANDIDATE/'improvement.json').read_text())
print(json.dumps(selection,indent=2),flush=True)
if selection['selected']!='candidate':
    print('NOT ACCEPTED: gains did not meet both validation requirements. Your running application and original model are unchanged.',flush=True)
else:
    run('model.evaluate','--data',DATA,'--split','val','--device',DEVICE,'--batch',4)
    backup=CURRENT/'recovery_backups'/reference['checkpoint_sha256'][:12]
    backup.mkdir(parents=True,exist_ok=True)
    for name in ['best.pt','metadata.json','val_metrics.json','test_metrics.json','improvement.json']:
        old=CURRENT/'model'/name
        if old.is_file() and not (backup/name).exists():shutil.copy2(old,backup/name)
    for name in ['best.pt','metadata.json','val_metrics.json','improvement.json']:
        shutil.copy2(CANDIDATE/name,CURRENT/'model'/name)
        shutil.copy2(CANDIDATE/name,SOURCE/'model'/name)
    app=CURRENT/'app.py';text=app.read_text()
    old='threshold = st.slider("Detection confidence threshold", 0.05, 0.95, 0.40, 0.05)'
    replacement='threshold = st.slider("Detection confidence threshold", 0.05, 0.95, float((info or {}).get("recommended_confidence", 0.20)), 0.05)'
    if old in text:
        if not (backup/'app.py').exists():shutil.copy2(app,backup/'app.py')
        app.write_text(text.replace(old,replacement))
    print('ACCEPTED and installed. Restart Streamlit. Original files remain in:',backup,flush=True)
    print('The old test metrics no longer match this new checkpoint and will not display. A final test benchmark is still required; do not tune against it.',flush=True)
