"""Train a frozen pretrained CNN plus linear head on publisher-labeled condition images."""
import argparse
import csv
import io
import json
import random
import re
import zipfile
from collections import defaultdict, Counter
from pathlib import Path
import imagehash
from PIL import Image
from config import ROOT, MODEL_DIR
from model.predict import sha256
from model.health import build_classifier, transform_image

ARCHIVE_SHA = 'f7823a1f5b4bbfc2177b7dc5f355899f0556cd7afc4cd38bca9e19ea64da0164'
SOURCE = 'https://www.kaggle.com/datasets/gpiosenka/railway-track-fault-detection-resized-224-x-224'
NAMES = ['Defective', 'Non defective']


def prepare(archive, destination):
    if sha256(archive) != ARCHIVE_SHA:
        raise ValueError('Use the verified Kaggle resized RTFD version 2 archive.')
    with zipfile.ZipFile(archive) as z:
        rows = list(csv.DictReader(io.StringIO(z.read('rails.csv').decode())))
        assert len(rows) == 384 and sorted({r['labels'] for r in rows}) == NAMES
        parent=list(range(len(rows))); hashes=[];pixels={};sessions={}
        def find(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]];i=parent[i]
            return i
        def join(i,j):
            a,b=find(i),find(j);parent[max(a,b)]=min(a,b)
        for i,row in enumerate(rows):
            data=z.read(row['filepaths'])
            with Image.open(io.BytesIO(data)) as im:
                im.load();im=im.convert('RGB');h=int(str(imagehash.dhash(im)),16)
                for j,old in enumerate(hashes):
                    if bin(h^old).count('1')<=3:join(i,j)
                hashes.append(h)
            digest=__import__('hashlib').sha256(data).hexdigest()
            if digest in pixels:
                j=pixels[digest]
                if rows[j]['labels']!=row['labels']:raise ValueError('Conflicting labels for identical image.')
                join(i,j)
            pixels[digest]=i
            # Filename minute blocks plus visual similarity are heuristics, not site IDs.
            match=re.search(r'IMG_(\d{8})_(\d{4})\d{2}',row['filepaths'])
            if match:
                key=match.groups()
                if key in sessions:join(i,sessions[key])
                sessions[key]=i
        groups=defaultdict(list)
        for i in range(len(rows)):groups[find(i)].append(i)
        groups=list(groups.values());best=None
        # Choose class-balanced group counts, without using model scores.
        for seed in range(42,142):
            shuffled=list(groups);random.Random(seed).shuffle(shuffled)
            n=len(shuffled);assignment={}
            for k,group in enumerate(shuffled):
                split='train' if k<int(n*.70) else 'val' if k<int(n*.85) else 'test'
                for i in group:assignment[i]=split
            counts=Counter((assignment[i],r['labels']) for i,r in enumerate(rows))
            if min(counts[s,c] for s in ['train','val','test'] for c in NAMES)<5:continue
            score=sum(abs(counts[s,c]/192-ratio) for s,ratio in [('train',.70),('val',.15),('test',.15)] for c in NAMES)
            if best is None or score<best[0]:best=(score,assignment,seed)
        if best is None:raise ValueError('Unable to make grouped splits with both source classes.')
        assignment=best[1];manifest=[]
        for i,row in enumerate(rows):
            target=destination/assignment[i]/row['labels']/f'{i:04d}.jpg';target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(row['filepaths']))
            manifest.append({'path':str(target),'source':row['filepaths'],'label':NAMES.index(row['labels']),
                             'split':assignment[i],'group':find(i),'sha256':sha256(target)})
    return manifest,best[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--destination',type=Path,default=ROOT/'dataset/health')
    args=parser.parse_args()
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights
    torch.manual_seed(42);torch.set_num_threads(4)
    rows,split_seed=prepare(args.archive,args.destination)
    model=build_classifier(MobileNet_V3_Small_Weights.DEFAULT).eval()
    for p in model.features.parameters():p.requires_grad=False
    transform=transform_image();features=[]
    with torch.inference_mode():
        for start in range(0,len(rows),16):
            batch=torch.stack([transform(Image.open(r['path']).convert('RGB')) for r in rows[start:start+16]])
            x=model.features(batch).mean(dim=(2,3));features.append(torch.nn.functional.normalize(x,dim=1).clone())
    features=torch.cat(features).clone();targets=torch.tensor([r['label'] for r in rows])
    index={s:torch.tensor([i for i,r in enumerate(rows) if r['split']==s]) for s in ['train','val','test']}
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=.05,weight_decay=.01)
    loss_fn=torch.nn.CrossEntropyLoss()
    best_loss=float('inf');best_state=None;stale=0;history=[]
    for epoch in range(200):
        optimizer.zero_grad();loss=loss_fn(model.head(features[index['train']]),targets[index['train']]);loss.backward();optimizer.step()
        with torch.no_grad():val_loss=float(loss_fn(model.head(features[index['val']]),targets[index['val']]))
        history.append({'epoch':epoch+1,'train_loss':float(loss.detach()),'val_loss':val_loss})
        if val_loss<best_loss-1e-6:
            best_loss=val_loss;best_state={k:v.detach().clone() for k,v in model.state_dict().items()};stale=0
        else:stale+=1
        if stale>=20:break
    model.load_state_dict(best_state);model.eval();report={}
    with torch.inference_mode():
        for split,ids in index.items():
            probs=model.head(features[ids]).softmax(1);pred=probs.argmax(1);actual=targets[ids]
            matrix=[[int(((actual==a)&(pred==p)).sum()) for p in range(2)] for a in range(2)]
            healthy=(probs[:,1]>=.8);faulty=actual==0
            report[split]={'images':len(ids),'accuracy':float((pred==actual).float().mean()),'confusion_matrix_actual_rows':matrix,
                           'healthy_calls_at_0_8':int(healthy.sum()),'defective_called_healthy':int((healthy&faulty).sum()),'non_defective_images':int((actual==1).sum())}
    MODEL_DIR.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),MODEL_DIR/'health.pt')
    metadata={'architecture':'MobileNetV3-small frozen ImageNet features + linear binary head','names':NAMES,'source':SOURCE,
              'source_version':2,'source_archive_sha256':ARCHIVE_SHA,'license':'CC BY-SA 4.0 per Kaggle catalog',
              'checkpoint_sha256':sha256(MODEL_DIR/'health.pt'),'decision_threshold':.8,'seed':42,'split_seed':split_seed,
              'epochs_linear_head':len(history),'selected_by':'validation cross entropy','metrics':report,
              'limitations':['All non-defective source photos share one capture date. Generalization to new sites is not established.',
                             'Minute-block and visual-similarity grouping reduce detected overlap but do not prove site/sequence independence.',
                             'Dataset classes are image-level Defective/Non defective; no healthy bounding boxes or new defect types are claimed.',
                             'Softmax scores are uncalibrated. This prototype is not a safety certification.']}
    (MODEL_DIR/'health_metadata.json').write_text(json.dumps(metadata,indent=2))
    (args.destination/'manifest.json').write_text(json.dumps(rows,indent=2))
    (args.destination/'history.json').write_text(json.dumps(history,indent=2))
    print(json.dumps(metadata,indent=2),flush=True)


if __name__=='__main__':main()
