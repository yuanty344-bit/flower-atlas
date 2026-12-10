"""第二轮补图：先锁定审核及独立测试划分，验证集选模型，最后统一评估。"""
import argparse
import hashlib
import json
import random
import time
import torch
from torch import nn
from torchvision import transforms
from PIL import Image, ImageOps
from flowers import ROOT
from backbones import build_backbone, WEIGHTS
from training.train import scores

RUN = ROOT/'reports/targeted-round2'
DATA = ROOT/'data/targeted-round2'
BASE = ROOT/'checkpoints/convnext_tiny-102-targeted.pt'
DEST = ROOT/'checkpoints/convnext_tiny-102-round2.pt'
TARGETS = [51, 96, 43, 30, 88]

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path): return json.loads(path.read_text(encoding='utf-8'))
def save(name, obj): (RUN/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def rows():
    review = read(RUN/'review.json')
    candidates = {r['index']:r for r in read(RUN/'candidates.json')['rows']}
    train = [candidates[i] for i in review['train_indices']]
    test = [candidates[i] for i in review['test_indices']]
    assert set(review['train_indices']).isdisjoint(review['test_indices'])
    assert {r['observer_id'] for r in train}.isdisjoint(r['observer_id'] for r in test)
    old = read(ROOT/'reports/targeted-supplement/candidates.json')['rows']
    assert {r['observer_id'] for r in old}.isdisjoint(r['observer_id'] for r in test)
    for row in train+test: assert digest(ROOT/row['file']) == row['sha256']
    return train, test

def features():
    if (DATA/'features.pt').exists(): raise SystemExit('Features locked')
    import torch_directml
    index=next(i for i in range(torch_directml.device_count()) if '780M' in torch_directml.device_name(i))
    device=torch_directml.device(index)
    torch.set_num_threads(4); torch.manual_seed(42); random.seed(42)
    train, test = rows(); state=torch.load(BASE, weights_only=True)
    model,_=build_backbone('convnext_tiny');model.load_state_dict(state['backbone']);model.eval().requires_grad_(False)
    official=WEIGHTS['convnext_tiny'].transforms()
    aug=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.7,1),interpolation=official.interpolation),transforms.RandomHorizontalFlip(),transforms.ColorJitter(brightness=.15,contrast=.15,saturation=.15),transforms.ToTensor(),transforms.Normalize(official.mean,official.std)])
    with Image.open(ROOT/train[0]['file']) as im: probe=official(im.convert('RGB')).unsqueeze(0)
    with torch.no_grad(): reference=model(probe);model.to(device);actual=model(probe.to(device)).cpu()
    assert torch.allclose(reference,actual,atol=.02,rtol=.005)
    start=time.perf_counter()
    def extract(items, transform, views):
        xs=[];ys=[]
        with torch.no_grad():
            for view in range(views):
                for offset in range(0,len(items),4):
                    batch=[]
                    for row in items[offset:offset+4]:
                        with Image.open(ROOT/row['file']) as im: batch.append(transform(ImageOps.exif_transpose(im).convert('RGB')))
                        ys.append(row['label'])
                    xs.append(model(torch.stack(batch).to(device)).cpu())
                print('extracted view',view+1,'images',len(items),flush=True)
        return torch.cat(xs),torch.tensor(ys)
    # Test features are cached without predicting them. Training never loads this file.
    torch.save(extract(train,aug,3),DATA/'features.pt')
    torch.save(extract(test,official,1),DATA/'external-test.pt')
    save('features.json',dict(device=torch_directml.device_name(index).rstrip('\x00'),train_images=len(train),test_images=len(test),seconds=time.perf_counter()-start,max_cpu_gpu_error=float((reference-actual).abs().max()),review_sha256=digest(RUN/'review.json'),base_sha256=digest(BASE)))

def logits(state,x):
    head=nn.Linear(768,102);head.load_state_dict(state['head'])
    with torch.no_grad(): return head((x-state['mean'])/state['std'])

def train():
    if DEST.exists() or (RUN/'selection.json').exists(): raise SystemExit('Training locked')
    torch.set_num_threads(2); train_rows,_=rows(); base=torch.load(BASE,weights_only=True)
    meta=read(RUN/'features.json')
    assert meta['review_sha256']==digest(RUN/'review.json') and meta['base_sha256']==digest(BASE)
    prefix=ROOT/'data'/f'features-comparison-convnext_tiny-{base["signature"]}'
    parts=[torch.load(str(prefix)+'-train3.pt',weights_only=True),torch.load(ROOT/'data'/f'features-supplement-{base["supplement_signature"]}.pt',weights_only=True),torch.load(ROOT/'data/targeted-supplement/features.pt',weights_only=True),torch.load(DATA/'features.pt',weights_only=True)]
    assert parts[-1][1].tolist()==[r['label'] for r in train_rows]*3
    x=torch.cat([p[0] for p in parts]);y=torch.cat([p[1] for p in parts])
    vx,vy=torch.load(str(prefix)+'-val.pt',weights_only=True)
    target=torch.isin(vy,torch.tensor(TARGETS)-1)
    ce=nn.CrossEntropyLoss();bl=logits(base,vx)
    baseline=dict(**scores(bl,vy),loss=float(ce(bl,vy)),target_correct=int((bl.argmax(1)[target]==vy[target]).sum()))
    save('config.json',dict(seed=42,epochs=160,lr=.005,weight_decay=.05,batch=64,targets=TARGETS,new_train_images=len(train_rows),all_train_originals=len(y)//3,baseline=baseline,base_sha256=digest(BASE),review_sha256=digest(RUN/'review.json'),selection_rule='Best validation Top1 then loss; accept only if overall validation improves and five-target correct count does not decline. Test is evaluated once after selection. No hyperparameter search.',adoption_rule='Validation selection must pass; official Top1 and independent external Top1 must not decline; all five official target classes must not decline. Otherwise retain current website model.'))
    mean=x.mean(0);std=x.std(0).clamp_min(.01);x=(x-mean)/std
    torch.manual_seed(42);head=nn.Linear(768,102);opt=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.05)
    loss_fn=nn.CrossEntropyLoss(weight=1/torch.bincount(y,minlength=102).float())
    best=(-1.,-float('inf'));history=[];start=time.perf_counter()
    for epoch in range(1,161):
        for ids in torch.randperm(len(y)).split(64):
            opt.zero_grad();loss=loss_fn(head(x[ids]),y[ids]);loss.backward();opt.step()
        with torch.no_grad(): out=head((vx-mean)/std);metric=scores(out,vy);vl=float(ce(out,vy))
        history.append(dict(epoch=epoch,val_loss=vl,**metric))
        if (metric['top1'],-vl)>best:
            best=(metric['top1'],-vl);best_epoch=epoch;weights={k:v.detach().clone() for k,v in head.state_dict().items()}
        if epoch%40==0:print('epoch',epoch,'val',metric['top1'],flush=True)
    candidate={**base,'head':weights,'mean':mean,'std':std,'best_epoch':best_epoch,'validation_top1':best[0],'validation_loss':-best[1],'round2_count':len(train_rows),'method':'Frozen ConvNeXt + round2 reviewed supplement weighted head'}
    out=logits(candidate,vx);target_correct=int((out.argmax(1)[target]==vy[target]).sum())
    selected=best>(baseline['top1'],-baseline['loss']) and target_correct>=baseline['target_correct']
    torch.save(candidate,DEST);save('history.json',history)
    result=dict(candidate=DEST.name,selected_by_validation=selected,best_epoch=best_epoch,validation_top1=best[0],validation_loss=-best[1],target_correct=target_correct,target_total=int(target.sum()),training_seconds=time.perf_counter()-start,checkpoint_sha256=digest(DEST),test_evaluated=False)
    save('selection.json',result);print(json.dumps(result),flush=True)

def evaluate():
    if (RUN/'metrics.json').exists():raise SystemExit('Evaluation locked')
    torch.set_num_threads(2);selection=read(RUN/'selection.json');config=read(RUN/'config.json')
    assert digest(DEST)==selection['checkpoint_sha256'] and digest(BASE)==config['base_sha256']
    assert digest(RUN/'review.json')==config['review_sha256']
    base=torch.load(BASE,weights_only=True);new=torch.load(DEST,weights_only=True)
    assert all(torch.equal(v,new['backbone'][k]) for k,v in base['backbone'].items())
    def compare(x,y):
        a=logits(base,x);b=logits(new,x);ap=a.argmax(1);bp=b.argmax(1)
        per=[]
        for label in sorted(y.unique().tolist()):
            mask=y==label;per.append(dict(flower_id=label+1,total=int(mask.sum()),before=int((ap[mask]==label).sum()),after=int((bp[mask]==label).sum())))
        from sklearn.metrics import confusion_matrix
        return dict(before=scores(a,y),after=scores(b,y),corrected=int(((ap!=y)&(bp==y)).sum()),regressed=int(((ap==y)&(bp!=y)).sum()),per_class=per,confusion_matrix=confusion_matrix(y.numpy(),bp.numpy(),labels=list(range(102))).tolist(),predictions_before=ap.tolist(),predictions_after=bp.tolist(),labels=y.tolist())
    x,y=torch.load(ROOT/'data'/f'features-comparison-convnext_tiny-{base["signature"]}-test.pt',weights_only=True)
    official=compare(x,y)
    x,y=torch.load(DATA/'external-test.pt',weights_only=True)
    _,test_rows=rows();assert y.tolist()==[r['label'] for r in test_rows]
    external=compare(x,y);external['indices']=[r['index'] for r in test_rows]
    adopt=selection['selected_by_validation'] and official['after']['top1']>=official['before']['top1'] and external['after']['top1']>=external['before']['top1'] and all(r['after']>=r['before'] for r in official['per_class'] if r['flower_id'] in TARGETS)
    report=dict(official=official,external=external,adopt=adopt,checkpoint_sha256=selection['checkpoint_sha256'],test=official['after'],confusion_matrix=official['confusion_matrix'],note='Oxford test is a repeatedly inspected development comparison. External photos are newly held out by observer, limited to five target classes, and are not a 102-class real-world estimate.')
    save('metrics.json',report)
    print(json.dumps(dict(adopt=adopt,official_before=official['before'],official_after=official['after'],external_before=external['before'],external_after=external['after'],targets=[r for r in official['per_class'] if r['flower_id'] in TARGETS],external_classes=external['per_class'])),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['features','train','evaluate']);args=parser.parse_args();globals()[args.phase]()
