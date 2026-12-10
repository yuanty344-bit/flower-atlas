"""三类定向补图：GPU提特征，CPU训练轻量分类头，先锁定验证选择再测试。"""
import argparse,hashlib,json,random,time
import torch
from torch import nn
from torchvision import transforms
from PIL import Image,ImageOps
from flowers import ROOT,FLOWERS
from backbones import build_backbone,WEIGHTS
from training.train import scores
RUN=ROOT/'reports/targeted-supplement'
BASE=ROOT/'checkpoints/convnext_tiny-102-supplement.pt'
DEST=ROOT/'checkpoints/convnext_tiny-102-targeted.pt'
CACHE=ROOT/'data/targeted-supplement/features.pt'
def save(name,obj): (RUN/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def accepted():
    data=json.loads((RUN/'candidates.json').read_text(encoding='utf-8'))['rows']
    review=json.loads((RUN/'review.json').read_text(encoding='utf-8'))
    rows=[r for r in data if r['index'] in review['accepted_indices']]
    assert len(rows)==len(review['accepted_indices'])
    for r in rows:assert hashlib.sha256((ROOT/r['file']).read_bytes()).hexdigest()==r['sha256']
    return rows

def features():
    if CACHE.exists():raise SystemExit('Feature cache exists')
    import torch_directml
    index=next(i for i in range(torch_directml.device_count()) if '780M' in torch_directml.device_name(i))
    device=torch_directml.device(index);torch.set_num_threads(4);torch.manual_seed(42);random.seed(42)
    rows=accepted();state=torch.load(BASE,weights_only=True)
    model,_=build_backbone('convnext_tiny');model.load_state_dict(state['backbone']);model.eval().requires_grad_(False)
    official=WEIGHTS['convnext_tiny'].transforms()
    augment=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.7,1),interpolation=official.interpolation),transforms.RandomHorizontalFlip(),transforms.ColorJitter(brightness=.15,contrast=.15,saturation=.15),transforms.ToTensor(),transforms.Normalize(official.mean,official.std)])
    with Image.open(ROOT/rows[0]['file']) as im:x=official(im.convert('RGB')).unsqueeze(0)
    with torch.no_grad():reference=model(x);model.to(device);actual=model(x.to(device)).cpu()
    assert torch.allclose(reference,actual,atol=.02,rtol=.005)
    start=time.perf_counter();xs=[];ys=[]
    with torch.no_grad():
        for view in range(3):
            for offset in range(0,len(rows),4):
                batch=[]
                for r in rows[offset:offset+4]:
                    with Image.open(ROOT/r['file']) as im:batch.append(augment(ImageOps.exif_transpose(im).convert('RGB')))
                    ys.append(r['label'])
                xs.append(model(torch.stack(batch).to(device)).cpu())
            print('GPU features view',view+1,flush=True)
    torch.save((torch.cat(xs),torch.tensor(ys)),CACHE)
    save('features.json',dict(device=torch_directml.device_name(index).rstrip('\x00'),images=len(rows),views=3,seconds=time.perf_counter()-start,max_cpu_gpu_error=float((reference-actual).abs().max()),review_sha256=hashlib.sha256((RUN/'review.json').read_bytes()).hexdigest()))

def train():
    if DEST.exists() or (RUN/'selection.json').exists():raise SystemExit('Experiment already locked')
    torch.set_num_threads(2);rows=accepted();base=torch.load(BASE,weights_only=True)
    prefix=ROOT/'data'/f'features-comparison-convnext_tiny-{base["signature"]}'
    x,y=torch.load(str(prefix)+'-train3.pt',weights_only=True)
    sx,sy=torch.load(ROOT/'data'/f'features-supplement-{base["supplement_signature"]}.pt',weights_only=True)
    extra_x,extra_y=torch.load(CACHE,weights_only=True)
    assert len(extra_y)==len(rows)*3
    assert extra_y.tolist()==[r['label'] for r in rows]*3
    meta=json.loads((RUN/'features.json').read_text(encoding='utf-8'))
    assert meta['review_sha256']==hashlib.sha256((RUN/'review.json').read_bytes()).hexdigest()
    vx,vy=torch.load(str(prefix)+'-val.pt',weights_only=True)
    x,y=torch.cat([x,sx,extra_x]),torch.cat([y,sy,extra_y])
    mean,std=x.mean(0),x.std(0).clamp_min(.01);x=(x-mean)/std
    torch.manual_seed(42);head=nn.Linear(768,102)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.05)
    loss_fn=nn.CrossEntropyLoss(weight=1/torch.bincount(y,minlength=102).float());ce=nn.CrossEntropyLoss()
    target=torch.isin(vy,torch.tensor([3,10,95]));history=[];best=(-1.,-float('inf'));start=time.perf_counter()
    baseline_head=nn.Linear(768,102);baseline_head.load_state_dict(base['head'])
    with torch.no_grad():
        bl=baseline_head((vx-base['mean'])/base['std'])
        baseline=dict(**scores(bl,vy),loss=float(ce(bl,vy)),target_correct=int((bl.argmax(1)[target]==vy[target]).sum()))
    # Reset seed after baseline constructor, matching fixed training recipe.
    torch.manual_seed(42);head=nn.Linear(768,102);optimizer=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.05)
    save('config.json',dict(seed=42,epochs=160,lr=.005,weight_decay=.05,batch=64,new_images=len(rows),old_supplement_images=base['supplement_count'],targets=[4,11,96],baseline=baseline,base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),selection_rule='Validation Top1 then loss; target three-class correct count must not decline. Test is read only after checkpoint selection. No hyperparameter search.',training='Frozen ConvNeXt backbone; weighted linear head; GPU feature extraction, CPU head optimization'))
    for epoch in range(1,161):
        for ids in torch.randperm(len(y)).split(64):
            optimizer.zero_grad();loss=loss_fn(head(x[ids]),y[ids]);loss.backward();optimizer.step()
        with torch.no_grad():logits=head((vx-mean)/std);metric=scores(logits,vy);vl=float(ce(logits,vy))
        history.append(dict(epoch=epoch,val_loss=vl,**metric))
        if (metric['top1'],-vl)>best:
            best=(metric['top1'],-vl);best_epoch=epoch;best_state={k:v.detach().clone() for k,v in head.state_dict().items()}
        if epoch%40==0:print('epoch',epoch,'val',metric['top1'],flush=True)
    head.load_state_dict(best_state)
    with torch.no_grad():logits=head((vx-mean)/std)
    target_correct=int((logits.argmax(1)[target]==vy[target]).sum())
    selected=best>(baseline['top1'],-baseline['loss']) and target_correct>=baseline['target_correct']
    base.update(head=best_state,mean=mean,std=std,best_epoch=best_epoch,validation_top1=best[0],validation_loss=-best[1],targeted_count=len(rows),method='Frozen ConvNeXt + reviewed targeted supplement weighted head')
    torch.save(base,DEST);save('history.json',history)
    save('selection.json',dict(candidate=DEST.name,selected_by_validation=selected,best_epoch=best_epoch,validation_top1=best[0],validation_loss=-best[1],target_correct=target_correct,target_total=int(target.sum()),training_seconds=time.perf_counter()-start,checkpoint_sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),test_evaluated=False))
    print('Selected by validation:',selected,'best',best,'target',target_correct,flush=True)

def evaluate():
    if (RUN/'metrics.json').exists():raise SystemExit('Already evaluated')
    torch.set_num_threads(2);selection=json.loads((RUN/'selection.json').read_text())
    assert hashlib.sha256(DEST.read_bytes()).hexdigest()==selection['checkpoint_sha256']
    base=torch.load(BASE,weights_only=True);new=torch.load(DEST,weights_only=True)
    assert all(torch.equal(v,new['backbone'][k]) for k,v in base['backbone'].items())
    x,y=torch.load(ROOT/'data'/f'features-comparison-convnext_tiny-{base["signature"]}-test.pt',weights_only=True)
    def predict(s):
        h=nn.Linear(768,102);h.load_state_dict(s['head'])
        with torch.no_grad():return h((x-s['mean'])/s['std'])
    a,b=predict(base),predict(new);ap,bp=a.argmax(1),b.argmax(1)
    per_class=[]
    for i in range(102):
        m=y==i;per_class.append(dict(flower_id=i+1,total=int(m.sum()),before=int((ap[m]==i).sum()),after=int((bp[m]==i).sum())))
    report=dict(before=scores(a,y),after=scores(b,y),corrected=int(((ap!=y)&(bp==y)).sum()),regressed=int(((ap==y)&(bp!=y)).sum()),per_class=per_class,selected_by_validation=selection['selected_by_validation'],note='Oxford test has been inspected in earlier experiments; this is a development comparison, not fresh independent external validation.')
    from sklearn.metrics import confusion_matrix
    report.update(checkpoint_sha256=selection['checkpoint_sha256'],test=report['after'],confusion_matrix=confusion_matrix(y.numpy(),bp.numpy(),labels=list(range(102))).tolist())
    save('metrics.json',report);print(json.dumps({k:v for k,v in report.items() if k!='per_class'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['features','train','evaluate']);a=p.parse_args();globals()[a.phase]()
