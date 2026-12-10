"""使用经审核的外部图片做补图对照；测试集不参与方案选择。"""
import hashlib
import json
import random
import argparse
import torch
from torch import nn
from torchvision import transforms
from PIL import Image
from flowers import ROOT,FLOWERS
from backbones import build_backbone,WEIGHTS
from training.train import scores
from training.compare_models import save_json

def evaluate():
    torch.set_num_threads(2)
    run=ROOT/'reports'/'supplement'
    selection=json.loads((run/'selection.json').read_text(encoding='utf-8'))
    if selection['selected']!='convnext_tiny-102-supplement':
        raise SystemExit('Original model retained; no additional test evaluation.')
    if (run/'metrics.json').exists():
        raise SystemExit('Selected supplement model has already been evaluated.')
    path=ROOT/'checkpoints'/'convnext_tiny-102-supplement.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==selection['checkpoint_sha256']
    state=torch.load(path,weights_only=True)
    base=torch.load(ROOT/'checkpoints'/'convnext_tiny-102.pt',weights_only=True)
    assert all(torch.equal(value,base['backbone'][key]) for key,value in state['backbone'].items())
    x,y=torch.load(ROOT/'data'/f'features-comparison-convnext_tiny-{state["signature"]}-test.pt',weights_only=True)
    head=nn.Linear(768,len(FLOWERS));head.load_state_dict(state['head']);head.eval()
    with torch.inference_mode():
        logits=head((x-state['mean'])/state['std'])
    from sklearn.metrics import classification_report,confusion_matrix
    predictions=logits.argmax(1).numpy()
    manifest=json.loads((ROOT/'data'/'manifest.json').read_text(encoding='utf-8'))
    report=dict(selected=selection['selected'],checkpoint_sha256=selection['checkpoint_sha256'],
                validation_top1=state['validation_top1'],test=scores(logits,y),
                original_split_counts={k:len(v) for k,v in manifest['splits'].items()},
                additional_training_images=state['supplement_count'],
                class_report=classification_report(y.numpy(),predictions,labels=list(range(102)),
                    target_names=[f['english'] for f in FLOWERS],output_dict=True,zero_division=0),
                confusion_matrix=confusion_matrix(y.numpy(),predictions,labels=list(range(102))).tolist())
    save_json(run/'metrics.json',report)
    save_json(run/'errors.json',[dict(row,predicted_id=FLOWERS[int(pred)]['id'])
              for row,pred in zip(manifest['splits']['test'],predictions) if int(pred)!=row['label']])
    print(json.dumps(report['test']),flush=True)

def main():
    torch.set_num_threads(2)
    run=ROOT/'reports'/'supplement'
    if (run/'selection.json').exists():
        raise SystemExit('Supplement experiment already completed; preserve its result.')
    candidates=json.loads((run/'candidates.json').read_text(encoding='utf-8'))['rows']
    review=json.loads((run/'review.json').read_text(encoding='utf-8'))
    rows=[row for row in candidates if row['index'] in review['accepted_indices']]
    assert rows and len(rows)==len(review['accepted_indices'])
    assert all(hashlib.sha256((ROOT/row['file']).read_bytes()).hexdigest()==row['sha256'] for row in rows)
    state=torch.load(ROOT/'checkpoints'/'convnext_tiny-102.pt',weights_only=True)
    model,dimension=build_backbone('convnext_tiny')
    model.load_state_dict(state['backbone']);model.eval().requires_grad_(False)
    official=WEIGHTS['convnext_tiny'].transforms()
    transform=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.7,1),interpolation=official.interpolation),
        transforms.RandomHorizontalFlip(),transforms.ColorJitter(brightness=.15,contrast=.15,saturation=.15),
        transforms.ToTensor(),transforms.Normalize(official.mean,official.std)])
    signature=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()[:12]
    cache=ROOT/'data'/f'features-supplement-{signature}.pt'
    if cache.exists():
        extra_x,extra_y=torch.load(cache,weights_only=True)
    else:
        torch.manual_seed(42);random.seed(42)
        xs,ys=[],[]
        with torch.inference_mode():
            for view in range(3):
                for offset in range(0,len(rows),16):
                    images=[]
                    for row in rows[offset:offset+16]:
                        with Image.open(ROOT/row['file']) as image:
                            images.append(transform(image.convert('RGB')))
                    xs.append(model(torch.stack(images)).clone())
                    ys.extend(row['label'] for row in rows[offset:offset+16])
                print(f'Supplement features view {view+1}/3',flush=True)
        extra_x,extra_y=torch.cat(xs),torch.tensor(ys)
        torch.save((extra_x,extra_y),cache)
    prefix=ROOT/'data'/f'features-comparison-convnext_tiny-{state["signature"]}'
    x,y=torch.load(str(prefix)+'-train3.pt',weights_only=True)
    vx,vy=torch.load(str(prefix)+'-val.pt',weights_only=True)
    x,y=torch.cat([x,extra_x]),torch.cat([y,extra_y])
    mean,std=x.mean(0),x.std(0).clamp_min(.01)
    x,vx=(x-mean)/std,(vx-mean)/std
    torch.manual_seed(42)
    head=nn.Linear(dimension,len(FLOWERS))
    optimizer=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.05)
    # 仅有两类增加图片，用逆频率损失避免这两类因数量多而占据过大权重。
    loss_fn=nn.CrossEntropyLoss(weight=1/torch.bincount(y,minlength=102).float())
    validation_loss=nn.CrossEntropyLoss()
    best=(-1.,-float('inf'));history=[]
    for epoch in range(1,161):
        for ids in torch.randperm(len(y)).split(64):
            optimizer.zero_grad();loss=loss_fn(head(x[ids]),y[ids]);loss.backward();optimizer.step()
        with torch.inference_mode():
            logits=head(vx);metric=scores(logits,vy);vl=float(validation_loss(logits,vy))
        history.append(dict(epoch=epoch,val_loss=vl,**metric))
        if (metric['top1'],-vl)>best:
            best=(metric['top1'],-vl);best_epoch=epoch
            best_state={k:v.detach().clone() for k,v in head.state_dict().items()}
        if epoch%40==0:
            print(f'Supplement epoch {epoch}: val {metric["top1"]:.4f}',flush=True)
    selected=(best[0],best[1])>(state['validation_top1'],-state['validation_loss'])
    state.update(head=best_state,mean=mean,std=std,best_epoch=best_epoch,validation_top1=best[0],
                 validation_loss=-best[1],supplement_signature=signature,supplement_count=len(rows),
                 method='Frozen ConvNeXt-Tiny + weighted linear head with reviewed TF Flowers supplement')
    path=ROOT/'checkpoints'/'convnext_tiny-102-supplement.pt'
    torch.save(state,path)
    report=dict(additional_images=len(rows),counts={str(k+1):int((extra_y==k).sum())//3 for k in extra_y.unique().tolist()},
                validation_top1=best[0],validation_loss=-best[1],best_epoch=best_epoch,
                selected='convnext_tiny-102-supplement' if selected else 'convnext_tiny-102',
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                test_evaluated_at_selection=False,selection_rule='validation Top1 then validation loss')
    save_json(run/'history.json',history);save_json(run/'selection.json',report)
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=('select','evaluate'),default='select')
    args=parser.parse_args()
    evaluate() if args.phase=='evaluate' else main()
