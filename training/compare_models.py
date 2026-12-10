"""比较冻结的官方预训练模型。只用验证集选模型，锁定后才评估测试集。"""
import hashlib
import json
import random
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from training.train import Flowers, scores
from flowers import ROOT, FLOWERS
from backbones import WEIGHTS, build_backbone

RUN = ROOT / 'reports' / 'backbone-comparison'

def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def extract(model, rows, transform, key, repeats=1):
    cache = ROOT / 'data' / f'features-comparison-{key}.pt'
    if cache.exists():
        return torch.load(cache, weights_only=True)
    # 每种模型、每个 split 使用独立种子，缓存命中不改变增强随机序列。
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    dataset = Flowers(rows)
    dataset.transform = transform
    loader = DataLoader(dataset, batch_size=16, num_workers=0)
    xs, ys = [], []
    with torch.inference_mode():
        for view in range(repeats):
            for batch, (images, labels) in enumerate(loader):
                xs.append(model(images).clone()); ys.append(labels)
                if batch % 16 == 0:
                    print(f'{key}: view {view+1}/{repeats}, batch {batch+1}/{len(loader)}', flush=True)
    result = torch.cat(xs), torch.cat(ys)
    torch.save(result, cache)
    return result

def train_candidate(architecture, manifest, signature):
    start = time.monotonic()
    model, dimension = build_backbone(architecture, pretrained=True)
    model.eval().requires_grad_(False)
    official = WEIGHTS[architecture].transforms()
    augment = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(.7, 1.0), interpolation=official.interpolation),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.15),
        transforms.ToTensor(), transforms.Normalize(official.mean, official.std)])
    prefix = f'{architecture}-{signature}'
    x, y = extract(model, manifest['splits']['train'], augment, prefix+'-train3', 3)
    vx, vy = extract(model, manifest['splits']['val'], official, prefix+'-val')
    mean, std = x.mean(0), x.std(0).clamp_min(.01)
    x, vx = (x-mean)/std, (vx-mean)/std
    torch.manual_seed(42)
    head = nn.Linear(dimension, len(FLOWERS))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.005, weight_decay=.05)
    loss_fn = nn.CrossEntropyLoss()
    best, history = (-1., -float('inf')), []
    for epoch in range(1, 161):
        head.train()
        for indices in torch.randperm(len(y)).split(64):
            optimizer.zero_grad()
            loss = loss_fn(head(x[indices]), y[indices])
            loss.backward(); optimizer.step()
        head.eval()
        with torch.inference_mode():
            logits = head(vx)
            metrics = scores(logits, vy)
            val_loss = float(loss_fn(logits, vy))
        history.append(dict(epoch=epoch, val_loss=val_loss, **metrics))
        if (metrics['top1'], -val_loss) > best:
            best = (metrics['top1'], -val_loss)
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        if epoch == 1 or epoch % 20 == 0:
            print(f'{architecture} epoch {epoch}: val {metrics["top1"]:.4f}', flush=True)
    name = architecture+'-102'
    state = dict(architecture=architecture, backbone=model.state_dict(), head=best_state,
                 mean=mean, std=std, flowers=FLOWERS, best_epoch=best_epoch,
                 validation_top1=best[0], validation_loss=-best[1], signature=signature,
                 augmentation_views=3, pretrained_weights=str(WEIGHTS[architecture]),
                 method=f'Frozen {architecture} + trained linear head')
    torch.save(state, ROOT / 'checkpoints' / f'{name}.pt')
    save_json(RUN / f'{architecture}-history.json', history)
    summary = dict(name=name, architecture=architecture, validation_top1=best[0],
                   validation_loss=-best[1], best_epoch=best_epoch, seconds=time.monotonic()-start)
    save_json(RUN / f'{architecture}-selection.json', summary)
    return summary

def main():
    torch.set_num_threads(4)
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN/'metrics.json').exists():
        raise SystemExit('Comparison already completed; preserve its reports before starting a new experiment.')
    text = (ROOT/'data'/'manifest.json').read_text(encoding='utf-8')
    manifest = json.loads(text)
    assert manifest['flowers'] == FLOWERS
    signature = hashlib.sha256((text+'official-transforms-3views-seed42-v1').encode()).hexdigest()[:12]
    baseline = torch.load(ROOT/'checkpoints'/'resnet18-102.pt', weights_only=True)
    candidates = [dict(name='resnet18-102', architecture='resnet18',
                       validation_top1=baseline['validation_top1'])]
    del baseline
    for architecture in WEIGHTS:
        candidates.append(train_candidate(architecture, manifest, signature))
    # 相同 Top1 时保留先完成的模型（基准优先），不查看测试集作选择。
    winner = max(candidates, key=lambda row: row['validation_top1'])
    path = ROOT/'checkpoints'/f'{winner["name"]}.pt'
    selection = dict(candidates=candidates, selected=winner['name'],
                     checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     selection_rule='validation Top1 only; ties keep earlier candidate')
    save_json(RUN/'selection.json', selection)
    print('LOCKED SELECTION: '+json.dumps(selection), flush=True)
    if winner['architecture'] == 'resnet18':
        return
    state = torch.load(path, weights_only=True)
    model, dimension = build_backbone(winner['architecture'])
    model.load_state_dict(state['backbone']); model.eval().requires_grad_(False)
    head = nn.Linear(dimension, len(FLOWERS)); head.load_state_dict(state['head']); head.eval()
    x, y = extract(model, manifest['splits']['test'], WEIGHTS[winner['architecture']].transforms(),
                   f'{winner["architecture"]}-{signature}-test')
    with torch.inference_mode():
        logits = head((x-state['mean'])/state['std'])
    from sklearn.metrics import classification_report, confusion_matrix
    predictions = logits.argmax(1).numpy()
    report = dict(selected=winner['name'], checkpoint_sha256=selection['checkpoint_sha256'],
                  validation_top1=winner['validation_top1'], test=scores(logits,y),
                  split_counts={k:len(v) for k,v in manifest['splits'].items()},
                  class_report=classification_report(y.numpy(), predictions, labels=list(range(102)),
                      target_names=[f['english'] for f in FLOWERS], output_dict=True, zero_division=0),
                  confusion_matrix=confusion_matrix(y.numpy(),predictions,labels=list(range(102))).tolist())
    save_json(RUN/'metrics.json', report)
    save_json(RUN/'errors.json', [dict(row,predicted_id=FLOWERS[int(pred)]['id'])
              for row,pred in zip(manifest['splits']['test'],predictions) if int(pred)!=row['label']])
    print('TEST: '+json.dumps(report['test']), flush=True)

if __name__ == '__main__':
    main()
