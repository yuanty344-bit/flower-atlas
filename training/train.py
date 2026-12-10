"""CPU 友好的迁移学习：冻结 ResNet18，缓存特征，仅训练线性分类层。

验证集选择轮次；测试集只在选择结束后评估。不是从零训练整张网络。
"""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
from flowers import ROOT, FLOWERS, MODEL_NAME

os.environ.setdefault('TORCH_HOME', str(ROOT / 'data' / 'torch-cache'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'data' / 'matplotlib-cache'))
from preprocessing import SIZE, MEAN, STD, image_transform

class Flowers(Dataset):
    def __init__(self, rows, augment=False):
        self.rows, self.transform = rows, image_transform(augment)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / 'data' / 'flowers-102' / 'jpg' / row['file']) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor, row['label']

def features(backbone, rows, name, signature, augment=False, repeats=1):
    cache = ROOT / 'data' / f'features-{name}-{signature}.pt'
    if cache.exists():
        return torch.load(cache, weights_only=True)
    x, y = [], []
    loader = DataLoader(Flowers(rows, augment), batch_size=32, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for repeat in range(repeats):
            for n, (images, labels) in enumerate(loader):
                x.append(backbone(images).clone())
                y.append(labels)
                if n % 10 == 0:
                    print(f'Features {name}: view {repeat+1}/{repeats}, batch {n+1}/{len(loader)}', flush=True)
    result = (torch.cat(x), torch.cat(y))
    torch.save(result, cache)
    return result

def scores(logits, labels):
    guesses = logits.topk(3, dim=1).indices
    return {'top1': float((guesses[:, 0] == labels).float().mean()),
            'top3': float((guesses == labels[:, None]).any(dim=1).float().mean())}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=160)
    p.add_argument('--views', type=int, default=3, help='training augmentation views; 0 = center crop only')
    p.add_argument('--name', default='resnet18-102')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if args.epochs < 1 or args.views < 0 or Path(args.name).name != args.name or args.name in ('.', '..'):
        p.error('epochs >= 1, views >= 0 and a simple run name are required')
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    start = time.monotonic()
    manifest_text = (ROOT / 'data' / 'manifest.json').read_text(encoding='utf-8')
    manifest = json.loads(manifest_text)
    assert manifest['flowers'] == FLOWERS, 'Run prepare_data.py after changing categories'
    run = ROOT / 'reports' / args.name
    run.mkdir(parents=True, exist_ok=True)
    (ROOT / 'checkpoints').mkdir(exist_ok=True)
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    backbone.eval().requires_grad_(False)
    signature = hashlib.sha256((manifest_text + 'resnet18-IMAGENET1K_V1-224-v1').encode()).hexdigest()[:12]
    train_x, train_y = features(backbone, manifest['splits']['train'], f'train-{args.views}', signature,
                                 args.views > 0, max(args.views, 1))
    val_x, val_y = features(backbone, manifest['splits']['val'], 'val', signature)
    # 标准化参数只能从训练特征计算。
    mean = train_x.mean(0)
    std = train_x.std(0).clamp_min(0.01)
    train_x = (train_x - mean) / std
    val_x = (val_x - mean) / std
    torch.manual_seed(42)
    head = nn.Linear(512, len(FLOWERS))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.005, weight_decay=0.05)
    loss_fn = nn.CrossEntropyLoss()
    history, best, best_state, best_epoch = [], (-1.0, float('-inf')), None, 0
    for epoch in range(args.epochs):
        head.train()
        indices = torch.randperm(len(train_y))
        total_loss, correct = 0.0, 0
        for batch in indices.split(64):
            optimizer.zero_grad()
            logits = head(train_x[batch])
            loss = loss_fn(logits, train_y[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
            correct += int((logits.argmax(1) == train_y[batch]).sum())
        head.eval()
        with torch.inference_mode():
            logits = head(val_x)
            val_loss = float(loss_fn(logits, val_y))
            metrics = scores(logits, val_y)
        row = dict(epoch=epoch + 1, train_loss=total_loss / len(train_y), train_top1=correct / len(train_y),
                   val_loss=val_loss, val_top1=metrics['top1'], val_top3=metrics['top3'])
        history.append(row)
        if (metrics['top1'], -val_loss) > best:
            best = (metrics['top1'], -val_loss)
            best_epoch = epoch + 1
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 20 == 0:
            print(f'Epoch {epoch+1}: train {row["train_top1"]:.3f}, val {row["val_top1"]:.3f}', flush=True)
    head.load_state_dict(best_state)
    checkpoint = dict(backbone=backbone.state_dict(), head=best_state, mean=mean, std=std,
                      flowers=FLOWERS, image_size=SIZE, best_epoch=best_epoch,
                      validation_top1=best[0], method='Frozen ImageNet ResNet18 + trained linear head',
                      signature=signature, augmentation_views=args.views)
    torch.save(checkpoint, ROOT / 'checkpoints' / f'{args.name}.pt')
    print(f'Best epoch: {best_epoch}; evaluating untouched official test split.', flush=True)
    test_x, test_y = features(backbone, manifest['splits']['test'], 'test', signature)
    with torch.inference_mode():
        logits = head((test_x - mean) / std)
        metrics = scores(logits, test_y)
    predictions = logits.argmax(1).numpy()
    from sklearn.metrics import confusion_matrix, classification_report
    report = dict(method=checkpoint['method'], pretrained_weights='ResNet18_Weights.IMAGENET1K_V1',
                  seed=42, best_epoch=best_epoch, augmentation_views=args.views,
                  split_counts={s: len(r) for s, r in manifest['splits'].items()},
                  validation_top1=best[0], test=metrics, seconds=round(time.monotonic() - start, 1),
                  class_report=classification_report(test_y.numpy(), predictions, labels=list(range(len(FLOWERS))),
                       target_names=[f['english'] for f in FLOWERS], output_dict=True, zero_division=0),
                  confusion_matrix=confusion_matrix(test_y.numpy(), predictions, labels=list(range(len(FLOWERS)))).tolist())
    (run / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (run / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    wrong = [dict(row, predicted_id=FLOWERS[int(pred)]['id']) for row, pred in zip(manifest['splits']['test'], predictions)
             if int(pred) != row['label']]
    (run / 'errors.json').write_text(json.dumps(wrong, ensure_ascii=False, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key in ['train_loss', 'val_loss']:
        axes[0].plot([r[key] for r in history], label=key)
    for key in ['train_top1', 'val_top1']:
        axes[1].plot([r[key] for r in history], label=key)
    for ax in axes:
        ax.set_xlabel('Epoch (classifier head)')
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(run / 'training.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(22, 22) if len(FLOWERS) > 30 else (10, 9))
    matrix = np.array(report['confusion_matrix'])
    normalized = matrix / matrix.sum(1, keepdims=True).clip(1)
    im = ax.imshow(normalized, cmap='Greens', vmin=0, vmax=1)
    ax.set_xticks(range(len(FLOWERS)), [str(f['id']) for f in FLOWERS], rotation=90)
    ax.set_yticks(range(len(FLOWERS)), [f['english'] for f in FLOWERS])
    ax.tick_params(axis='both', labelsize=7 if len(FLOWERS) > 30 else 10)
    ax.set_xlabel('Predicted Oxford category ID')
    ax.set_ylabel('True category')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(run / 'confusion.png', dpi=130)
    plt.close(fig)
    print(json.dumps({'test': metrics, 'seconds': report['seconds'], 'checkpoint': args.name}), flush=True)

if __name__ == '__main__':
    main()
