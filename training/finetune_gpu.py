"""固定10轮780M局部微调；验证集选轮次，锁定后只评估一次测试集。"""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch_directml
from PIL import Image
from torch import nn
from torchvision import transforms
from training.benchmark_gpu import FineTune, ROOT, WEIGHTS

RUN = ROOT/'reports/finetune-780m'
DEST = ROOT/'checkpoints/convnext_tiny-102-finetuned.pt'
BASE = ROOT/'checkpoints/convnext_tiny-102-supplement.pt'


def save(name, value):
    target = RUN/name
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(target)


def metrics(logits, labels):
    guesses = logits.topk(3, dim=1).indices
    return dict(top1=float((guesses[:, 0] == labels).float().mean()),
                top3=float((guesses == labels[:, None]).any(1).float().mean()),
                loss=float(nn.functional.cross_entropy(logits, labels)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    if args.evaluate_only:
        assert DEST.exists() and (RUN/'history.json').exists()
        assert not (RUN/'metrics.json').exists(), 'Already evaluated; preserve locked results.'
    elif DEST.exists() or (RUN/'config.json').exists():
        raise SystemExit('Existing experiment found; refusing to overwrite its evidence.')
    RUN.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    random.seed(42)
    device_index = next(i for i in range(torch_directml.device_count())
                        if '780M' in torch_directml.device_name(i))
    device = torch_directml.device(device_index)
    state = torch.load(BASE, map_location='cpu', weights_only=True)
    manifest = json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    assert manifest['flowers'] == state['flowers']
    model = FineTune(state).to(device)
    def boundary(module, inputs):
        if torch.is_grad_enabled():
            return (inputs[0].detach().requires_grad_(True),)
    model.backbone.features[6].register_forward_pre_hook(boundary)
    official = WEIGHTS['convnext_tiny'].transforms()
    augment = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(.7, 1), interpolation=official.interpolation),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.15),
        transforms.ToTensor(), transforms.Normalize(official.mean, official.std)])
    config = dict(device=torch_directml.device_name(device_index).rstrip('\x00'),
                  torch=str(torch.__version__), epochs=10, batch=4, seed=42,
                  backbone_lr=1e-5, head_lr=1e-5, final_lr_factor=.1,
                  optimizer='AdamW', weight_decay=.01, scheduler='cosine per epoch',
                  training_images=1020, validation_images=1020, test_images=6149,
                  supplement_images_added_this_run=0,
                  initialization='Existing supplement model; its previous training included 99 TF Flowers images.',
                  base_checkpoint_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  selection_rule='Highest validation top1, ties use lower validation loss; test evaluated only after selection locked.',
                  frozen_boundary_compatibility=True, website_model_changed=False)
    if not args.evaluate_only:
        save('config.json', config)
    else:
        config = json.loads((RUN/'config.json').read_text(encoding='utf-8'))
        assert config['base_checkpoint_sha256'] == hashlib.sha256(BASE.read_bytes()).hexdigest()
    print('CONFIG '+json.dumps(config), flush=True)

    def batches(rows, transform):
        for offset in range(0, len(rows), 4):
            items = rows[offset:offset+4]
            images = []
            for row in items:
                with Image.open(ROOT/'data/flowers-102/jpg'/row['file']) as im:
                    images.append(transform(im.convert('RGB')))
            yield torch.stack(images).to(device), torch.tensor([r['label'] for r in items], device=device)

    def evaluate(rows, label):
        model.eval()
        outputs, targets = [], []
        with torch.no_grad():
            for batch_index, (x, y) in enumerate(batches(rows, official), 1):
                logits = model(x).cpu()
                if not torch.isfinite(logits).all():
                    raise RuntimeError('Non-finite evaluation logits')
                outputs.append(logits)
                targets.append(y.cpu())
                if batch_index % 100 == 0:
                    print(f'{label}: {min(batch_index*4,len(rows))}/{len(rows)} images', flush=True)
        logits, labels = torch.cat(outputs), torch.cat(targets)
        return metrics(logits, labels), logits, labels

    if not args.evaluate_only:
        baseline_val, _, _ = evaluate(manifest['splits']['val'], 'baseline validation')
        save('baseline-validation.json', baseline_val)
        assert abs(baseline_val['top1']-state['validation_top1']) < 1e-5, 'Baseline validation differs; stop before training.'
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                     lr=1e-5, weight_decay=.01, foreach=False)
        history, best = [], (-1, -float('inf'))
        start = time.perf_counter()
        for epoch in range(1, 11):
            epoch_start = time.perf_counter()
            lr = 1e-5 * (.1 + .9 * (1 + math.cos(math.pi*(epoch-1)/9))/2)
            for group in optimizer.param_groups:
                group['lr'] = lr
            rows = manifest['splits']['train'].copy()
            random.shuffle(rows)
            model.train()
            loss_sum, count = 0., 0
            for batch_index, (x, y) in enumerate(batches(rows, augment), 1):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x), y)
                loss.backward()
                optimizer.step()
                loss_value = loss.detach().cpu().item()
                if not math.isfinite(loss_value):
                    raise RuntimeError('Non-finite training loss')
                loss_sum += loss_value*len(y)
                count += len(y)
                if batch_index % 100 == 0:
                    print(f'Epoch {epoch}/10: training {count}/1020', flush=True)
            train_seconds = time.perf_counter()-epoch_start
            val, _, _ = evaluate(manifest['splits']['val'], f'epoch {epoch} validation')
            row = dict(epoch=epoch, lr=lr, train_loss=loss_sum/count,
                       validation=val, train_seconds=train_seconds,
                       epoch_seconds=time.perf_counter()-epoch_start)
            history.append(row)
            if (val['top1'], -val['loss']) > best:
                best = (val['top1'], -val['loss'])
                best_epoch = epoch
                output = {k:v for k,v in state.items() if k not in ('backbone','head')}
                output.update(backbone={k:v.detach().cpu().clone() for k,v in model.backbone.state_dict().items()},
                              head={k:v.detach().cpu().clone() for k,v in model.head.state_dict().items()},
                              best_epoch=epoch, validation_top1=val['top1'], validation_loss=val['loss'],
                              method='Partial fine-tuning of ConvNeXt-Tiny on Radeon 780M; frozen prefix; 10 epochs',
                              finetune_config=config)
                torch.save(output, DEST)
            save('history.json', history)
            print('EPOCH_RESULT '+json.dumps(row), flush=True)
    else:
        baseline_val = json.loads((RUN/'baseline-validation.json').read_text(encoding='utf-8'))
        history = json.loads((RUN/'history.json').read_text(encoding='utf-8'))
        assert [r['epoch'] for r in history] == list(range(1, 11))
        winner = max(history, key=lambda r: (r['validation']['top1'], -r['validation']['loss']))
        best_epoch = winner['epoch']
        best = (winner['validation']['top1'], -winner['validation']['loss'])
    trained = torch.load(DEST, map_location='cpu', weights_only=True)
    assert trained['best_epoch'] == best_epoch
    assert trained['validation_top1'] == best[0]
    # 冻结前缀确实保持不变，后部参数确实得到更新。
    for key, value in state['backbone'].items():
        if key.startswith('features.') and int(key.split('.')[1]) < 6:
            assert torch.equal(value, trained['backbone'][key]), key
    assert any(not torch.equal(v, trained['backbone'][k]) for k,v in state['backbone'].items())
    selection = dict(best_epoch=best_epoch, validation=history[best_epoch-1]['validation'],
                     baseline_validation=baseline_val,
                     validation_improved=best > (baseline_val['top1'], -baseline_val['loss']),
                     checkpoint_sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),
                     training_seconds=sum(r['epoch_seconds'] for r in history),
                     training_time_basis='Sum of epochs; excludes initialization and checkpoint writes',
                     test_evaluated_at_selection=False)
    if (RUN/'selection.json').exists():
        previous = json.loads((RUN/'selection.json').read_text(encoding='utf-8'))
        assert previous == selection, 'Locked selection changed'
    else:
        save('selection.json', selection)
    print('LOCKED_SELECTION '+json.dumps(selection), flush=True)
    model.backbone.load_state_dict(trained['backbone'])
    model.head.load_state_dict(trained['head'])
    test_start = time.perf_counter()
    test, logits, labels = evaluate(manifest['splits']['test'], 'final test')
    # 原模型的测试特征缓存仅在训练与选择完全结束后读取，用于逐张配对比较。
    cache = ROOT/'data'/f'features-comparison-convnext_tiny-{state["signature"]}-test.pt'
    base_x, base_y = torch.load(cache, map_location='cpu', weights_only=True)
    assert torch.equal(labels, base_y)
    head = nn.Linear(768, 102)
    head.load_state_dict(state['head'])
    with torch.no_grad():
        base_logits = head((base_x-state['mean'])/state['std'])
    old = metrics(base_logits, labels)
    before, after = base_logits.argmax(1), logits.argmax(1)
    changed_good = int(((before != labels) & (after == labels)).sum())
    changed_bad = int(((before == labels) & (after != labels)).sum())
    per_class = []
    for i in range(102):
        mask = labels == i
        per_class.append(dict(id=i+1, count=int(mask.sum()),
                              before_correct=int((before[mask] == i).sum()),
                              after_correct=int((after[mask] == i).sum())))
    result = dict(selection=selection, baseline_test=old, finetuned_test=test,
                  corrected=changed_good, regressed=changed_bad,
                  net_additional_correct=changed_good-changed_bad,
                  evaluation_seconds=time.perf_counter()-test_start, classes=per_class)
    save('metrics.json', result)
    top3 = logits.topk(3, dim=1).indices.tolist()
    save('test-predictions.json', [dict(file=r['file'], true_id=r['label']+1,
                                       before_id=int(b)+1, after_top3=[i+1 for i in a])
                                 for r,b,a in zip(manifest['splits']['test'],before,top3)])
    print('FINAL_RESULT '+json.dumps({k:v for k,v in result.items() if k!='classes'}), flush=True)


if __name__ == '__main__':
    main()
