"""真实图片上的局部微调基准；不写模型，不使用测试集，不评估准确率。

独立 DirectML 环境和网站环境均可执行。每次只运行一个设备以免争抢资源。
"""
import argparse
import hashlib
import json
import math
import platform
import statistics
import time
import traceback
import warnings
from pathlib import Path

import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from backbones import build_backbone, WEIGHTS

ROOT = Path(__file__).resolve().parents[1]


class FineTune(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.backbone, dimension = build_backbone('convnext_tiny')
        self.backbone.load_state_dict(state['backbone'])
        self.backbone.requires_grad_(False)
        # 最后一次下采样、最后一个卷积阶段和输出归一化参与微调。
        self.backbone.features[6:].requires_grad_(True)
        self.backbone.classifier.requires_grad_(True)
        self.head = nn.Linear(dimension, 102)
        self.head.load_state_dict(state['head'])
        self.register_buffer('mean', state['mean'])
        self.register_buffer('std', state['std'])

    def forward(self, x):
        return self.head((self.backbone(x) - self.mean) / self.std)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'dml'], required=True)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--tag', default='')
    parser.add_argument('--compat-layernorm', action='store_true',
                        help='在冻结边界计算输入梯度，绕过DirectML仅计算LayerNorm参数梯度的错误')
    args = parser.parse_args()
    assert args.steps > 0 and args.batch > 0 and args.warmup >= 0
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    path = ROOT/'checkpoints/convnext_tiny-102-supplement.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = FineTune(state)
    if args.compat_layernorm:
        def boundary_input(module, inputs):
            if torch.is_grad_enabled():
                return (inputs[0].detach().requires_grad_(True),)
        model.backbone.features[6].register_forward_pre_hook(boundary_input)
    device = torch.device('cpu')
    name = platform.processor()
    if args.device == 'dml':
        import torch_directml
        index = next(i for i in range(torch_directml.device_count())
                     if '780M' in torch_directml.device_name(i))
        name = torch_directml.device_name(index).rstrip('\x00')
        device = torch_directml.device(index)
    run = ROOT/'reports/gpu-benchmark'
    run.mkdir(parents=True, exist_ok=True)
    output = run/f'{args.device}-b{args.batch}-t{args.threads}{args.tag}.json'
    report = dict(device=args.device, device_name=name, torch=torch.__version__,
                  python=platform.python_version(), batch=args.batch, threads=args.threads,
                  planned_steps=args.steps, warmup=args.warmup,
                  compat_layernorm=args.compat_layernorm,
                  checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  scope='ConvNeXt-Tiny last downsample + last stage + final norm + head; float32; AdamW',
                  warnings=[], status='running')
    print(json.dumps(report), flush=True)
    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            manifest = json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
            train = manifest['splits']['train']
            val = manifest['splits']['val']
            official = WEIGHTS['convnext_tiny'].transforms()
            augment = transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(.7, 1), interpolation=official.interpolation),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.15),
                transforms.ToTensor(), transforms.Normalize(official.mean, official.std)])

            def batch(rows, start, transform):
                images, labels = [], []
                for j in range(args.batch):
                    row = rows[(start+j) % len(rows)]
                    with Image.open(ROOT/'data/flowers-102/jpg'/row['file']) as im:
                        images.append(transform(im.convert('RGB')))
                    labels.append(row['label'])
                return torch.stack(images).to(device), torch.tensor(labels, device=device)

            # 相同输入、相同权重，与 CPU 前向结果核对。
            x, _ = batch(train, 0, official)
            model.eval()
            with torch.no_grad():
                reference = model(x.cpu()).clone()
                model.to(device)
                actual = model(x).cpu()
            report['forward_max_abs_error'] = (reference-actual).abs().max().item()
            if not torch.allclose(reference, actual, atol=.02, rtol=.005):
                raise RuntimeError('Device forward result differs from CPU reference')
            before = model.head.weight.detach().cpu().clone()
            stage_before = next(model.backbone.features[7].parameters()).detach().cpu().clone()
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                         lr=1e-5, weight_decay=.01, foreach=False)
            loss_fn = nn.CrossEntropyLoss()
            times, losses = [], []
            model.train()
            torch.manual_seed(2026)
            total_start = time.perf_counter()
            for step in range(args.warmup + args.steps):
                start = time.perf_counter()
                x, y = batch(train, step*args.batch, augment)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
                # CPU回读保证GPU工作完成，不能只测异步提交时间。
                finite = torch.isfinite(model.head.weight.detach().cpu()).all().item()
                value = loss.detach().cpu().item()
                elapsed = time.perf_counter()-start
                if not finite or not math.isfinite(value):
                    raise RuntimeError('Non-finite loss or parameters')
                if step >= args.warmup:
                    times.append(elapsed)
                    losses.append(value)
                if (step+1) % 10 == 0:
                    print(f'{args.device} step {step+1}/{args.warmup+args.steps}: {elapsed:.3f}s loss={value:.4f}', flush=True)
            report['training_wall_seconds'] = time.perf_counter()-total_start
            report['head_weight_max_change'] = (model.head.weight.detach().cpu()-before).abs().max().item()
            report['stage_weight_max_change'] = (next(model.backbone.features[7].parameters()).detach().cpu()-stage_before).abs().max().item()
            if not report['stage_weight_max_change'] > 0 or not report['head_weight_max_change'] > 0:
                raise RuntimeError('Trainable weights were not updated')
            model.eval()
            validation_times = []
            with torch.no_grad():
                for step in range(12):
                    start = time.perf_counter()
                    x, y = batch(val, step*args.batch, official)
                    logits = model(x).cpu()
                    if not torch.isfinite(logits).all():
                        raise RuntimeError('Non-finite validation output')
                    if step >= 2:
                        validation_times.append(time.perf_counter()-start)
            train_seconds = statistics.mean(times) * math.ceil(len(train)/args.batch)
            val_seconds = statistics.mean(validation_times) * math.ceil(len(val)/args.batch)
            report.update(status='passed', steps_completed=len(times), step_seconds=times,
                          losses=losses, validation_step_seconds=validation_times,
                          mean_step_seconds=statistics.mean(times), median_step_seconds=statistics.median(times),
                          images_per_second=args.batch/statistics.mean(times),
                          estimated_epoch_seconds=train_seconds+val_seconds,
                          estimated_10_epochs_minutes=(train_seconds+val_seconds)*10/60,
                          estimated_20_epochs_minutes=(train_seconds+val_seconds)*20/60,
                          estimate_scope='1020 train + 1020 validation images per epoch, no checkpoint IO; excludes final test; short-run extrapolation')
    except Exception:
        report.update(status='failed', error=traceback.format_exc())
        print(report['error'], flush=True)
    finally:
        report['warnings'] = sorted(set(str(w.message) for w in caught))
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k not in ('step_seconds','losses','validation_step_seconds')}, ensure_ascii=True), flush=True)
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
