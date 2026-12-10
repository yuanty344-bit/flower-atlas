"""生成明确的类别映射、官方数据划分及只取训练集的样本拼图。"""
import json
from collections import Counter
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.io import loadmat
from torchvision.datasets import Flowers102
from flowers import ROOT, FLOWERS

def main():
    base = ROOT / 'data' / 'flowers-102'
    labels = loadmat(base / 'imagelabels.mat')['labels'].ravel()
    splits = loadmat(base / 'setid.mat')
    ids = {f['id']: n for n, f in enumerate(FLOWERS)}
    # 对照 torchvision 的官方类别名，发现 ID 错配立即停止。
    for f in FLOWERS:
        assert Flowers102.classes[f['id'] - 1] == f['english'], f
    manifest = {'flowers': FLOWERS, 'split_policy': 'Oxford official train/val/test', 'splits': {}}
    for split, key in [('train', 'trnid'), ('val', 'valid'), ('test', 'tstid')]:
        manifest['splits'][split] = [
            {'file': f'image_{int(i):05d}.jpg', 'label': ids[int(labels[i - 1])], 'oxford_id': int(labels[i - 1])}
            for i in splits[key].ravel() if int(labels[i - 1]) in ids
        ]
        for row in manifest['splits'][split]:
            if not (base / 'jpg' / row['file']).is_file():
                raise FileNotFoundError(row['file'])
    groups = [set(r['file'] for r in rows) for rows in manifest['splits'].values()]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3))
    (ROOT / 'data' / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    report = ROOT / 'reports'
    report.mkdir(exist_ok=True)
    counts = {s: Counter(row['label'] for row in rows) for s, rows in manifest['splits'].items()}
    summary = {'source': 'Oxford Flowers 102', 'classes': len(FLOWERS),
               'splits': {s: len(rows) for s, rows in manifest['splits'].items()},
               'per_class': [dict(f, **{s: counts[s][n] for s in counts}) for n, f in enumerate(FLOWERS)]}
    (report / 'data_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    canvas = Image.new('RGB', (1000, ((len(FLOWERS) + 4) // 5) * 250), '#f5f2e9')
    draw = ImageDraw.Draw(canvas)
    font_path = 'C:/Windows/Fonts/msyh.ttc'
    try:
        font = ImageFont.truetype(font_path, 17)
    except OSError:
        font = ImageFont.load_default()
    samples = {}
    for n, flower in enumerate(FLOWERS):
        row = next(r for r in manifest['splits']['train'] if r['label'] == n)
        x, y = (n % 5) * 200, (n // 5) * 250
        with Image.open(base / 'jpg' / row['file']) as im:
            canvas.paste(ImageOps.fit(im.convert('RGB'), (184, 184)), (x + 8, y + 8))
        draw.text((x + 8, y + 199), f'{flower["id"]}. {flower["name"][:8]}', fill='#243b2e', font=font)
        draw.text((x + 8, y + 222), f'train 10 / val 10 / test {counts["test"][n]}', fill='#566354', font=ImageFont.load_default())
        samples[str(flower['id'])] = row['file']
    canvas.save(report / 'flower_samples.jpg')
    (ROOT / 'data' / 'samples.json').write_text(json.dumps(samples), encoding='utf-8')
    print(json.dumps(summary['splits']), flush=True)
    print(f'Saved reports/flower_samples.jpg; {len(FLOWERS)} verified category mappings.', flush=True)

if __name__ == '__main__':
    main()
