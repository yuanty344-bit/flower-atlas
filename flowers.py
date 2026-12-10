"""Oxford 类别编号为1–102；中文为展示名，保留官方英文用于核对。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_NAME = 'convnext_tiny-102-targeted'
CHECKPOINT = ROOT / 'checkpoints' / f'{MODEL_NAME}.pt'
FLOWERS = json.loads((ROOT / 'flower_catalog.json').read_text(encoding='utf-8'))
if [f['id'] for f in FLOWERS] != list(range(1, 103)):
    raise ValueError('花卉类别必须按 Oxford 编号1–102排序，且不能重复或缺失。')
BY_ID = {f['id']: f for f in FLOWERS}
DETAILS = json.loads((ROOT / 'static/flower_details.json').read_text(encoding='utf-8'))
if [f['id'] for f in DETAILS] != [f['id'] for f in FLOWERS]:
    raise ValueError('展示资料必须完整对应102个模型类别。')

def public_flowers():
    # 展示名称和植物资料独立维护，不修改检查点使用的原始类别元数据。
    return [{**f, **detail, 'image': f'/sample/{f["id"]}',
             'aliases': list(dict.fromkeys([f['name'], *detail.get('aliases', [])]))}
            for f, detail in zip(FLOWERS, DETAILS)]
