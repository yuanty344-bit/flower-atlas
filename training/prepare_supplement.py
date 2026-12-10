"""从TF Flowers准备少量候选训练图片，跨原始全部划分去重并生成审核图。"""
import json
import random
import hashlib
import numpy as np
from scipy.fft import dctn
from PIL import Image, ImageOps, ImageDraw
from flowers import ROOT

def phash(path):
    with Image.open(path) as image:
        array = np.asarray(image.convert('L').resize((32,32)), dtype=float)
    coeff = dctn(array, type=2, norm='ortho')[:8,:8].flatten()
    bits = coeff > np.median(coeff[1:])
    return int.from_bytes(np.packbits(bits).tobytes(), 'big')

def main():
    source = ROOT/'data'/'supplement'/'flower_photos'
    output = ROOT/'reports'/'supplement'
    output.mkdir(exist_ok=True)
    credits = {line.split(' ',1)[0]:line for line in (source/'LICENSE.txt').read_text(encoding='utf-8').splitlines()
               if ' CC-BY by ' in line}
    manifest = json.loads((ROOT/'data'/'manifest.json').read_text(encoding='utf-8'))
    cache = ROOT/'data'/'oxford-phashes.json'
    if cache.exists():
        hashes = json.loads(cache.read_text())
    else:
        hashes = {}
        for split in manifest['splits'].values():
            for row in split:
                hashes[row['file']] = phash(ROOT/'data'/'flowers-102'/'jpg'/row['file'])
        cache.write_text(json.dumps(hashes), encoding='utf-8')
    originals = list(hashes.values())
    seen, chosen, excluded = [], [], []
    # rose 是蔷薇属园艺花类别；sunflower对应向日葵。其他TF类别不自动映射。
    for folder, category in [('roses',74),('sunflowers',54)]:
        paths = sorted((source/folder).glob('*.jpg'))
        random.Random(42).shuffle(paths)
        count = 0
        for path in paths:
            value = phash(path)
            if any((value^other).bit_count()<=8 for other in originals+seen):
                excluded.append(str(path.relative_to(source)))
                continue
            seen.append(value)
            chosen.append(dict(index=len(chosen)+1, file=str(path.relative_to(ROOT)), label=category-1,
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest(), phash=str(value),
                               attribution=credits[path.relative_to(source).as_posix()]))
            count += 1
            if count == 60:
                break
    (output/'candidates.json').write_text(json.dumps(dict(source='TensorFlow Flowers official archive',
        duplicate_filter='64-bit pHash Hamming <=8 against all Oxford splits and selected supplement',
        excluded_duplicates=excluded, rows=chosen),ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'ATTRIBUTION.txt').write_text('TF Flowers images: CC BY 2.0 https://creativecommons.org/licenses/by/2.0/\n\n'+
        '\n'.join(row['attribution'] for row in chosen),encoding='utf-8')
    for page in range((len(chosen)+29)//30):
        canvas = Image.new('RGB',(1000,900),'white')
        draw = ImageDraw.Draw(canvas)
        for offset,row in enumerate(chosen[page*30:(page+1)*30]):
            x,y = (offset%5)*200,(offset//5)*150
            with Image.open(ROOT/row['file']) as image:
                thumb = ImageOps.contain(image.convert('RGB'),(190,122))
            canvas.paste(thumb,(x+(200-thumb.width)//2,y))
            draw.text((x+5,y+126),f'{row["index"]} / class {row["label"]+1}',fill='black')
        canvas.save(output/f'review-{page+1}.jpg')
    print(f'Prepared {len(chosen)} candidates; excluded {len(excluded)} near duplicates.',flush=True)

if __name__=='__main__':
    main()
