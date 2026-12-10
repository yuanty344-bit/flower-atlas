"""下载官方数据、核对 MD5，安全解压；可重复运行，不重复下载已校验文件。"""
import hashlib
import os
from pathlib import Path
import tarfile
import time
import urllib.request

from flowers import ROOT
DATA = ROOT / 'data' / 'flowers-102'
BASE = 'https://www.robots.ox.ac.uk/~vgg/data/flowers/102/'
# 校验值来源：torchvision.datasets.Flowers102 官方实现。
FILES = {
    'imagelabels.mat': 'e0620be6f572b9609742df49c70aed4d',
    'setid.mat': 'a5357ecc9cb78c4bef273ce3793fc85c',
    '102flowers.tgz': '52808999861908f626f3c1f4e79d11fa',
}

def md5(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'md5').hexdigest()

def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = DATA / name
        if dest.exists() and md5(dest) == expected:
            print(f'Checked: {name}', flush=True)
            continue
        temp = dest.with_suffix(dest.suffix + '.part')
        print(f'Downloading: {BASE + name}', flush=True)
        downloaded, last_log = 0, time.monotonic()
        with urllib.request.urlopen(BASE + name, timeout=60) as response, temp.open('wb') as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if time.monotonic() - last_log > 10:
                    print(f'{name}: {downloaded / 1024**2:.1f} MiB', flush=True)
                    last_log = time.monotonic()
        if md5(temp) != expected:
            raise RuntimeError(f'Checksum mismatch: {name}; partial file retained for inspection')
        os.replace(temp, dest)
        print(f'Verified: {name}', flush=True)
    marker = DATA / '.extracted'
    if not marker.exists() or len(list((DATA / 'jpg').glob('*.jpg'))) != 8189:
        with tarfile.open(DATA / '102flowers.tgz') as archive:
            archive.extractall(DATA, filter='data')
        if len(list((DATA / 'jpg').glob('*.jpg'))) != 8189:
            raise RuntimeError('Unexpected number of images')
        marker.write_text('8189 images; archive MD5 verified', encoding='utf-8')
    print('Ready: 8189 flower images, labels and official splits.', flush=True)

if __name__ == '__main__':
    main()
