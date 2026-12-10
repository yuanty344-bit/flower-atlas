"""分段下载官方 TF Flowers 图片包，校验后安全解压。"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import tarfile
import urllib.request
from flowers import ROOT

URL = 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz'
SIZE = 228813984
MD5 = '6f87fb78e9cc9ab41eff2015b380011d'
CHUNK = 1024*1024

def main():
    archive = ROOT/'data'/'tf_flowers_verified.tgz'
    if archive.exists() and hashlib.md5(archive.read_bytes()).hexdigest()==MD5:
        with tarfile.open(archive) as handle:
            handle.extractall(ROOT/'data'/'supplement', filter='data')
        print('Reused verified archive.',flush=True)
        return
    folder = ROOT/'data'/'tf-download-parts'
    folder.mkdir(exist_ok=True)
    def fetch(index):
        start = index*CHUNK
        end = min(SIZE,start+CHUNK)-1
        path = folder/f'{index:04d}.part'
        if path.exists() and path.stat().st_size == end-start+1:
            return
        for attempt in range(3):
            try:
                request = urllib.request.Request(URL, headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(request,timeout=25) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}':
                        raise ValueError('Server did not honor byte range')
                    data = response.read()
                if len(data)!=end-start+1:
                    raise ValueError('Incomplete download')
                path.write_bytes(data)
                return
            except Exception:
                if attempt == 2:
                    raise
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,_ in enumerate(pool.map(fetch,range((SIZE+CHUNK-1)//CHUNK)),1):
            if n%20==0:
                print(f'Downloaded {n} MiB',flush=True)
    with archive.open('wb') as target:
        for path in sorted(folder.glob('*.part')):
            target.write(path.read_bytes())
    assert hashlib.md5(archive.read_bytes()).hexdigest()==MD5, 'Archive checksum mismatch'
    with tarfile.open(archive) as handle:
        handle.extractall(ROOT/'data'/'supplement', filter='data')
    print('Verified and extracted official archive.',flush=True)

if __name__=='__main__':
    main()
