"""固定三类补图候选；来源标签+视觉审核，不按模型分数筛选。"""
import json, urllib.request, urllib.parse, hashlib, time
from collections import Counter
from PIL import Image, ImageOps, ImageDraw
from flowers import ROOT
from training.prepare_supplement import phash
RUN=ROOT/'reports/targeted-supplement'
DATA=ROOT/'data/targeted-supplement'
TARGETS={4:'Lathyrus odoratus',11:'Antirrhinum majus',96:'Camellia japonica'}
def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'FlowerAtlasCourseProject/1.0'}),timeout=20) as r:return r.read()
        except Exception:
            if attempt==2:raise
            time.sleep(1)
def main():
    RUN.mkdir(parents=True, exist_ok=True);DATA.mkdir(exist_ok=True)
    if (RUN/'candidates.json').exists():raise SystemExit('Candidates already locked')
    excluded_ids=set();blocked=[]
    def walk(x):
        if isinstance(x,dict):
            if x.get('photo_id'):excluded_ids.add(x['photo_id'])
            if x.get('phash'):blocked.append(int(x['phash']))
            for v in x.values():walk(v)
        elif isinstance(x,list):
            for v in x:walk(v)
    for p in (ROOT/'reports/evaluation').glob('*.json'):walk(json.loads(p.read_text(encoding='utf-8')))
    blocked.extend(json.loads((ROOT/'data/oxford-phashes.json').read_text()).values())
    walk(json.loads((ROOT/'reports/supplement/candidates.json').read_text(encoding='utf-8')))
    rows=[];rejected=[]
    for cid,name in TARGETS.items():
        observers=Counter();count=0
        for page in range(1,4):
            q=urllib.parse.urlencode(dict(taxon_name=name,photos='true',photo_license='cc0,cc-by,cc-by-sa',quality_grade='research',per_page=100,page=page,order_by='id',order='desc',d2='2025-12-31'))
            records=json.loads(get('https://api.inaturalist.org/v1/observations?'+q))['results']
            for obs in records:
                taxon=obs.get('taxon',{})
                if taxon.get('name')!=name or observers[obs['user']['id']]>=2:continue
                for photo in obs.get('photos',[])[:1]:
                    if photo['id'] in excluded_ids or photo.get('license_code') not in ['cc0','cc-by','cc-by-sa']:continue
                    url=photo['url'].replace('/square.','/medium.')
                    path=DATA/f'{cid:03d}-{photo["id"]}.jpg'
                    try:
                        raw=get(url);path.write_bytes(raw)
                        with Image.open(path) as im:
                            if min(im.size)<180:raise ValueError('small')
                            im.verify()
                        value=phash(path)
                        if any((value^int(other)).bit_count()<=8 for other in blocked):raise ValueError('near duplicate')
                    except Exception as e:
                        rejected.append(dict(photo_id=photo['id'],reason=str(e)[:150]))
                        if path.exists():path.unlink()
                        continue
                    blocked.append(value);excluded_ids.add(photo['id']);observers[obs['user']['id']]+=1;count+=1
                    rows.append(dict(index=len(rows)+1,file=str(path.relative_to(ROOT)),label=cid-1,flower_id=cid,taxon=name,observation_id=obs['id'],observer_id=obs['user']['id'],photo_id=photo['id'],source=obs['uri'],image_url=url,license=photo['license_code'],attribution=photo.get('attribution',''),sha256=hashlib.sha256(raw).hexdigest(),phash=str(value)))
                    print(f'class {cid}: {count}/30',flush=True)
                    if count>=30:break
                if count>=30:break
            if count>=30 or not records:break
    (RUN/'candidates.json').write_text(json.dumps(dict(targets=TARGETS,policy='Research-grade exact species; <=2 photos per observer/class; pHash distance >8 against Oxford all splits, prior supplement and external evaluation; no model-score filter',rows=rows,rejected=rejected),ensure_ascii=False,indent=2),encoding='utf-8')
    for page in range((len(rows)+19)//20):
        canvas=Image.new('RGB',(1000,800),'white');draw=ImageDraw.Draw(canvas)
        for k,r in enumerate(rows[page*20:page*20+20]):
            with Image.open(ROOT/r['file']) as im:thumb=ImageOps.contain(im.convert('RGB'),(240,170))
            x=(k%4)*250;y=(k//4)*160
            thumb=ImageOps.contain(thumb,(240,130));canvas.paste(thumb,(x,y));draw.text((x,y+132),f"{r['index']} | class {r['flower_id']}",fill='black')
        canvas.save(RUN/f'review-{page+1}.jpg')
    print('Saved candidates:',len(rows),flush=True)
if __name__=='__main__':main()
