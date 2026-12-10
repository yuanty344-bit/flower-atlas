"""五类补图候选：跨历史数据去重，保留来源，支持中断续传。"""
import json
import hashlib
import urllib.parse
import argparse
import random
from PIL import Image, ImageOps, ImageDraw
from flowers import ROOT
from training.targeted_data import get
from training.prepare_supplement import phash

RUN = ROOT / 'reports/targeted-round2'
DATA = ROOT / 'data/targeted-round2'
TARGETS = {51: 170914, 96: 83056, 43: 714955, 30: 60015, 88: 341141}

def split():
    if (RUN/'review.json').exists(): raise SystemExit('Split already locked')
    notes=json.loads((RUN/'review-notes.json').read_text(encoding='utf-8'))
    rows=json.loads((RUN/'candidates.json').read_text(encoding='utf-8'))['rows']
    assert notes['reviewed_through']==len(rows), 'Finish visual review before splitting'
    accepted=[r for r in rows if str(r['index']) not in notes['rejected']]
    previous=json.loads((ROOT/'reports/targeted-supplement/candidates.json').read_text(encoding='utf-8'))['rows']
    old_observers={r['observer_id'] for r in previous}
    test=[];rng=random.Random(20261011)
    for cid in TARGETS:
        eligible=[r for r in accepted if r['flower_id']==cid and r['observer_id'] not in old_observers]
        rng.shuffle(eligible)
        assert len(eligible)>=10, f'Not enough eligible test photos for class {cid}'
        test.extend(eligible[:10])
    test_ids={r['index'] for r in test};test_observers={r['observer_id'] for r in test}
    train=[r for r in accepted if r['observer_id'] not in test_observers]
    grouped_out=[r['index'] for r in accepted if r['index'] not in test_ids and r['observer_id'] in test_observers]
    for cid in TARGETS: assert sum(r['flower_id']==cid for r in train)>=15
    result=dict(method='Assistant visual review of every candidate plus source taxon evidence, before predictions; excludes leaves/fruit, severely obscured, tiny or blurred flowers and composites. Not expert botanical certification.',seed=20261011,test_per_class=10,train_indices=[r['index'] for r in train],test_indices=[r['index'] for r in test],rejected=notes['rejected'],excluded_for_observer_separation=grouped_out,counts={cid:dict(train=sum(r['flower_id']==cid for r in train),test=sum(r['flower_id']==cid for r in test)) for cid in TARGETS})
    (RUN/'review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result['counts']),flush=True)

def main(flowering_camellia=False, garden=False, subspecies=False):
    RUN.mkdir(parents=True, exist_ok=True); DATA.mkdir(exist_ok=True)
    if (RUN/'review.json').exists():
        raise SystemExit('Review already locked')
    blocked = list(json.loads((ROOT/'data/oxford-phashes.json').read_text()).values())
    excluded = set()
    def walk(obj):
        if isinstance(obj, dict):
            if obj.get('photo_id'): excluded.add(obj['photo_id'])
            if obj.get('phash'): blocked.append(int(obj['phash']))
            for value in obj.values(): walk(value)
        elif isinstance(obj, list):
            for value in obj: walk(value)
    for folder in ['evaluation', 'supplement', 'targeted-supplement']:
        for path in (ROOT/'reports'/folder).glob('*.json'):
            walk(json.loads(path.read_text(encoding='utf-8')))
    path = RUN/'candidates.json'
    result = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(rows=[], rejected=[])
    walk(result['rows'])
    def save(): path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    result['policy'] = 'Exact taxon; research grade; CC0/BY/BY-SA; one photo per observer per class; pHash distance >8 vs all Oxford splits and prior supplements/evaluations; no model-score filtering.'
    targets = {96: TARGETS[96]} if flowering_camellia else ({96: TARGETS[96], 43: TARGETS[43]} if garden else TARGETS)
    if subspecies:
        targets={96:1081891}
        result['subspecies_followup']='Research-grade Camellia japonica subsp. japonica (taxon 1081891), flowering annotated; same species as class 96; same review/deduplication policy.'
    if garden: result['garden_followup'] = 'Cultivated casual observations allowed only with exact community taxon and >=2 distinct current agreeing identifiers; still visually reviewed. Quota 85 including earlier candidates.'
    if flowering_camellia: result['camellia_followup'] = 'Additional flowering-annotated observations (term_id=12, term_value_id=13); same taxon, licence and deduplication rules.'
    for cid, taxon_id in targets.items():
        seen = {r['observer_id'] for r in result['rows'] if r['flower_id']==cid}
        count = len(seen)
        quota = 85 if garden or subspecies else 65
        for page in range(1, 9):
            if count >= quota: break
            params = dict(taxon_id=taxon_id, photos='true', photo_license='cc0,cc-by,cc-by-sa', quality_grade='research', per_page=100, page=page, order_by='id', order='desc', d2='2025-12-31')
            if flowering_camellia or subspecies: params.update(term_id=12, term_value_id=13)
            if garden: params['quality_grade']='casual'
            observations=json.loads(get('https://api.inaturalist.org/v1/observations?'+urllib.parse.urlencode(params)))['results']
            for obs in observations:
                if obs['taxon']['id'] != taxon_id or obs['user']['id'] in seen: continue
                if garden:
                    identifiers={i['user']['id'] for i in obs.get('identifications',[]) if i.get('current') and i.get('taxon',{}).get('id')==taxon_id}
                    if not obs.get('captive') or obs.get('community_taxon_id')!=taxon_id or len(identifiers)<2: continue
                photos=obs.get('photos', [])
                if not photos: continue
                photo=photos[0]
                if photo['id'] in excluded or photo.get('license_code') not in ['cc0','cc-by','cc-by-sa']: continue
                url=photo['url'].replace('/square.', '/medium.')
                target=DATA/f'{cid:03d}-{photo["id"]}.jpg'
                try:
                    raw=get(url); target.write_bytes(raw)
                    with Image.open(target) as im:
                        if min(im.size)<180: raise ValueError('small')
                        im.verify()
                    value=phash(target)
                    if any((value^int(other)).bit_count()<=8 for other in blocked): raise ValueError('near duplicate')
                except Exception as exc:
                    result['rejected'].append(dict(photo_id=photo['id'],reason=str(exc)[:150]))
                    if target.exists(): target.unlink()
                    continue
                blocked.append(value);excluded.add(photo['id']);seen.add(obs['user']['id']);count+=1
                result['rows'].append(dict(index=len(result['rows'])+1,file=str(target.relative_to(ROOT)),flower_id=cid,label=cid-1,taxon=obs['taxon']['name'],taxon_id=taxon_id,observer_id=obs['user']['id'],observation_id=obs['id'],photo_id=photo['id'],source=obs['uri'],image_url=url,license=photo['license_code'],attribution=photo.get('attribution',''),sha256=hashlib.sha256(raw).hexdigest(),phash=str(value)))
                result['rows'][-1].update(quality_grade=obs['quality_grade'],community_taxon_id=obs.get('community_taxon_id'),collection_mode='garden_consensus' if garden else ('subspecies' if subspecies else ('flowering' if flowering_camellia else 'research')))
                save(); print(f'class {cid}: {count}/{quota}',flush=True)
                if count>=quota: break
            if not observations: break
        print(f'class {cid} complete: {count}',flush=True)
    save()
    rows=result['rows']
    for page in range((len(rows)+24)//25):
        canvas=Image.new('RGB',(1250,1000),'white');draw=ImageDraw.Draw(canvas)
        for k,row in enumerate(rows[page*25:page*25+25]):
            with Image.open(ROOT/row['file']) as im: thumb=ImageOps.contain(im.convert('RGB'),(240,170))
            x=k%5*250;y=k//5*200;canvas.paste(thumb,(x,y))
            draw.text((x,y+174),f"{row['index']} | class {row['flower_id']}",fill='black')
        canvas.save(RUN/f'review-{page+1}.jpg')
    print('Saved',len(rows),'candidates',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--flowering-camellia',action='store_true');parser.add_argument('--garden',action='store_true');parser.add_argument('--subspecies',action='store_true');parser.add_argument('--split',action='store_true')
    args=parser.parse_args()
    if args.split: split()
    else: main(args.flowering_camellia,args.garden,args.subspecies)
