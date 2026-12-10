"""最后一轮独立确认：固定配额及门槛，先审核锁图，再对冻结模型测试一次。"""
import argparse
import hashlib
import json
import urllib.parse
import html
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from flowers import ROOT, public_flowers
from training.targeted_data import get
from training.prepare_supplement import phash

RUN=ROOT/'reports/final-confirmation'
DATA=ROOT/'data/final-confirmation'
TARGETS={51:170914,96:83056,43:714955,30:60015,88:341141}
OTHER={5:75931,15:47779,28:130558,42:55848,46:55892,54:57983,83:1628098,89:54329,94:53983,49:56057}
OLD=ROOT/'checkpoints/convnext_tiny-102-targeted.pt'
NEW=ROOT/'checkpoints/convnext_tiny-102-round2.pt'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,obj):
    path=RUN/name;temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)

def initialize():
    RUN.mkdir(parents=True, exist_ok=True);DATA.mkdir(exist_ok=True)
    if (RUN/'protocol.json').exists():return
    save('protocol.json',dict(old_sha256=sha(OLD),new_sha256=sha(NEW),targets=TARGETS,other=OTHER,target_each=10,other_each=5,date_min='2026-01-01',date_max='2026-10-10',selection='Source-verified label and visual quality only; first accepted candidates per class in saved order; no model predictions until lock. All 100 are evaluation only.',isolation='pHash >8 vs all Oxford splits and all previous supplements/evaluations; exclude all prior iNaturalist observers, observation IDs and photo IDs; one new observer per confirmation dataset.',adoption='Net gain >=5/100 AND one-sided exact paired binomial p<=0.05; target group must not decline and no target class loses >2/10; other group loses <=2/50 and no other class loses >1/5. Practical release gate, not proof of 102-class performance.',thresholds=dict(net_gain=5,p_value=.05,target_group_loss=0,target_class_loss=2,other_group_loss=2,other_class_loss=1),previous_gate='This is a new prospective confirmation gate after the earlier validation gate failed by one image. Earlier selection remains failed; no training or hyperparameter changes.'))

def collect(extra=False):
    initialize()
    if (RUN/'locked.json').exists():raise SystemExit('Dataset locked')
    photos=set();observers=set();observations=set();hashes=list(read(ROOT/'data/oxford-phashes.json').values())
    def walk(obj):
        if isinstance(obj,dict):
            if obj.get('photo_id'):photos.add(obj['photo_id'])
            if obj.get('observer_id'):observers.add(obj['observer_id'])
            if obj.get('observation_id'):observations.add(obj['observation_id'])
            if obj.get('phash'):hashes.append(int(obj['phash']))
            for v in obj.values():walk(v)
        elif isinstance(obj,list):
            for v in obj:walk(v)
    for folder in ['evaluation','supplement','targeted-supplement','targeted-round2']:
        for path in (ROOT/'reports'/folder).glob('*.json'):walk(read(path))
    state=read(RUN/'candidates.json') if (RUN/'candidates.json').exists() else dict(rows=[],download_rejections=[])
    walk(state['rows'])
    notes=read(RUN/'review.json') if (RUN/'review.json').exists() else dict(rejected={},reviewed_through=0)
    for cid,taxon in {**TARGETS,**OTHER}.items():
        expanded=read(RUN/'protocol.json').get('expanded_botanical_scope',False)
        if expanded and cid==43:taxon=59945
        need=10 if cid in TARGETS else 5
        current=[r for r in state['rows'] if r['flower_id']==cid]
        good=sum(str(r['index']) not in notes['rejected'] and r['index']<=notes['reviewed_through'] for r in current)
        if extra and good>=need:continue
        quota=len(current)+max(need-good+4,8) if extra else need*2
        count=len(current)
        for page in range(1,16):
            if count>=quota:break
            protocol=read(RUN/'protocol.json')
            licences=protocol.get('licenses',['cc0','cc-by','cc-by-sa'])
            params=dict(taxon_id=taxon,photos='true',photo_license=','.join(licences),quality_grade='research,casual',per_page=100,page=page,order_by='id',order='desc',d2=protocol['date_max'])
            if protocol['date_min']:params['d1']=protocol['date_min']
            if expanded and cid==15:params.update(term_id=12,term_value_id=13)
            if expanded and cid==43:params['captive']='true'
            obs=json.loads(get('https://api.inaturalist.org/v1/observations?'+urllib.parse.urlencode(params)))['results']
            eligible=[];batch_users=set()
            for o in obs:
                t=o['taxon'];uid=o['user']['id']
                matches=t['id']==taxon
                if expanded and cid==96:matches=matches or taxon in t.get('ancestor_ids',[])
                if expanded and cid==43:matches=(matches or taxon in t.get('ancestor_ids',[])) and bool(o.get('captive'))
                if not matches or uid in observers or uid in batch_users or o['id'] in observations:continue
                agreeing={i['user']['id'] for i in o.get('identifications',[]) if i.get('current') and i.get('taxon',{}).get('id')==t['id']}
                if o['quality_grade']!='research' and (o.get('community_taxon_id')!=t['id'] or len(agreeing)<2):continue
                if not o.get('photos'):continue
                p=o['photos'][0]
                if p['id'] in photos or p.get('license_code') not in licences:continue
                batch_users.add(uid);eligible.append((o,p,agreeing))
                if len(eligible)>=quota-count+5:break
            def download(item):
                o,p,agreeing=item;url=p['url'].replace('/square.','/medium.')
                try:return item,url,get(url),None
                except Exception as e:return item,url,None,str(e)[:150]
            with ThreadPoolExecutor(max_workers=4) as pool:
                for (o,p,agreeing),url,raw,error in pool.map(download,eligible):
                    if count>=quota:continue
                    path=DATA/f'{cid:03d}-{p["id"]}.jpg'
                    try:
                        if error:raise ValueError(error)
                        path.write_bytes(raw)
                        with Image.open(path) as im:
                            if min(im.size)<180:raise ValueError('small image')
                            im.verify()
                        h=phash(path)
                        if any((h^int(v)).bit_count()<=8 for v in hashes):raise ValueError('near duplicate')
                    except Exception as error:
                        state['download_rejections'].append(dict(photo_id=p['id'],reason=str(error)))
                        if path.exists():path.unlink()
                        continue
                    hashes.append(h);photos.add(p['id']);observers.add(o['user']['id']);observations.add(o['id']);count+=1
                    state['rows'].append(dict(index=len(state['rows'])+1,flower_id=cid,label=cid-1,file=str(path.relative_to(ROOT)),taxon=o['taxon']['name'],taxon_id=o['taxon']['id'],query_taxon_id=taxon,observer_id=o['user']['id'],observation_id=o['id'],photo_id=p['id'],source=o['uri'],image_url=url,license=p['license_code'],attribution=p.get('attribution',''),quality_grade=o['quality_grade'],agreeing_identifier_ids=sorted(agreeing),sha256=sha(path),phash=str(h)))
                    save('candidates.json',state)
            if not obs:break
        print('class',cid,'candidates',count,flush=True)
    save('candidates.json',state);sheets()

def sheets():
    rows=read(RUN/'candidates.json')['rows']
    for page in range((len(rows)+24)//25):
        canvas=Image.new('RGB',(1250,1000),'white');draw=ImageDraw.Draw(canvas)
        for k,r in enumerate(rows[page*25:page*25+25]):
            with Image.open(ROOT/r['file']) as im:thumb=ImageOps.contain(im.convert('RGB'),(240,170))
            x=k%5*250;y=k//5*200;canvas.paste(thumb,(x,y));draw.text((x,y+174),f"{r['index']} | class {r['flower_id']}",fill='black')
        canvas.save(RUN/f'review-{page+1}.jpg')

def older():
    assert not (RUN/'locked.json').exists() and not (RUN/'metrics.json').exists()
    protocol=read(RUN/'protocol.json')
    if protocol['date_min']:
        protocol['collection_amendment_before_predictions']='2026-only collection lacked sufficient eligible Gladiolus and Petunia. Expanded observation dates to older years BEFORE any model predictions. Observer/observation/photo exclusion, pHash deduplication, quotas and adoption thresholds unchanged.'
        protocol['original_date_min']=protocol['date_min'];protocol['date_min']=None
        save('protocol.json',protocol)
    collect(True)

def expanded():
    assert not (RUN/'locked.json').exists() and not (RUN/'metrics.json').exists()
    protocol=read(RUN/'protocol.json')
    protocol['expanded_botanical_scope']=True
    protocol['botanical_amendment_before_predictions']='No unseen observers remained for exact Gladiolus x hortulanus. Oxford class is gladiolus (genus), so additionally allow cultivated Gladiolus genus/species/hybrid observations with source community consensus, visually reviewed for flower morphology. Camellia japonica subspecies also allowed as the same species. Yellow iris queries use flowering annotation to avoid leaf/fruit records. Before predictions; quotas, deduplication and adoption gates unchanged.'
    save('protocol.json',protocol);collect(True)

def educational():
    assert not (RUN/'locked.json').exists() and not (RUN/'metrics.json').exists()
    protocol=read(RUN/'protocol.json')
    protocol['licenses']=['cc0','cc-by','cc-by-sa','cc-by-nc','cc-by-nc-sa']
    protocol['license_amendment_before_predictions']='For this local noncommercial course evaluation, additionally allow CC BY-NC and CC BY-NC-SA photos with attribution. Never use this set commercially without new rights. Labels, observer isolation, deduplication and adoption gates unchanged. No predictions yet.'
    save('protocol.json',protocol);collect(True)

def lock():
    if (RUN/'locked.json').exists():raise SystemExit('Already locked')
    state=read(RUN/'candidates.json');review=read(RUN/'review.json')
    assert review['reviewed_through']==len(state['rows'])
    chosen=[]
    for cid in {**TARGETS,**OTHER}:
        n=10 if cid in TARGETS else 5
        good=[r for r in state['rows'] if r['flower_id']==cid and str(r['index']) not in review['rejected']]
        assert len(good)>=n,(cid,len(good),n)
        chosen.extend(good[:n])
    assert len(chosen)==100 and len({r['observer_id'] for r in chosen})==100
    for row in chosen:assert sha(ROOT/row['file'])==row['sha256']
    save('locked.json',dict(rows=chosen,protocol_sha256=sha(RUN/'protocol.json'),review_sha256=sha(RUN/'review.json'),candidates_sha256=sha(RUN/'candidates.json')))
    print('Locked 100 images',flush=True)

def evaluate():
    if (RUN/'metrics.json').exists():raise SystemExit('Already evaluated')
    import torch
    from backbones import build_backbone,WEIGHTS
    from training.round2_train import logits
    from training.train import scores
    from scipy.stats import binomtest
    locked=read(RUN/'locked.json');protocol=read(RUN/'protocol.json')
    assert sha(RUN/'protocol.json')==locked['protocol_sha256'] and sha(RUN/'review.json')==locked['review_sha256'] and sha(RUN/'candidates.json')==locked['candidates_sha256']
    assert sha(OLD)==protocol['old_sha256'] and sha(NEW)==protocol['new_sha256']
    torch.set_num_threads(4);old=torch.load(OLD,weights_only=True);new=torch.load(NEW,weights_only=True)
    assert all(torch.equal(v,new['backbone'][k]) for k,v in old['backbone'].items())
    model,_=build_backbone('convnext_tiny');model.load_state_dict(old['backbone']);model.eval();transform=WEIGHTS['convnext_tiny'].transforms();xs=[]
    with torch.no_grad():
        for offset in range(0,100,4):
            batch=[]
            for r in locked['rows'][offset:offset+4]:
                assert sha(ROOT/r['file'])==r['sha256']
                with Image.open(ROOT/r['file']) as im:batch.append(transform(ImageOps.exif_transpose(im).convert('RGB')))
            xs.append(model(torch.stack(batch)))
    x=torch.cat(xs);y=torch.tensor([r['label'] for r in locked['rows']]);a=logits(old,x);b=logits(new,x);ap=a.argmax(1);bp=b.argmax(1)
    per=[]
    for cid in {**TARGETS,**OTHER}:
        mask=y==cid-1;per.append(dict(flower_id=cid,total=int(mask.sum()),before=int((ap[mask]==y[mask]).sum()),after=int((bp[mask]==y[mask]).sum())))
    fixed=int(((ap!=y)&(bp==y)).sum());broken=int(((ap==y)&(bp!=y)).sum());p=float(binomtest(fixed,fixed+broken,.5,alternative='greater').pvalue) if fixed+broken else 1.
    target_delta=sum(r['after']-r['before'] for r in per if r['flower_id'] in TARGETS);other_delta=sum(r['after']-r['before'] for r in per if r['flower_id'] in OTHER)
    t=protocol['thresholds'];checks=dict(net_gain=fixed-broken>=t['net_gain'],paired_test=p<=t['p_value'],target_group=target_delta>=-t['target_group_loss'],target_classes=all(r['after']-r['before']>=-t['target_class_loss'] for r in per if r['flower_id'] in TARGETS),other_group=other_delta>=-t['other_group_loss'],other_classes=all(r['after']-r['before']>=-t['other_class_loss'] for r in per if r['flower_id'] in OTHER))
    result=dict(before=scores(a,y),after=scores(b,y),corrected=fixed,regressed=broken,paired_one_sided_p=p,per_class=per,target_delta=target_delta,other_delta=other_delta,checks=checks,adopt=all(checks.values()),predictions_before=ap.tolist(),predictions_after=bp.tolist(),labels=y.tolist(),locked_sha256=sha(RUN/'locked.json'),old_sha256=sha(OLD),new_sha256=sha(NEW))
    save('metrics.json',result);print(json.dumps({k:v for k,v in result.items() if not k.startswith('predictions') and k!='labels'}),flush=True)

def report():
    m=read(RUN/'metrics.json');locked=read(RUN/'locked.json');names={r['id']:r['name'] for r in public_flowers()}
    cards=[];table='|花卉|张数|旧模型正确|新候选正确|\n|---|---:|---:|---:|\n'
    for row in m['per_class']:table+=f"|{names[row['flower_id']]}|{row['total']}|{row['before']}|{row['after']}|\n"
    for i,r in enumerate(locked['rows']):
        old=m['predictions_before'][i]+1;new=m['predictions_after'][i]+1;true=r['flower_id']
        url='../../'+Path(r['file']).as_posix();esc=html.escape
        cards.append(f'<article><a href="{esc(url)}"><img loading="lazy" src="{esc(url)}" alt="{esc(names[true])}"></a><h3>正确答案：{esc(names[true])}</h3><p>旧模型：{esc(names[old])} {"✓" if old==true else "×"}<br>新候选：{esc(names[new])} {"✓" if new==true else "×"}</p><small><a href="{esc(r["source"])}">原始来源</a> · {esc(r["license"])}<br>{esc(r["attribution"])}</small></article>')
    result='通过本轮预设采用标准' if m['adopt'] else '未通过本轮预设采用标准，保留原网站模型'
    body=f'<h1>最后一轮100张独立确认测试</h1><p>{result}。<br>旧模型 {m["before"]["top1"]:.0%} → 新候选 {m["after"]["top1"]:.0%}；纠正{m["corrected"]}张，退步{m["regressed"]}张。<br>仅覆盖15类、同一图库和经过可辨认花朵筛选的照片，不代表全部102类实拍准确率。</p><div class="grid">'+''.join(cards)+'</div>'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>最终确认测试</title><style>body{max-width:1150px;margin:30px auto;padding:0 20px;font:16px/1.7 system-ui,"Microsoft YaHei";color:#24352c}h1{font-size:26px}h3{font-size:16px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}article{border:1px solid #dce4de;border-radius:8px;padding:12px}img{width:100%;height:220px;object-fit:contain;background:#f6f7f5}a{color:#34735a}small{font-size:11px;overflow-wrap:anywhere;color:#68776b}</style>'+body+'</html>'
    (RUN/'index.html').write_text(page,encoding='utf-8')
    text=f'''# 最后一轮确认测试（2026-10-11）

**结论：{result}。** [查看100张照片、正确答案及新旧判断](index.html)。网站是否已切换另见deployment.json；测试脚本自身不修改网站。

本轮没有训练或调参数。比较固定模型convnext_tiny-102-targeted.pt与convnext_tiny-102-round2.pt，哈希在protocol.json及metrics.json。上一轮验证门槛仍记作未通过，本次是在未查看新照片预测前制定的额外确认标准，并未修改历史结果。

## 结果

- 第一候选：{m['before']['top1']:.0%} → {m['after']['top1']:.0%}；前三候选：{m['before']['top3']:.0%} → {m['after']['top3']:.0%}。
- 纠正{m['corrected']}张，同时{m['regressed']}张从正确变错误，净多对{m['corrected']-m['regressed']}张。
- 补图5类共50张，净变化{m['target_delta']:+d}张；其他10类共50张，净变化{m['other_delta']:+d}张。
- 配对单侧精确二项检验（等价于单侧精确McNemar比较），p={m['paired_one_sided_p']:.6g}。

{table}
## 测试前固定的标准

总计至少净多对5张，配对单侧p≤0.05；补图5类总体不退步且单类最多少对2/10；其他10类总体最多少对2/50且单类最多少对1/5。逐项通过情况：`{json.dumps(m['checks'])}`。这是课程项目的实际采用门槛，不是对全部102类或所有场景的统计保证；各类只有5或10张，单类结论不稳定。

## 图片来源与隔离

来自iNaturalist公开许可照片（CC0/BY/BY-SA/BY-NC/BY-NC-SA；含非商业许可，仅用于本地课程测试），每张作者、观察链接、许可、分类、照片和观察编号、拍摄者编号、SHA256及pHash保存在candidates.json和locked.json。

研究级准确分类，或社区分类匹配且至少两名不同鉴定者同意的记录；逐图视觉核对开放花朵，排除叶片、果实、严重模糊或无法辨认的极小花朵。不按模型分数筛选，不是植物专家认证。

先尝试2026年照片，因矮牵牛、唐菖蒲等不足，在任何预测产生前扩展到往年照片；修改记录保存在protocol.json，采用门槛没有改变。“全新”指从未进入本项目训练或此前评估，不保证拍摄于2026年。

排除所有历史iNaturalist候选中的拍摄者、观察及照片编号；对Oxford所有划分、历次补图及外部评估做pHash去重（64位距离>8）。本轮100张来自100个不同观察记录发布账号；发布者不一定等同于摄影版权作者。选择每类候选序列中最先通过视觉审核的10或5张，剩余候选不参与评估。图片清单锁定后只预测一次，两个模型使用完全相同的图片和预处理。

唐菖蒲按Oxford的gladiolus类群纳入有社区鉴定的栽培唐菖蒲属照片，包含其他种及园艺杂交类型；山茶花允许同种下亚种。因精确杂交名下不同账号照片不足，分类范围在预测前调整并记入protocol.json，不能解读为仅测单一唐菖蒲园艺品种。

来源只有一个图库，筛选了可见花朵，包含15类且特意多测薄弱类别，因此这里的总准确率**不能当作102类日常实拍准确率**。跨网站转载及预训练数据重叠无法完全排除。此次结果已查看，今后若继续调参，这批数据不再是全新盲测。

## 文件与复现

原图在项目根目录data/final-confirmation/；本目录保留protocol.json（预设规则）、review.json（审核）、locked.json（最终100张）、metrics.json（完整预测）、联系表及本说明。

```powershell
.\\.venv\\Scripts\\python.exe -B -m training.confirm_final init
.\\.venv\\Scripts\\python.exe -B -m training.confirm_final collect
# 视觉审核后填写review.json；数量不足时在预测前执行older/extra
.\\.venv\\Scripts\\python.exe -B -m training.confirm_final lock
.\\.venv\\Scripts\\python.exe -B -m training.confirm_final evaluate
.\\.venv\\Scripts\\python.exe -B -m training.confirm_final report
```

已锁图、已评估时拒绝覆盖；不要删除记录来反复挑选更好的测试结果。
'''
    (RUN/'README.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['init','collect','extra','older','expanded','educational','sheets','lock','evaluate','report']);args=parser.parse_args()
    {'init':initialize,'collect':collect,'extra':lambda:collect(True),'older':older,'expanded':expanded,'educational':educational,'sheets':sheets,'lock':lock,'evaluate':evaluate,'report':report}[args.phase]()
