"""从已锁定测试结果与缓存输出逐类报告，不重训、不改变模型。"""
import hashlib
import html
import json
import torch
from flowers import ROOT,FLOWERS,CHECKPOINT,MODEL_NAME

def main():
    folder = 'targeted-supplement' if MODEL_NAME == 'convnext_tiny-102-targeted' else 'supplement'
    report=json.loads((ROOT/'reports'/folder/'metrics.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==report['checkpoint_sha256']
    state=torch.load(CHECKPOINT,weights_only=True)
    x,y=torch.load(ROOT/'data'/f'features-comparison-convnext_tiny-{state["signature"]}-test.pt',weights_only=True)
    head=torch.nn.Linear(768,102);head.load_state_dict(state['head'])
    with torch.inference_mode():guesses=head((x-state['mean'])/state['std']).topk(3,dim=1).indices
    assert abs(float((guesses[:,0]==y).float().mean())-report['test']['top1'])<1e-7
    rows=[]
    for index,flower in enumerate(FLOWERS):
        mask=y==index;total=int(mask.sum());correct=int((guesses[mask,0]==index).sum())
        top3=int((guesses[mask]==index).any(dim=1).sum())
        matrix=report['confusion_matrix'][index]
        confused=sorted([dict(id=j+1,name=FLOWERS[j]['name'],count=count) for j,count in enumerate(matrix) if j!=index and count],key=lambda r:-r['count'])[:3]
        rows.append(dict(**flower,count=total,correct=correct,top1=correct/total,top3=top3/total,confused=confused))
    folder=ROOT/'reports'/'all-102';folder.mkdir(parents=True, exist_ok=True)
    summary=dict(test_count=len(y),top1=report['test']['top1'],top3=report['test']['top3'],
                 macro_recall=sum(r['top1'] for r in rows)/102,rows=rows)
    (folder/'classes.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    body=''
    for row in sorted(rows,key=lambda r:(r['top1'],r['id'])):
        confusion='；'.join(f'{c["name"]} {c["count"]}张' for c in row['confused']) or '无'
        body+=f'<tr data-id="{row["id"]}" data-score="{row["top1"]}"><td>{row["id"]}</td><td>{html.escape(row["name"])}<small>{html.escape(row["english"])}</small></td><td>{row["count"]}</td><td>{row["correct"]}</td><td>{row["top1"]:.1%}</td><td>{row["top3"]:.1%}</td><td>{html.escape(confusion)}</td></tr>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>102类花卉测试成绩</title><style>body{font:15px system-ui,"Microsoft YaHei";max-width:1200px;margin:32px auto;padding:0 20px;color:#24352c}h1{font-size:25px}p{line-height:1.8}table{border-collapse:collapse;width:100%}th,td{padding:12px;text-align:left;border-bottom:1px solid #ddd}th{background:#edf3ef;position:sticky;top:0}small{display:block;color:#777}input,select{padding:9px;margin:10px 10px 20px 0;border:1px solid #ccc;border-radius:4px}.table{overflow:auto}</style><h1>102类花卉测试成绩</h1><p>官方测试集6149张 · Top-1 90.42% · Top-3 96.60%<br>本类识别率＝正确张数÷本类测试张数，不是网页上的模型分数。默认把识别率较低的类别放前面。<br>这是原有官方测试成绩的逐类整理，不是新收集的外部照片测试，也没有重新训练模型。</p><input id="q" placeholder="搜索花名或编号"><select id="sort"><option value="score">按识别率从低到高</option><option value="id">按类别编号</option></select><span id="count">102类</span><div class="table"><table><thead><tr><th>编号</th><th>花名</th><th>测试张数</th><th>正确张数</th><th>本类识别率</th><th>前三命中率</th><th>主要误判去向</th></tr></thead><tbody>'''+body+'''</tbody></table></div><script>const rows=[...document.querySelectorAll('tbody tr')];document.querySelector('#q').oninput=e=>{let n=0;rows.forEach(r=>{r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase());if(!r.hidden)n++});document.querySelector('#count').textContent=n+'类'};document.querySelector('#sort').onchange=e=>rows.sort((a,b)=>Number(a.dataset[e.target.value])-Number(b.dataset[e.target.value])).forEach(r=>document.querySelector('tbody').append(r));</script></html>'''
    page=page.replace('Top-1 90.42% · Top-3 96.60%', f"Top-1 {report['test']['top1']:.2%} · Top-3 {report['test']['top3']:.2%}")
    (folder/'index.html').write_text(page,encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'}))
    print(json.dumps(sorted(rows,key=lambda r:r['top1'])[:8],ensure_ascii=False))

if __name__=='__main__':main()
