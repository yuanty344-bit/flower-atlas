const $ = id => document.getElementById(id);
const csrf = document.querySelector('meta[name="csrf-token"]').content;
let flowers = [], selectedFile = null, previewURL = null, ready = false, busy = false, toastTimer;
function toast(message) {
  $('toast').textContent = message; $('toast').hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $('toast').hidden = true, 5500);
}
async function api(url, options = {}) {
  const response = await fetch(url, options), value = await response.json();
  if (!response.ok) throw new Error(value.error || '请求失败，请重试。');
  return value;
}
function element(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}
function picture(src, alt) {
  if (!src) return element('span', "暂无配图", 'photo-placeholder');
  const img = document.createElement('img'); img.src = src; img.alt = alt; img.loading = 'lazy'; return img;
}
let explainedFile = null, heatmapRequest = 0, heatmapLoaded = false;
function resetHeatmap() {
  heatmapRequest++; heatmapLoaded=false; explainedFile=null;
  $('heatmap-panel').open=false; $('heatmap-images').hidden=true;
  $('heatmap-input').removeAttribute('src'); $('heatmap-overlay').removeAttribute('src');
  $('heatmap-status').textContent=''; $('heatmap-retry').hidden=true;
}
async function loadHeatmap() {
  if(!explainedFile || heatmapLoaded) return;
  const file=explainedFile, token=++heatmapRequest;
  heatmapLoaded=true; $('heatmap-status').textContent='正在生成热力图…'; $('heatmap-retry').hidden=true;
  const body=new FormData(); body.append('image',file);body.append('explain','1');
  try {
    const {explanation:e}=await api('/api/predict',{method:'POST',headers:{'X-CSRF-Token':csrf},body});
    if(token!==heatmapRequest || file!==selectedFile) return;
    if(!e.available) { $('heatmap-status').textContent='这张图片没有形成可用的区域差异，暂不显示热力图。'; return; }
    $('heatmap-input').src=e.input_image; $('heatmap-overlay').src=e.overlay;
    $('heatmap-caption').textContent=`对“${flowers.find(f=>f.id===e.flower_id).name}”的解释`;
    $('heatmap-images').hidden=false; $('heatmap-status').textContent='';
  } catch(error) {
    if(token!==heatmapRequest) return;
    heatmapLoaded=false; $('heatmap-status').textContent=error.message; $('heatmap-retry').hidden=false;
  }
}
$('heatmap-panel').addEventListener('toggle',()=> {if($('heatmap-panel').open) loadHeatmap();});
$('heatmap-retry').addEventListener('click',loadHeatmap);
let originalFile = null;
function chooseFile(file, cropped = false) {
  if (!file) return;
  if (file.size > 8 * 1024 * 1024) return toast('请选择小于 8 MB 的图片。');
  if (!cropped) originalFile = file;
  resetHeatmap();
  selectedFile = file;
  $('crop-tools').hidden = false;
  $('restore-image').hidden = !cropped;
  $('crop-state').textContent = cropped ? '已裁剪' : '';
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = URL.createObjectURL(file);
  $('preview').src = previewURL; $('preview').hidden = false; $('upload-hint').hidden = true;
  $('file-name').textContent = file.name; $('predict').disabled = !ready || busy;
  $('result').hidden = true; $('result-empty').hidden = false;
}
document.querySelectorAll('nav button').forEach(button => button.addEventListener('click', () => {
  document.querySelectorAll('.panel').forEach(panel => panel.classList.toggle('active', panel.id === button.dataset.tab));
  document.querySelectorAll('nav button').forEach(item => {
    const active = item === button; item.classList.toggle('active', active); item.setAttribute('aria-pressed', String(active));
  });
}));
$('image-file').addEventListener('change', e => chooseFile(e.target.files[0]));
$('preview').addEventListener('error', () => {
  originalFile = null; $('crop-tools').hidden = true;
  selectedFile = null; $('predict').disabled = true; $('preview').hidden = true; $('upload-hint').hidden = false;
  toast('无法读取图片，请换一张 JPG、PNG 或 WebP。');
});
for (const type of ['dragenter', 'dragover']) $('drop-zone').addEventListener(type, e => {
  e.preventDefault(); $('drop-zone').classList.add('dragging');
});
for (const type of ['dragleave', 'drop']) $('drop-zone').addEventListener(type, e => {
  e.preventDefault(); $('drop-zone').classList.remove('dragging');
  if (type === 'drop') chooseFile(e.dataTransfer.files[0]);
});
$('predict').addEventListener('click', async () => {
  if (!selectedFile || busy) return;
  const submittedFile = selectedFile; busy = true; resetHeatmap();
  $('predict').disabled = true; $('predict').textContent = '识别中…';
  const body = new FormData(); body.append('image', submittedFile);
  try {
    const result = await api('/api/predict', {method:'POST', headers:{'X-CSRF-Token':csrf}, body});
    if (selectedFile !== submittedFile) return;
    const best = flowers.find(f => f.id === result.predictions[0].flower_id);
    $('flower-name').textContent = best.name; $('flower-english').textContent = best.english; $('flower-tip').textContent = best.tip;
    $('predictions').replaceChildren(); $('remaining-predictions').replaceChildren();
    $('more-results').open = false;
    const remaining = result.remaining_predictions || [];
    const remainingScore = remaining.reduce((sum, item) => sum + item.score, 0) * 100;
    const scoreText = score => (score * 100).toFixed(1);
    for (const [index, prediction] of [...result.predictions, ...remaining].entries()) {
      if (scoreText(prediction.score) === '0.0') continue;
      const flower = flowers.find(f => f.id === prediction.flower_id), row = element('div', undefined, 'candidate');
      const nameButton = element('button', flower.name, 'candidate-name');
      nameButton.type = 'button'; nameButton.setAttribute('aria-label', `查看${flower.name}资料`);
      nameButton.addEventListener('click', () => flowerDetail(flower));
      row.append(nameButton, element('span', `${scoreText(prediction.score)}%`, 'score'));
      $(index < 3 ? 'predictions' : 'remaining-predictions').append(row);
    }
    $('more-results').hidden = remaining.length === 0;
    $('remaining-total').textContent = `其余结果 · 合计${remainingScore > 0 && remainingScore < 0.05 ? '<0.1' : remainingScore.toFixed(1)}%`;
    $('remaining-empty').hidden = $('remaining-predictions').childElementCount > 0;
    $('result-empty').hidden = true; $('result').hidden = false; explainedFile=submittedFile;
  } catch (error) { toast(error.message); }
  finally { busy = false; $('predict').disabled = !ready || !selectedFile; $('predict').textContent = '开始识别'; }
});
function flowerDetail(flower) {
  const area = $('flower-detail');
  const photo = element('div', undefined, 'detail-photo');
  photo.append(picture(flower.image, flower.name));
  const copy = element('div', undefined, 'detail-copy');
  const title = element('h2', flower.name); title.id = 'detail-title';
  copy.append(title, element('p', flower.scientific, 'scientific'), element('p', flower.family, 'family'));
  const features = element('ul');
  for (const feature of flower.features) features.append(element('li', feature));
  copy.append(element('h3', '辨识特征'), features,
    element('h3', '生长习性'), element('p', flower.habit),
    element('h3', '如何区分'), element('p', flower.comparison));
  if (flower.name_note) copy.append(element('p', flower.name_note, 'name-note'));
  const sources = element('details', undefined, 'detail-sources');
  sources.append(element('summary', '资料来源与类别名称'));
  sources.append(element('p', `数据集英文类别：${flower.english}`));
  for (const source of flower.sources || []) {
    const link = element('a', source.label); link.href = source.url; link.target = '_blank'; link.rel = 'noopener noreferrer'; sources.append(link);
  }
  copy.append(sources);
  area.replaceChildren(photo, copy);
  $('flower-dialog').showModal();
  $('flower-dialog').scrollTop = 0;
}
$('close-dialog').addEventListener('click', () => $('flower-dialog').close());
function renderAtlas() {
  const q = $('atlas-search').value.trim().toLowerCase();
  const items = flowers.filter(f => [f.name, f.english, f.scientific, f.family, ...f.aliases].join(' ').toLowerCase().includes(q));
  $('flower-grid').replaceChildren();
  for (const flower of items) {
    const card = element('button', undefined, 'flower-card'), copy = element('div', undefined, 'card-copy');
    card.append(picture(flower.image, flower.name)); copy.append(element('h3', flower.name), element('small', flower.family)); card.append(copy);
    card.addEventListener('click', () => flowerDetail(flower)); $('flower-grid').append(card);
  }
  if (!items.length) $('flower-grid').append(element('div', '没有找到这个花名。', 'empty'));
}
$('atlas-search').addEventListener('input', renderAtlas);
async function init() {
  flowers = await api('/api/flowers'); renderAtlas();
  const status = await api('/api/status');
  ready = status.model_ready;
  $('predict').disabled = !ready || !selectedFile || busy;
  $('model-status').textContent = ready ? '模型已就绪，可开始识别。' : (status.error || '模型尚未准备好，请检查启动窗口。');
}
init().catch(error => { $('model-status').textContent = '连接失败，请刷新页面。'; toast(error.message); });

let cropURL = null, cropRect = {x: .1, y: .1, w: .8, h: .8}, cropStart = null;
function paintCrop() {
  Object.assign($('crop-box').style, {left: `${cropRect.x*100}%`, top: `${cropRect.y*100}%`, width: `${cropRect.w*100}%`, height: `${cropRect.h*100}%`});
}
$('open-crop').addEventListener('click', () => {
  if (!originalFile) return;
  $('crop-error').textContent = '';
  cropURL = URL.createObjectURL(originalFile);
  $('apply-crop').disabled = true;
  $('crop-image').src = cropURL;
  cropRect = {x:.1,y:.1,w:.8,h:.8}; paintCrop();
  $('crop-dialog').showModal();
});
$('crop-image').addEventListener('load', () => { $('apply-crop').disabled = false; });
$('crop-image').addEventListener('error', () => { toast('图片无法读取，无法裁剪。'); $('crop-dialog').close(); });
$('cancel-crop').addEventListener('click', () => $('crop-dialog').close());
$('crop-dialog').addEventListener('close', () => { if(cropURL) URL.revokeObjectURL(cropURL); cropURL=null; cropStart=null; });
function cropPoint(e) {
  const r=$('crop-stage').getBoundingClientRect();
  return {x:Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),y:Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))};
}
$('crop-stage').addEventListener('pointerdown', e => {
  if(e.button !== 0 || $('apply-crop').disabled) return;
  e.preventDefault(); cropStart=cropPoint(e); $('crop-stage').setPointerCapture(e.pointerId);
});
$('crop-stage').addEventListener('pointermove', e => {
  if(!cropStart) return;
  const p=cropPoint(e); cropRect={x:Math.min(p.x,cropStart.x),y:Math.min(p.y,cropStart.y),w:Math.abs(p.x-cropStart.x),h:Math.abs(p.y-cropStart.y)}; paintCrop();
});
for(const event of ['pointerup','pointercancel']) $('crop-stage').addEventListener(event, () => {cropStart=null;});
$('apply-crop').addEventListener('click', () => {
  const im=$('crop-image'), source=originalFile;
  const x=Math.round(cropRect.x*im.naturalWidth), y=Math.round(cropRect.y*im.naturalHeight);
  const w=Math.min(im.naturalWidth-x,Math.round(cropRect.w*im.naturalWidth)), h=Math.min(im.naturalHeight-y,Math.round(cropRect.h*im.naturalHeight));
  if(w<32 || h<32) return $('crop-error').textContent = '选区太小，请框选更大的区域。';
  const canvas=document.createElement('canvas'), scale=Math.min(1,1800/Math.max(w,h));
  canvas.width=Math.round(w*scale); canvas.height=Math.round(h*scale);
  if(Math.min(canvas.width,canvas.height)<32) return $('crop-error').textContent = '选区太窄，请框选更宽的区域。';
  const ctx=canvas.getContext('2d'); ctx.fillStyle='white';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(im,x,y,w,h,0,0,canvas.width,canvas.height);
  $('apply-crop').disabled=true;
  canvas.toBlob(blob => {
    $('apply-crop').disabled=false;
    if(!blob) return $('crop-error').textContent = '裁剪失败，请重试。';
    if(originalFile!==source || !$('crop-dialog').open) return;
    chooseFile(new File([blob],source.name.replace(/\.[^.]+$/, '')+'-裁剪.jpg',{type:'image/jpeg'}),true);
    $('crop-dialog').close();
  },'image/jpeg',.95);
});
$('restore-image').addEventListener('click', () => { if(originalFile) chooseFile(originalFile); });
