"""ConvNeXt Grad-CAM：对第一候选logit求梯度，无hook、不更新模型。"""
import base64
import io
import torch
from torch.nn import functional as F
from PIL import Image


def gradcam(activations, logits, target):
    gradients, = torch.autograd.grad(logits[0, target], activations)
    heat = (gradients.mean(dim=(2, 3), keepdim=True) * activations).sum(1).relu()
    if not torch.isfinite(heat).all():
        raise ValueError('热力图计算失败，请重试。')
    maximum = heat.max()
    if maximum <= 1e-12 or (maximum - heat.min()) <= 1e-12:
        return None
    return (heat / maximum).detach()


def png_url(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def explain(holder, image):
    if holder['architecture'] != 'convnext_tiny':
        raise ValueError('当前模型不支持热力图。')
    model = holder['model']
    x = holder['transform'](image).unsqueeze(0)
    with torch.no_grad():
        spatial = model.features(x)
    with torch.enable_grad():
        spatial = spatial.detach().requires_grad_(True)
        features = model.classifier(model.avgpool(spatial))
        logits = holder['head']((features-holder['mean'])/holder['std'])
        target = int(logits.argmax(1).item())
        heat = gradcam(spatial, logits, target)
    result = {'target_index': target, 'method': 'Grad-CAM', 'available': heat is not None}
    if heat is None:
        return result
    # 反归一化同一个模型输入，避免把中心裁剪热图错误拉伸到整张原图。
    transform = holder['transform']
    mean = x.new_tensor(transform.mean).view(1, 3, 1, 1)
    std = x.new_tensor(transform.std).view(1, 3, 1, 1)
    rgb = (x*std+mean).clamp(0, 1)[0].permute(1, 2, 0)
    heat = F.interpolate(heat.unsqueeze(1), size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
    colors = torch.stack((heat, .2 + .5*(1-(2*heat-1).abs()), 1-heat), dim=-1)
    overlay = (.55*rgb+.45*colors).clamp(0, 1)
    result.update(input_image=png_url((rgb*255).round().byte().numpy()),
                  overlay=png_url((overlay*255).round().byte().numpy()))
    return result
