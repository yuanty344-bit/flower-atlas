"""训练和网站共用模型结构，以及官方权重对应的预处理。"""
from torch import nn
from torchvision import models
from preprocessing import image_transform

WEIGHTS = {
    'resnet50': models.ResNet50_Weights.IMAGENET1K_V2,
    'convnext_tiny': models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
}

def build_backbone(architecture, pretrained=False):
    if architecture == 'resnet18':
        model = models.resnet18(weights=None)
        model.fc = nn.Identity()
        return model, 512
    if architecture not in WEIGHTS:
        raise ValueError(f'Unknown architecture: {architecture}')
    model = getattr(models, architecture)(weights=WEIGHTS[architecture] if pretrained else None)
    if architecture == 'resnet50':
        model.fc = nn.Identity()
        return model, 2048
    # 保留 ConvNeXt 的最终 LayerNorm 和 Flatten，只移除分类层。
    model.classifier[2] = nn.Identity()
    return model, 768

def inference_transform(state):
    architecture = state.get('architecture', 'resnet18')
    if architecture == 'resnet18':
        return image_transform(mode=state.get('preprocessing', 'center'))
    return WEIGHTS[architecture].transforms()
