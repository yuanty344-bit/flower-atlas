"""训练和网页共用的图像预处理，模式随模型权重保存。"""
from PIL import Image, ImageOps
from torchvision import transforms

SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

class FitImage:
    """保持比例缩小后补边，保留整张图片，不拉伸花朵。"""
    def __call__(self, image):
        return ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.BILINEAR,
                            color=(124, 116, 104), centering=(0.5, 0.5))

def image_transform(augment=False, mode='center', gentle=False):
    if mode not in ('center', 'full'):
        raise ValueError(f'Unknown image preprocessing: {mode}')
    if mode == 'full':
        spatial = [FitImage()]
        if augment:
            spatial += [transforms.RandomHorizontalFlip(),
                        transforms.ColorJitter(brightness=.1, contrast=.1, saturation=.1)]
    elif augment:
        spatial = [transforms.RandomResizedCrop(SIZE, scale=(.85 if gentle else .7, 1.0)),
                   transforms.RandomHorizontalFlip(),
                   transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.15)]
    else:
        spatial = [transforms.Resize(256), transforms.CenterCrop(SIZE)]
    return transforms.Compose(spatial + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
