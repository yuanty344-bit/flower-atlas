"""确认新模型特征维度与线上预处理兼容，不需要下载权重。"""
import unittest
import torch
from PIL import Image
from backbones import build_backbone, inference_transform, WEIGHTS

class BackboneTests(unittest.TestCase):
    def test_feature_dimensions_and_official_preprocessing(self):
        torch.set_num_threads(2)
        image = Image.new('RGB', (320, 240), (80, 120, 40))
        for architecture in ('resnet18', 'resnet50', 'convnext_tiny'):
            with self.subTest(architecture=architecture):
                model, dimension = build_backbone(architecture)
                model.eval()
                tensor = inference_transform({'architecture': architecture})(image)
                self.assertEqual(tuple(tensor.shape), (3, 224, 224))
                if architecture in WEIGHTS:
                    torch.testing.assert_close(tensor, WEIGHTS[architecture].transforms()(image))
                with torch.inference_mode():
                    output = model(tensor.unsqueeze(0))
                self.assertEqual(tuple(output.shape), (1, dimension))
                self.assertTrue(torch.isfinite(output).all())

if __name__ == '__main__':
    unittest.main()
