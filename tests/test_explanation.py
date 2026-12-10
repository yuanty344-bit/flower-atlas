"""用已知空间贡献检验梯度解释，避免输出与类别无关的装饰性热图。"""
import unittest
import torch
from explanation import gradcam

class ExplanationTests(unittest.TestCase):
    def test_target_specific_regions_and_no_parameter_gradients(self):
        a = torch.tensor([[[[4.,0.],[0.,0.]], [[0.,0.],[0.,4.]]]], requires_grad=True)
        weights = torch.eye(2, requires_grad=True)
        logits = a.mean((2,3)) @ weights
        heat = gradcam(a, logits, 0)
        torch.testing.assert_close(heat, torch.tensor([[[1.,0.],[0.,0.]]]))
        self.assertIsNone(weights.grad)
        self.assertIsNone(a.grad)
        logits = a.mean((2,3)) @ weights
        other = gradcam(a, logits, 1)
        torch.testing.assert_close(other, torch.tensor([[[0.,0.],[0.,1.]]]))

    def test_no_positive_evidence_has_no_fabricated_heatmap(self):
        a = torch.ones(1,1,2,2,requires_grad=True)
        self.assertIsNone(gradcam(a, -a.mean((2,3)), 0))
