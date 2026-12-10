# 花卉识别与图鉴 · Flower Atlas

基于 Flask、PyTorch 和 ConvNeXt 的本地 Web 应用。通过浏览器查询 102 类花卉资料；配置模型后，可从本机上传照片、手动裁剪花朵、查看 Top-3 预测与 Grad-CAM 热力图。

A local flower atlas and image classifier for the Oxford Flowers 102 categories. Browse the atlas without model weights; add a compatible checkpoint to enable recognition and Grad-CAM.

## 快速开始

需要 Python 3.13（本地验证环境）。在仓库目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe app.py
```

然后访问 <http://127.0.0.1:5050/>。也可以在环境建好后双击 `run.cmd`。Linux / macOS 使用 `.venv/bin/python` 运行相同命令；如锁定版本不适用于你的平台，可按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)选择 CPU 版，再安装 `requirements.txt`。

- **没有权重也能看图鉴。** 仍可按中文名、英文名或学名查询，查看识别特征和来源链接。
- **识别需要另备权重。** 将可信、与本项目类别顺序和模型结构匹配的 `convnext_tiny-102-targeted.pt` 放进 `checkpoints/`，重启后上传自己的 JPG、PNG 或 WebP 照片。通用 ImageNet 权重不能直接替代它。
- **只在本机监听。** 照片用于本地推理，不上传给第三方服务。内置 Flask 开发服务器不用于公网部署。

## 目录

| 位置 | 用途 |
| --- | --- |
| `app.py` | Flask 页面、图鉴 API、图片上传与模型推理 |
| `flowers.py`、`flower_catalog.json`、`static/flower_details.json` | 类别映射与图鉴资料 |
| `backbones.py`、`preprocessing.py`、`explanation.py` | 模型架构、图像预处理和 Grad-CAM |
| `templates/`、`static/` | 页面、样式和交互 |
| `training/`、`tests/` | 数据准备、训练评估脚本和测试 |

## 数据、训练与验证

- 类别与官方划分来自 [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)。若使用该数据集，请从原站获取并核对适用条款。公开仓库不附第三方照片、数据集、训练权重或课程报告。
- 在确认数据使用条件后，可从仓库根目录用 `python -m training.download_data` 获取 Oxford 数据，再运行 `python -m training.prepare_data` 生成划分清单与本地图鉴样本索引。`python -m training.train` 是独立的训练基线，不会生成网页默认加载的定向模型；定向训练脚本还需要本地的基础权重和人工审核清单。
- 无需数据集即可运行基础测试：`python -m unittest tests.test_app tests.test_backbones tests.test_explanation tests.test_data.DataTests.test_display_profiles_preserve_model_catalog -v`。准备好 Oxford 数据后，再运行完整测试：`python -m unittest discover -s tests -v`。
- 原项目在 Oxford 官方 6,149 张测试图上的历史记录为 Top-1 90.71%、Top-3 96.57%。这组结果针对原模型和测试划分，不代表日常拍摄的精度，也未用此公开仓库重新训练复现。模型只从固定的 102 类中排序；得分高不代表照片必然属于其中一类。

仓库公开可见，暂未指定开源许可证。第三方资料的权利不随仓库公开而转移。
