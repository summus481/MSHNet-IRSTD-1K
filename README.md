# 基于尺度与位置敏感损失的红外小目标检测研究

本项目基于 [MSHNet 原始实现](https://github.com/ying-fu/MSHNet)，在 IRSTD-1K 上比较 IoU Loss 与 SLS Loss。两组实验共用网络结构、数据划分和多尺度监督设置。课程实验版提供训练、测试、损失曲线绘制及同一批测试图像的预测对比。项目内含图像和标注，不附带预训练权重。

![MSHNet 在三幅测试图像上的预测对比](figures/fig5_predictions.png)

由左至右依次为红外图像、真实标注、IoU Loss 和 SLS Loss 的检测结果。红框标记目标或正确检出，蓝框标记漏检，黄框标记虚警。右上角为对应目标的局部放大图。三组样本用于展示不同错误类型，整体性能需结合完整测试集上的指标判断。

## 快速开始

在含有 `main.py` 的项目根目录打开终端。建议使用独立 Python 环境。若使用 GPU，请先安装与机器环境匹配的 PyTorch 和 torchvision，再安装其余依赖。

```bash
python -m pip install -r requirements.txt
python main.py --mode train --loss iou
python main.py --mode train --loss sls
```

两条训练命令各自从头训练，互不覆盖。默认使用可用的 CUDA 设备，也可指定 `--device cpu`。每次运行都会打印独立的结果目录。训练数据默认取自脚本旁的 `IRSTD-1K/`，迁移数据时可用 `--dataset-dir` 指向含有 `trainval.txt` 和 `test.txt` 的目录。

| 设置 | 默认值 |
| --- | --- |
| 输入尺寸 | 256 × 256 |
| 训练批量 / 测试批量 | 4 / 1 |
| 优化器 / 学习率 | AdaGrad / 0.05 |
| 训练轮数 | 400 |
| 预热截止索引 | 5 |

源码从第 0 轮开始计数。默认前 6 轮采用单输出分支，第 7 轮起启用多尺度监督。IoU 组始终调用 `SLSIoULoss(pred, target, 0, 0)` 对应的无平滑 IoU 分支。SLS 组在预热后加入尺度权重和位置惩罚。两组在相同阶段启用相同的预测分支。

## 测试与绘图

下例中将 `runs/IOU_RUN` 和 `runs/SLS_RUN` 换成训练时实际生成的两个目录。测试使用各自的最后一轮权重。

```bash
python main.py --mode test --weight-path runs/IOU_RUN/last.pkl
python main.py --mode test --weight-path runs/SLS_RUN/last.pkl
python compare.py --iou runs/IOU_RUN --sls runs/SLS_RUN
```

- `runs/comparison/loss_comparison.png` 并列绘制两组训练与测试损失曲线。只需曲线时可在对比命令末尾添加 `--curves-only`。
- `runs/comparison/predictions.png` 默认展示 XDU648、XDU46、XDU743。可用 `--samples XDU648 XDU743` 指定测试集中的其他样本组合。预测对比采用 256 × 256 输入，需使用已经完成预热的模型。
- 如需单独重绘一组损失曲线，运行 `python plot_loss.py runs/SLS_RUN`。

### 每次训练保存的文件

| 文件 | 内容 |
| --- | --- |
| `config.json` | 本次运行参数 |
| `loss.csv` | 每轮训练和测试平均损失 |
| `metrics.csv` | 每轮 IoU、Pd 及每百万像素的虚警像素数 |
| `loss.png`、`loss.pdf` | 训练结束后绘制的损失曲线 |
| `last.pkl`、`last.json` | 最近一轮权重、轮次与预测分支配置 |
| `weight.pkl`、`weight.json` | 测试集 IoU 最高轮次的权重和配置，仅供观察 |

请将各权重与同名 JSON 保存在一起。逐轮测试用于观察曲线。若根据测试集选择最佳轮次，结果会受到模型选择的影响。建议采用事先确定的第 400 轮进行比较。

### 指标计算

预测概率大于 0.5 的像素视为前景。IoU 按测试集前景交集与并集的总像素数计算。按八连通区域提取目标，预测与标注的质心距离小于 3 像素时进行一对一匹配。Pd 为检出目标数占真实目标数的比例。Fa 为未匹配预测区域总像素数除以全部图像像素数。CSV 中 IoU、Pd 取值为 0 到 1，Fa 以每百万像素为单位。

## 数据与文件

| 路径 | 内容 |
| --- | --- |
| `IRSTD-1K/img/`、`IRSTD-1K/label/` | 1,001 对红外图像及像素级标注 |
| `IRSTD-1K/trainval.txt`、`IRSTD-1K/test.txt` | 800 张训练图、201 张测试图，两组不重叠 |
| `model/MSHNet.py`、`model/loss.py` | 网络及原始损失函数 |
| `utils/data.py`、`utils/metric.py` | 数据读取、增强及评价指标 |
| `main.py` | 训练、权重保存与测试 |
| `plot_loss.py`、`compare.py` | 损失记录、曲线绘制及定性对比 |
| `figures/` | 课程报告中的四张插图，运行实验不会覆盖它们 |

### 报告插图

[图 2 · MSHNet 架构](figures/fig2_mshnet.png) · [图 3 · 残差块](figures/fig3_resblock.png) · [图 4 · 损失曲线](figures/fig4_loss.png) · [图 5 · 预测对比](figures/fig5_predictions.png)

![两种损失函数的训练与测试曲线](figures/fig4_loss.png)

图 4、图 5 来自此前的课程实验。重新训练涉及随机初始化和数据增强，预测与曲线可能有所不同。文献中的对比表和当前运行生成的指标应分别标明来源。

## 参考与致谢

1. Qiankun Liu 等. [Infrared Small Target Detection with Scale and Location Sensitivity](https://arxiv.org/abs/2403.19366). CVPR 2024. [MSHNet 代码](https://github.com/ying-fu/MSHNet)。
2. Mingjin Zhang 等. ISNet: Shape Matters for Infrared Small Target Detection. CVPR 2022. [IRSTD-1K 数据集及原始项目](https://github.com/RuiZhang97/ISNet)。

原模型及数据集的使用和再分发请遵循各自发布方的许可。课程实验整理版未另行授予第三方代码或数据集的分发许可。
