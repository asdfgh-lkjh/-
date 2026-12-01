# 超快光脉冲的可微代理与逆向设计

面向非线性薛定谔方程（NLSE），本项目构建基于本征正交分解（POD）和多层感知机（MLP）的降阶神经代理，研究非线性光纤脉冲传播的快速预测与逆向参数设计。代理提供可微的参数—复场映射；最终候选使用分步傅里叶法（SSFM）进行物理回验。

![POD-NN 训练与逆向设计流程](figures/v4/02_method.png)

## 研究内容

- **正向预测**：由输入振幅、啁啾和传播距离预测固定 sech 脉冲族的输出复场；比较 SSFM、三线性插值、卷积傅里叶网络及不同 POD 模型。
- **复场逆向设计**：在有限时间预算下比较代理的多起点 Nelder–Mead 与 L-BFGS-B 搜索，并用高精度 SSFM 检验候选。
- **固定能量脉冲压缩**：固定输入振幅，优化啁啾与传播距离，联合考虑 RMS 脉宽和中心窗能量占比。
- **误差与边界分析**：检查 POD 表示误差、残差频谱、约束驻点以及训练域外的泛化表现。

## 主要结果

| 指标 | 本项目结果 |
| --- | --- |
| 域内测试平均复场相对误差 | 直接 POD-NN 三种子均值 0.80% |
| 单样本推理延迟 | 种子 0：0.354 ms（CPU） |
| 与 SSFM 比较 | 相对已测、平均误差低于 1% 的最快 SSFM 配置（200 步）加速 30.1 倍 |
| 复场逆向设计 | 代理四起点 Nelder–Mead 经物理回验通过 55 / 60 个目标 |
| 固定能量压缩 | 振幅参数 1.5 时，RMS 脉宽压缩比为 2.55 |

上述结果对应报告中的特定数据、硬件和预算设置，延迟不包含离线数据生成与训练成本。复场误差保留全局相位；逆向成功定义为 4000 步 SSFM 回验相对复场误差不超过 5%。

## 方法概览

模型使用反常色散、无损标量 NLSE，输入为固定形状的 sech 脉冲。参数域为振幅 `A ∈ [0.5, 2]`、初始啁啾 `C ∈ [-0.5, 0.5]`、传播距离 `ξ ∈ [0.5, 4]`。训练集快照先构造 64 维 POD 基，神经网络预测系数，解码得到复场。主网络采用 `3 → 128 → 128 → 128 → 64` 结构及 GELU 激活；混合基线则用 20 步 SSFM 粗解与残差代理组合。

```text
参数采样 → SSFM 数值快照 → POD 降维 → 训练系数网络
                                             ↓
目标波形 / 压缩指标 → 多起点代理优化 → SSFM 物理回验
```

所有数据均为数值模拟，非光纤实测。模型针对固定初值族与给定参数域；训练域外误差上升，实际短脉冲系统还可能需要考虑三阶色散、自陡峭、拉曼响应和损耗。

## 环境

实验运行环境为 Python 3.9、PyTorch 2.5.1 CPU 版，主要依赖 NumPy、SciPy、PyTorch 和 Matplotlib。项目附带已排版的报告文件。

在项目根目录创建虚拟环境后，可按本机平台安装上述依赖，例如：

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

PyTorch 的具体安装方式可按操作系统和 CPU/GPU 环境参照 [官方安装说明](https://pytorch.org/get-started/locally/)。实验计时取决于机器负载、线程数及硬件，重跑结果的耗时和部分预算内搜索结果可能不同。

## 目录说明

```text
.
├── src/       # 物理求解器、训练、优化、诊断和绘图脚本
├── data/      # 验证集、POD 基底、独立测试与外推测试数据
├── dataset_parts/ # 分片存放的训练集
├── baseline/  # Conv-FFT 对照模型代码与权重
├── results/   # 模型权重、指标、逆向与压缩实验结果
├── figures/   # 已生成的图表
└── report/    # 课程报告 PDF 与可编辑 DOCX
```

关键脚本：`src/nlse.py` 实现物理传播；`src/study.py` 实现采样、POD、训练与评价；`src/v3_inverse.py`、`src/v3_compression.py` 分别执行逆向设计与脉冲压缩；`src/v3_analysis.py` 和 `src/v5_*_checks.py` 提供误差及物理诊断。

## 运行与复现

训练集单文件超过 GitHub 普通文件大小限制，因此拆为小于 100 MB 的分片；合并出的文件已列入 `.gitignore`，请勿直接上传。已有模型推理和逆向检查无需恢复训练集；需要重建 POD 基底时，在项目根目录先恢复训练数据。脚本会合并 `dataset_parts/train.npz.part001` 等分片到 `data/train.npz`，并校验 SHA-256：

```bash
python src/restore_data.py
```

以下命令验证已保存的直接代理与物理求解接口：

```bash
python src/v3_inverse.py check
python src/v3_compression.py check
```

完整逆向及压缩实验按下列顺序运行。实验可能耗时较长，并可能覆盖 `results/` 中的同名文件；建议先备份结果。为使计时尽量可比，请依次执行：

```bash
python src/v3_analysis.py
python -u src/v3_inverse.py run --n 60 --budget 0.5 --seed 8301
python -u src/v3_inverse.py physical_single --n 60 --budget 0.5 --seed 8301
python -u src/v3_compression.py run
```

训练集和验证集各含 20,000、2,000 条样本；正式测试集包含 384 条域内样本和四类各 128 条域外样本。模型基底仅由训练集拟合，模型选择使用验证集；种子 0 为预定部署模型。`baseline/` 保存 Conv-FFT 对照的原模型代码和权重。图 5 的背景是代理预测的目标函数，最终设计波形由 SSFM 回验。请保留原始结果后再执行训练或评价。已有 `latent_*.npz` 含训练及验证的 POD 系数，可用 `python src/study.py training` 重新训练；重新生成基底需先恢复训练集。绘图使用中文字体，非 Windows 系统需要安装并配置中文字体。

## 参考文献

1. Deng Y, et al. Neural-adjoint method for the inverse design of all-dielectric metasurfaces. *Optics Express*, 2021, 29: 7526–7534. DOI: [10.1364/OE.419138](https://doi.org/10.1364/OE.419138).
2. Agrawal G P. *Nonlinear Fiber Optics*. 6th ed. Academic Press, 2019. DOI: [10.1016/C2018-0-01168-8](https://doi.org/10.1016/C2018-0-01168-8).
3. Hesthaven J S, Ubbiali S. Non-intrusive reduced order modeling of nonlinear problems using neural networks. *Journal of Computational Physics*, 2018, 363: 55–78. DOI: [10.1016/j.jcp.2018.02.037](https://doi.org/10.1016/j.jcp.2018.02.037).
4. Kovachki N, et al. Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs. *JMLR*, 2023, 24(89): 1–97.
5. McLenaghan J, König F. Few-cycle fiber pulse compression and evolution of negative resonant radiation. *New Journal of Physics*, 2014, 16: 063017. DOI: [10.1088/1367-2630/16/6/063017](https://doi.org/10.1088/1367-2630/16/6/063017).
6. Rahaman N, et al. On the Spectral Bias of Neural Networks. *ICML*, PMLR 97: 5301–5310, 2019.

## 工具说明

代码、数值检查、绘图与文稿整理使用 OpenAI Codex 辅助。报告中的性能指标和诊断结果来自本项目数值实验。

