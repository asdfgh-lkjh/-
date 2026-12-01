"""代理模型：一维卷积残差网络 + 傅里叶域分支。

设计动机
--------
NLSE 的解 u(ξ,τ) 由初始包络与三个标量 (A, C, ξ) 决定。

    输入： u0(τ)                     (B, 2, M)   实部/虚部
           (A, C, ξ)                  (B, 3)     标量条件

    输出： u(ξ,τ)                    (B, 2, M)

两个模块：
  1. 卷积残差主干：捕捉时域局部结构（脉冲上升沿、孤子分裂等）
  2. 傅里叶分支：色散在频域是纯相位旋转，显式给网络这一先验

为什么不用更大的模型
--------------------
1024 点序列、2 万样本，过大的模型只会过拟合。
本模型约 1-2 M 参数，CPU 也能训练。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
# 基础模块
# ------------------------------------------------------------------
class ConvBlock(nn.Module):
    """卷积 + GroupNorm + GELU 残差块。"""

    def __init__(self, channels: int, kernel: int = 7, groups: int = 8):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel, padding=pad)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=pad)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class FourierBranch(nn.Module):
    """傅里叶分支：在频域对每个频率做逐点线性变换。

    色散在频域就是乘 exp(iφ(ω))，本模块让网络能直接学到这种结构。
    """

    def __init__(self, channels: int, modes: int = 64):
        super().__init__()
        self.modes = modes
        # 对低频 modes 个频率做复线性变换
        scale = 1.0 / max(1, channels)
        self.weight = nn.Parameter(
            scale * torch.randn(channels, channels, modes, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, M)
        xf = torch.fft.rfft(x, dim=-1)                 # (B, C, M//2+1)
        nfreq = xf.shape[-1]
        k = min(self.modes, nfreq)

        w = torch.view_as_complex(self.weight)         # (C, C, modes)
        w = w[:, :, :k]                                # (C, C, k)

        out = xf.clone()
        low = xf[:, :, :k]                             # (B, C, k)
        # 逐频率矩阵乘：(B,C,k) x (C,C,k) -> (B,C,k)
        out[:, :, :k] = torch.einsum("bik,oik->bok", low, w)
        return torch.fft.irfft(out, n=x.shape[-1], dim=-1)


class ParameterEmbed(nn.Module):
    """把标量参数 (A, C, ξ) 编码成通道偏置。"""

    def __init__(self, n_params: int, channels: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_params, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        return self.net(params)[:, :, None]            # (B, C, 1)


# ------------------------------------------------------------------
# 主模型
# ------------------------------------------------------------------
class SurrogateNet(nn.Module):
    """NLSE 神经代理模型。

    参数
    ----
    width      : 主通道数
    n_blocks   : 残差块数量
    use_fourier: 是否使用傅里叶分支（消融用）
    use_params : 是否使用参数嵌入（消融用）
    modes      : 傅里叶分支保留的低频数
    """

    def __init__(self,
                 width: int = 48,
                 n_blocks: int = 6,
                 kernel: int = 7,
                 use_fourier: bool = True,
                 use_params: bool = True,
                 modes: int = 64,
                 n_scalars: int = 3,
                 residual: bool = True):
        super().__init__()
        self.use_fourier = use_fourier
        self.use_params = use_params
        self.residual = residual

        self.stem = nn.Conv1d(2, width, 1)
        self.blocks = nn.ModuleList(
            [ConvBlock(width, kernel) for _ in range(n_blocks)]
        )
        self.fourier = FourierBranch(width, modes) if use_fourier else None
        self.pembed = ParameterEmbed(n_scalars, width) if use_params else None
        # 最后一层做小幅度初始化（std=1e-3），使训练从近似恒等映射出发。
        # 注意不能用严格零初始化：输出恒为 0 时，相位损失的
        # angle(0 · conj(t)) 导数为 0/0，会让全部参数梯度变成 NaN。
        self.head = nn.Sequential(
            nn.Conv1d(width, width, 1),
            nn.GELU(),
            nn.Conv1d(width, 2, 1),
        )
        nn.init.normal_(self.head[-1].weight, std=1e-3)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, u0: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        h = self.stem(u0)

        if self.pembed is not None:
            h = h + self.pembed(params)

        for blk in self.blocks:
            h = blk(h)

        if self.fourier is not None:
            h = h + self.fourier(h)

        out = self.head(h)
        # 预测残差：输出 = 输入 + Δ。Δ 初始为 0，训练从"恒等映射"出发。
        return out + u0 if self.residual else out


# ------------------------------------------------------------------
# 模型规模统计
# ------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = 1024
    net = SurrogateNet()
    u0 = torch.randn(2, 2, m)
    pr = torch.randn(2, 3)
    out = net(u0, pr)
    print(f"输出形状 {tuple(out.shape)}")
    print(f"参数量 {count_params(net)/1e6:.3f} M")

    # 计时
    import time
    net.eval()
    with torch.no_grad():
        for _ in range(3):
            net(u0, pr)
        t0 = time.perf_counter()
        n = 20
        for _ in range(n):
            net(u0[:1], pr[:1])
        print(f"单样本推理 {(time.perf_counter()-t0)/n*1000:.2f} ms")
