# ============================================================
#  FasterBlock for YOLOv11 — 贴近 CVPR 2023 FasterNet 原版
#  论文: "Run, Don't Walk: Chasing Higher FLOPS for Faster Neural Networks"
#  官方代码: https://github.com/JierunChen/FasterNet
# ============================================================

from torch import nn
import torch

from ultralytics.nn.modules.block import C3k, C3k2
from ultralytics.nn.modules.conv import Conv


class Partial_conv3(nn.Module):
    """
    PConv: 仅对前 1/n_div 通道做 3×3 空间卷积，其余通道直接跳过。
    论文核心：同时降低 FLOPs 和内存访问，比 DWConv 更高效。
    
    两种前向模式：
    - split_cat: 训练/推理均可，torch.split + torch.cat
    - slicing:   纯推理用，就地切片，避免额外内存分配
    """
    def __init__(self, dim, n_div=4, forward='split_cat'):
        super().__init__()
        self.dim_conv3 = dim // n_div          # 参与卷积的通道数
        self.dim_untouched = dim - self.dim_conv3  # 直接跳过的通道数
        self.partial_conv3 = nn.Conv2d(
            self.dim_conv3, self.dim_conv3,
            kernel_size=3, stride=1, padding=1, bias=False
        )

        if forward == 'slicing':
            self.forward = self.forward_slicing
        elif forward == 'split_cat':
            self.forward = self.forward_split_cat
        else:
            raise NotImplementedError(f"forward mode '{forward}' not supported")

    def forward_slicing(self, x: torch.Tensor) -> torch.Tensor:
        """推理专用：就地修改，zero extra memory allocation"""
        x = x.clone()  # 保留原始输入供残差连接使用
        x[:, :self.dim_conv3, :, :] = self.partial_conv3(
            x[:, :self.dim_conv3, :, :]
        )
        return x

    def forward_split_cat(self, x: torch.Tensor) -> torch.Tensor:
        """训练/推理通用"""
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        return torch.cat((x1, x2), dim=1)


class Faster_Block(nn.Module):
    """
    论文原版 FasterBlock 结构：
        x → PConv → PWConv_expand → BN+ReLU → PWConv_shrink → +x → out
    
    关键设计（原论文 Sec 3.2）：
    1. Norm 和 Act 只放在中间层（升维后），不放首尾 → 保持特征多样性 + 降延迟
    2. 倒置瓶颈 MLP (expand → shrink)，mlp_ratio 默认为 2
    3. 无 DropPath，无 Layer Scale（那是 MetaFormer 风格，非本论文）
    4. adjust_channel 用于 inc != dim 时的通道适配（YOLO 集成时需要）
    """
    def __init__(
        self,
        inc: int,
        dim: int,
        n_div: int = 4,
        mlp_ratio: float = 2.0,
        pconv_fw_type: str = 'split_cat'
    ):
        super().__init__()
        mlp_hidden_dim = int(dim * mlp_ratio)

        # PConv: 空间特征提取（只处理部分通道）
        self.spatial_mixing = Partial_conv3(dim, n_div, pconv_fw_type)

        # MLP: 倒置瓶颈，Norm+Act 只在中间层
        # 对应论文 Fig.2(a): PConv + PWConv + Norm/Act + PWConv
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mlp_hidden_dim, kernel_size=1, bias=False),  # 升维
            nn.BatchNorm2d(mlp_hidden_dim),                              # ← Norm 只在此处
            nn.ReLU(inplace=True),                                       # ← Act  只在此处
            nn.Conv2d(mlp_hidden_dim, dim, kernel_size=1, bias=False),  # 降维（无 Norm/Act）
        )

        # 通道适配（当输入通道 inc ≠ dim 时，先对齐）
        self.adjust_channel = Conv(inc, dim, 1) if inc != dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.adjust_channel(x)
        shortcut = x
        x = self.spatial_mixing(x)   # PConv 空间混合
        x = shortcut + self.mlp(x)   # 残差连接（论文原版无 DropPath）
        return x

class C3k_Faster(C3k):
    """用 Faster_Block 替换 C3k 内的 Bottleneck（供 c3k=True 时调用）"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e, k)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(Faster_Block(c_, c_) for _ in range(n)))


class C3k2_Faster(C3k2):
    """
    C3k2 with FasterBlock — 最小侵入式替换。
    c3k=False (默认): 每个分支用 Faster_Block（更轻量）
    c3k=True:        每个分支用 C3k_Faster（更强特征提取）
    """
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.m = nn.ModuleList(
            C3k_Faster(self.c, self.c, 2, shortcut, g)
            if c3k else
            Faster_Block(self.c, self.c)
            for _ in range(n)
        )
