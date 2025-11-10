import timm
import torch
import torch.nn as nn
import torchvision.models as models


class ConvNeXtBase22KFlower(nn.Module):
    """
    ConvNeXt-Base 模型（在 ImageNet-22K 上预训练）
    带 Squeeze-and-Excitation 注意力模块
    """
    def __init__(self, num_classes=100):
        super().__init__()

        # === 1️⃣ 加载预训练模型 ===
        # 来自 timm 的 22K 预训练版本
        self.base_model = timm.create_model(
            "convnext_base.fb_in22k",
            pretrained=True,
            num_classes=0  # 去掉原分类头
        )

        in_features = self.base_model.num_features  # 通道数

        # === 2️⃣ SE 注意力模块 ===
        self.se_block = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_features, in_features // 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_features // 16, in_features, 1),
            nn.Sigmoid()
        )

        # === 3️⃣ 分类头 ===
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        # 提取特征
        x = self.base_model.forward_features(x)

        # 应用 SE 注意力
        se_weight = self.se_block(x)
        x = x * se_weight

        # 平均池化得到全局特征
        x = x.mean([-2, -1])  # 全局平均池化 (B, C)

        # 分类头
        x = self.classifier(x)
        return x


# ======================== ConvNeXt Large (22K) ========================
class ConvNeXtLarge22KFlower(nn.Module):
    """使用 ImageNet-22K 预训练的 ConvNeXt-Large 模型（含 SE 注意力模块）"""
    def __init__(self, num_classes=100):
        super().__init__()
        self.base_model = models.convnext_large(weights=models.ConvNeXt_Large_Weights.IMAGENET22K_V1)

        # 冻结前 2 个 stage
        for name, param in self.base_model.features.named_parameters():
            if "2" not in name and "3" not in name:
                param.requires_grad = False

        # 添加 SE 注意力模块（每个 stage 一个）
        self.se_blocks = nn.ModuleList()
        for stage in self.base_model.features:
            out_ch = stage[-1].block[-1].out_channels if hasattr(stage[-1], 'block') else 1024
            self.se_blocks.append(self._se_block(out_ch))

        # 替换分类头
        in_features = self.base_model.classifier[2].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Flatten(1),
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, num_classes)
        )

    @staticmethod
    def _se_block(channels, reduction=16):
        """Squeeze-and-Excitation模块"""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        for i, stage in enumerate(self.base_model.features):
            x = stage(x)
            x = x * self.se_blocks[i](x)
        return self.base_model.classifier(x)


# ======================== ConvNeXt XLarge (22K + 1K FT) ========================
class ConvNeXtXLarge22KFlower(nn.Module):
    """使用 ImageNet-22K 预训练并在 1K 微调的 ConvNeXt-XLarge 模型（含 SE 注意力模块）"""
    def __init__(self, num_classes=100):
        super().__init__()
        self.base_model = models.convnext_xlarge(weights=models.ConvNeXt_XLarge_Weights.IMAGENET22K_V1)

        # 冻结前 2 个 stage
        for name, param in self.base_model.features.named_parameters():
            if "2" not in name and "3" not in name:
                param.requires_grad = False

        # 添加 SE 注意力模块（每个 stage 一个）
        self.se_blocks = nn.ModuleList()
        for stage in self.base_model.features:
            out_ch = stage[-1].block[-1].out_channels if hasattr(stage[-1], 'block') else 1536
            self.se_blocks.append(self._se_block(out_ch))

        # 替换分类头
        in_features = self.base_model.classifier[2].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Flatten(1),
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, num_classes)
        )

    @staticmethod
    def _se_block(channels, reduction=16):
        """Squeeze-and-Excitation模块"""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        for i, stage in enumerate(self.base_model.features):
            x = stage(x)
            x = x * self.se_blocks[i](x)
        return self.base_model.classifier(x)


class ConvNeXtFlower(nn.Module):
    """使用预训练的 ConvNeXt-B 模型"""

    def __init__(self, num_classes=100):
        super().__init__()
        # 加载预训练模型
        self.base_model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)

        # 冻结部分特征层（前 2 个 stage）
        for name, param in self.base_model.features.named_parameters():
            if "2" not in name and "3" not in name:
                param.requires_grad = False

        # 替换分类头（注意 Flatten 的顺序）
        in_features = self.base_model.classifier[2].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Flatten(1),
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        return self.base_model(x)


class VisionTransformerFlower(nn.Module):
    """使用预训练的 Vision Transformer (ViT-B/16) 模型"""
    def __init__(self, num_classes=100):
        super().__init__()
        # 加载预训练的 ViT 模型
        self.base_model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)

        # 冻结前部分层（例如 Transformer encoder 的前半部分）
        freeze_layers = 6
        for name, param in list(self.base_model.named_parameters())[:freeze_layers]:
            param.requires_grad = False

        # 替换分类头
        in_features = self.base_model.heads.head.in_features
        self.base_model.heads.head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.base_model(x)


class EfficientNetFlower(nn.Module):
    """使用预训练的EfficientNet模型"""

    def __init__(self, num_classes=100):
        super().__init__()
        # 使用预训练的EfficientNet-b3
        self.base_model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)

        # 冻结前80%的层
        freeze_percentage = 0.8
        total_layers = len(list(self.base_model.children()))
        freeze_index = int(total_layers * freeze_percentage)

        ct = 0
        for child in self.base_model.children():
            if ct < freeze_index:
                for param in child.parameters():
                    param.requires_grad = False
            ct += 1

        # 替换分类头
        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, 1024),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(1024),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        return self.base_model(x)


class FlowerCNN(nn.Module):
    """改进的CNN模型，添加注意力机制"""

    def __init__(self, num_classes=100):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            self.se_block(32, 16),  # SE注意力模块

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            self.se_block(64, 16),  # SE注意力模块

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            self.se_block(128, 32)  # SE注意力模块
        )

        # 自适应池化
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

        # 注意力权重
        self.attention_weights = []

    @staticmethod
    def se_block(in_channels, reduction=16):
        """Squeeze-and-Excitation块"""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 特征提取
        for layer in self.features:
            if isinstance(layer, nn.Sequential) and len(layer) == 5:  # SE块
                se = layer[0:-1]  # 提取SE模块
                x = se(x) * x  # 应用注意力
            else:
                x = layer(x)

        x = self.pool(x)
        return self.classifier(x)


class MaxViTFlower(nn.Module):
    """优化版 MaxViT 模型（添加 SE 注意力机制和更强的正则化以提高鲁棒性）"""
    def __init__(self, num_classes=100, freeze_percentage=0.6, dropout_rate=0.4):
        super().__init__()
        # 加载预训练的 MaxViT 模型（切换到512分辨率的xlarge版本以提高性能）
        self.base_model = timm.create_model(
            "maxvit_xlarge_tf_512.in21k_ft_in1k",
            pretrained=True,
            num_classes=0  # 去掉原分类头
        )

        # 冻结部分参数以提高泛化能力
        self._freeze_parameters(freeze_percentage)

        # 获取特征维度
        in_features = self.base_model.num_features

        # 添加 SE 注意力模块
        self.se_block = self._se_block(in_features, reduction=16)

        # 替换分类头，增强正则化以提高鲁棒性
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 1024),
            nn.GELU(),
            nn.BatchNorm1d(1024),  # 添加 BatchNorm 提高鲁棒性
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),  # 添加 BatchNorm 提高鲁棒性
            nn.Dropout(dropout_rate * 0.75),  # 第二个 dropout 稍小
            nn.Linear(512, num_classes)
        )

    @staticmethod
    def _se_block(channels, reduction=16):
        """Squeeze-and-Excitation 注意力模块"""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def _freeze_parameters(self, freeze_percentage=0.6):
        """冻结指定比例的参数以提高泛化能力"""
        # 获取所有参数
        params = list(self.base_model.named_parameters())
        # 计算需要冻结的参数数量
        num_params_to_freeze = int(len(params) * freeze_percentage)
        
        # 冻结前半部分参数
        for name, param in params[:num_params_to_freeze]:
            param.requires_grad = False
        
        # 打印冻结信息
        print(f"冻结了 {num_params_to_freeze}/{len(params)} 个参数，约 {freeze_percentage*100:.1f}%")

    def forward(self, x):
        # 提取特征
        x = self.base_model.forward_features(x)
        
        # 应用 SE 注意力机制
        se_weight = self.se_block(x)
        x = x * se_weight
        
        # 全局平均池化
        x = x.mean([-2, -1])
        
        # 分类头
        x = self.classifier(x)
        return x


# 选择要使用的模型
def create_model(model_name, num_classes=100):
    if model_name == 'efficientnet':
        print("Using EfficientNet model")
        return EfficientNetFlower(num_classes)

    elif model_name == 'vit':
        print("Using Vision Transformer (ViT-B/16) model")
        return VisionTransformerFlower(num_classes)

    elif model_name == 'convnext':
        print("Using ConvNeXt-Base (1K pretrained) model")
        return ConvNeXtFlower(num_classes)

    elif model_name == 'convnext22k_base':
        print("Using ConvNeXt-Base (22K pretrained) model with SE attention")
        return ConvNeXtBase22KFlower(num_classes)

    elif model_name == 'convnext22k_large':
        print("Using ConvNeXt-Large (22K pretrained) model with SE attention")
        return ConvNeXtLarge22KFlower(num_classes)

    elif model_name == 'convnext22k_xlarge':
        print("Using ConvNeXt-XLarge (22K pretrained + 1K fine-tuned) model with SE attention")
        return ConvNeXtXLarge22KFlower(num_classes)

    elif model_name == 'maxvit':
        print("Using MaxViT-Base (21K pretrained + 1K fine-tuned) model")
        return MaxViTFlower(num_classes)

    else:
        print("Using enhanced CNN model with SE blocks")
        return FlowerCNN(num_classes)