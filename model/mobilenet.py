from typing import List, Tuple

import torch
from torch import nn


def _make_divisible(value: float, divisor: int = 8) -> int:
    new_value = max(divisor, int(value + divisor / 2) // divisor * divisor)
    if new_value < 0.9 * value:
        new_value += divisor
    return int(new_value)


class ConvBNActivation(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        layers: List[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activation == "relu":
            layers.append(nn.ReLU(inplace=True))
        elif activation == "hswish":
            layers.append(nn.Hardswish(inplace=True))
        elif activation != "none":
            raise ValueError(f"Unsupported activation: {activation}")
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = ConvBNActivation(
            in_channels, in_channels, kernel_size=3, stride=stride, groups=in_channels
        )
        self.pointwise = ConvBNActivation(in_channels, out_channels, kernel_size=1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        return self.pointwise(x)


class MobileNetV1(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 3,
        width_multiplier: float = 1.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        def channels(value: int) -> int:
            return _make_divisible(value * width_multiplier)

        c32 = channels(32)
        c64 = channels(64)
        c128 = channels(128)
        c256 = channels(256)
        c512 = channels(512)
        c1024 = channels(1024)

        self.conv1 = ConvBNActivation(in_channels, c32, kernel_size=3, stride=1)
        self.dsconv2 = DepthwiseSeparableConv(c32, c64, stride=1)
        self.dsconv3 = DepthwiseSeparableConv(c64, c128, stride=2)
        self.dsconv4 = DepthwiseSeparableConv(c128, c128, stride=1)
        self.dsconv5 = DepthwiseSeparableConv(c128, c256, stride=2)
        self.dsconv6 = DepthwiseSeparableConv(c256, c256, stride=1)
        self.dsconv7 = DepthwiseSeparableConv(c256, c512, stride=2)
        self.dsconv8 = DepthwiseSeparableConv(c512, c512, stride=1)
        self.dsconv9 = DepthwiseSeparableConv(c512, c512, stride=1)
        self.dsconv10 = DepthwiseSeparableConv(c512, c512, stride=1)
        self.dsconv11 = DepthwiseSeparableConv(c512, c512, stride=1)
        self.dsconv12 = DepthwiseSeparableConv(c512, c512, stride=1)
        self.dsconv13 = DepthwiseSeparableConv(c512, c1024, stride=2)
        self.dsconv14 = DepthwiseSeparableConv(c1024, c1024, stride=1)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(c1024, num_classes)
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.dsconv2(x)
        x = self.dsconv3(x)
        x = self.dsconv4(x)
        x = self.dsconv5(x)
        x = self.dsconv6(x)
        x = self.dsconv7(x)
        x = self.dsconv8(x)
        x = self.dsconv9(x)
        x = self.dsconv10(x)
        x = self.dsconv11(x)
        x = self.dsconv12(x)
        x = self.dsconv13(x)
        x = self.dsconv14(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)

    def _initialize_weights(self) -> None:
        initialize_weights(self)


class InvertedResidualV2(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_residual = stride == 1 and in_channels == out_channels

        layers: List[nn.Module] = []
        if expand_ratio != 1:
            layers.append(ConvBNActivation(in_channels, hidden_dim, kernel_size=1))
        layers.extend(
            [
                ConvBNActivation(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    stride=stride,
                    groups=hidden_dim,
                ),
                ConvBNActivation(hidden_dim, out_channels, kernel_size=1, activation="none"),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.block(x)
        return self.block(x)


class MobileNetV2(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 3,
        width_multiplier: float = 1.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        input_channel = _make_divisible(32 * width_multiplier)
        last_channel = _make_divisible(1280 * max(1.0, width_multiplier))

        self.conv1 = ConvBNActivation(in_channels, input_channel, kernel_size=3, stride=1)
        settings: List[Tuple[int, int, int, int]] = [
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]

        blocks: List[nn.Module] = []
        for expand_ratio, channels, repeats, stride in settings:
            output_channel = _make_divisible(channels * width_multiplier)
            for index in range(repeats):
                block_stride = stride if index == 0 else 1
                blocks.append(
                    InvertedResidualV2(input_channel, output_channel, block_stride, expand_ratio)
                )
                input_channel = output_channel
        self.blocks = nn.Sequential(*blocks)
        self.conv_last = ConvBNActivation(input_channel, last_channel, kernel_size=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(last_channel, num_classes)
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.blocks(x)
        x = self.conv_last(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)

    def _initialize_weights(self) -> None:
        initialize_weights(self)


class SqueezeExcitation(nn.Module):
    def __init__(self, in_channels: int, squeeze_channels: int) -> None:
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(squeeze_channels, in_channels, kernel_size=1)
        self.hardsigmoid = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.avgpool(x)
        scale = self.relu(self.fc1(scale))
        scale = self.hardsigmoid(self.fc2(scale))
        return x * scale


class InvertedResidualV3(nn.Module):
    def __init__(
        self,
        in_channels: int,
        kernel_size: int,
        expanded_channels: int,
        out_channels: int,
        use_se: bool,
        activation: str,
        stride: int,
    ) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        layers: List[nn.Module] = []

        if expanded_channels != in_channels:
            layers.append(
                ConvBNActivation(in_channels, expanded_channels, kernel_size=1, activation=activation)
            )
        layers.append(
            ConvBNActivation(
                expanded_channels,
                expanded_channels,
                kernel_size=kernel_size,
                stride=stride,
                groups=expanded_channels,
                activation=activation,
            )
        )
        if use_se:
            squeeze_channels = _make_divisible(expanded_channels // 4)
            layers.append(SqueezeExcitation(expanded_channels, squeeze_channels))
        layers.append(
            ConvBNActivation(expanded_channels, out_channels, kernel_size=1, activation="none")
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            return x + self.block(x)
        return self.block(x)


class MobileNetV3(nn.Module):
    def __init__(
        self,
        mode: str,
        num_classes: int = 10,
        in_channels: int = 3,
        width_multiplier: float = 1.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if mode not in {"small", "large"}:
            raise ValueError("MobileNetV3 mode must be 'small' or 'large'")

        first_channel = _make_divisible(16 * width_multiplier)
        self.conv1 = ConvBNActivation(
            in_channels, first_channel, kernel_size=3, stride=1, activation="hswish"
        )

        if mode == "large":
            settings = [
                (3, 16, 16, False, "relu", 1),
                (3, 64, 24, False, "relu", 2),
                (3, 72, 24, False, "relu", 1),
                (5, 72, 40, True, "relu", 2),
                (5, 120, 40, True, "relu", 1),
                (5, 120, 40, True, "relu", 1),
                (3, 240, 80, False, "hswish", 2),
                (3, 200, 80, False, "hswish", 1),
                (3, 184, 80, False, "hswish", 1),
                (3, 184, 80, False, "hswish", 1),
                (3, 480, 112, True, "hswish", 1),
                (3, 672, 112, True, "hswish", 1),
                (5, 672, 160, True, "hswish", 2),
                (5, 960, 160, True, "hswish", 1),
                (5, 960, 160, True, "hswish", 1),
            ]
            last_conv = 960
            classifier_channel = 1280
        else:
            settings = [
                (3, 16, 16, True, "relu", 2),
                (3, 72, 24, False, "relu", 2),
                (3, 88, 24, False, "relu", 1),
                (5, 96, 40, True, "hswish", 2),
                (5, 240, 40, True, "hswish", 1),
                (5, 240, 40, True, "hswish", 1),
                (5, 120, 48, True, "hswish", 1),
                (5, 144, 48, True, "hswish", 1),
                (5, 288, 96, True, "hswish", 2),
                (5, 576, 96, True, "hswish", 1),
                (5, 576, 96, True, "hswish", 1),
            ]
            last_conv = 576
            classifier_channel = 1024

        blocks: List[nn.Module] = []
        input_channel = first_channel
        for kernel, expanded, channels, use_se, activation, stride in settings:
            expanded_channel = _make_divisible(expanded * width_multiplier)
            output_channel = _make_divisible(channels * width_multiplier)
            blocks.append(
                InvertedResidualV3(
                    input_channel,
                    kernel,
                    expanded_channel,
                    output_channel,
                    use_se,
                    activation,
                    stride,
                )
            )
            input_channel = output_channel

        last_conv_channel = _make_divisible(last_conv * width_multiplier)
        self.blocks = nn.Sequential(*blocks)
        self.conv_last = ConvBNActivation(
            input_channel, last_conv_channel, kernel_size=1, activation="hswish"
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(last_conv_channel, classifier_channel)
        self.hswish = nn.Hardswish(inplace=True)
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(classifier_channel, num_classes)
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.blocks(x)
        x = self.conv_last(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.hswish(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

    def _initialize_weights(self) -> None:
        initialize_weights(self)


class MobileNetV3Small(MobileNetV3):
    def __init__(self, **kwargs) -> None:
        super().__init__(mode="small", **kwargs)


class MobileNetV3Large(MobileNetV3):
    def __init__(self, **kwargs) -> None:
        super().__init__(mode="large", **kwargs)


def initialize_weights(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0, 0.01)
            nn.init.constant_(module.bias, 0)
