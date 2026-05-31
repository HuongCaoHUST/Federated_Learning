from typing import Any, Dict

from torch import nn

from .alexnet import AlexNet
from .mobilenet import MobileNetV1, MobileNetV2, MobileNetV3Large, MobileNetV3Small
from .vgg16 import VGG16


def _optional_common_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    if "num_classes" in config:
        kwargs["num_classes"] = int(config["num_classes"])
    if "in_channels" in config:
        kwargs["in_channels"] = int(config["in_channels"])
    if "dropout" in config:
        kwargs["dropout"] = float(config["dropout"])
    return kwargs


def create_model(config: Dict[str, Any]) -> nn.Module:
    name = str(config.get("name", "vgg16")).lower()
    kwargs = _optional_common_kwargs(config)

    if name == "vgg16":
        if "classifier_hidden" in config:
            kwargs["classifier_hidden"] = int(config["classifier_hidden"])
        if "adaptive_pool_size" in config:
            kwargs["adaptive_pool_size"] = int(config["adaptive_pool_size"])
        return VGG16(**kwargs)

    if name == "alexnet":
        if "classifier_hidden" in config:
            kwargs["classifier_hidden"] = int(config["classifier_hidden"])
        if "adaptive_pool_size" in config:
            kwargs["adaptive_pool_size"] = int(config["adaptive_pool_size"])
        return AlexNet(**kwargs)

    if name in {"mobilenet", "mobilenetv1", "mobilenet_v1", "mobile_net"}:
        if "width_multiplier" in config:
            kwargs["width_multiplier"] = float(config["width_multiplier"])
        return MobileNetV1(**kwargs)

    if name in {"mobilenetv2", "mobilenet_v2"}:
        if "width_multiplier" in config:
            kwargs["width_multiplier"] = float(config["width_multiplier"])
        return MobileNetV2(**kwargs)

    if name in {"mobilenetv3_small", "mobilenet_v3_small"}:
        if "width_multiplier" in config:
            kwargs["width_multiplier"] = float(config["width_multiplier"])
        return MobileNetV3Small(**kwargs)

    if name in {"mobilenetv3_large", "mobilenet_v3_large", "mobilenetv3", "mobilenet_v3"}:
        if "width_multiplier" in config:
            kwargs["width_multiplier"] = float(config["width_multiplier"])
        return MobileNetV3Large(**kwargs)

    raise ValueError(
        f"Unsupported model.name={name!r}. Use vgg16, alexnet, mobilenet_v1, "
        "mobilenet_v2, mobilenet_v3_small, or mobilenet_v3_large."
    )
