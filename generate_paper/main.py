#!/usr/bin/env python3
# Copyright (c) 2026- Paschalis Bizopoulos
"""Signal2Image Modules in Deep Neural Networks for EEG Classification."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast, override

import pandas as pd
import torch
from manuscript import compile_pdf
from matplotlib import pyplot as plt
from scipy.signal import spectrogram
from torch import nn
from torch.nn import functional
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

if TYPE_CHECKING:
    from collections.abc import Callable

RUNTIME_DIR = Path(
    os.environ.get(
        "FLAKE_ARTIFACT_DIR",
        Path.home()
        / (
            "github.com/pbizopoulos/signal2image-modules-in-deep-neural-n"
            "etworks-for-eeg-classification/generate_paper/tmp"
        ),
    )
)
_PARENT_PATH = Path(__file__).resolve().parent
_CLASSES = (
    ("epilepsy", "Epilepsy"),
    ("tumor-area", "Tumor"),
    ("healthy-area", "Healthy"),
    ("eyes-closed", "Closed"),
    ("eyes-open", "Open"),
)
_SIGNAL_MIN = -1885
_SIGNAL_MAX = 2047


def _accuracy(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    device: torch.device,
) -> float:
    """Compute classification accuracy for a nonempty evaluation set."""
    correct = total = 0
    model.eval()
    with torch.no_grad():
        for data, target in loader:
            predictions = model(data.to(device)).argmax(dim=1)
            correct += int((predictions == target.to(device)).sum().item())
            total += predictions.shape[0]
    if total == 0:
        msg = "Cannot compute accuracy for an empty evaluation set"
        raise ValueError(msg)
    return 100 * correct / total


class _Alexnet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=11, stride=4, padding=2)
        self.relu = nn.ReLU()
        self.maxpool1d = nn.MaxPool1d(kernel_size=3, stride=2)
        self.conv2 = nn.Conv1d(64, 192, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(192, 384, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(384, 256, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(256, 256, kernel_size=3, padding=1)
        self.dropout = nn.Dropout()
        self.linear1 = nn.Linear(256 * 4, 4096)
        self.linear2 = nn.Linear(4096, 4096)
        self.linear3 = nn.Linear(4096, num_classes)

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        out = self.conv1(signal)
        out = self.relu(out)
        out = self.maxpool1d(out)
        out = self.conv2(out)
        out = self.relu(out)
        out = self.maxpool1d(out)
        out = self.conv3(out)
        out = self.relu(out)
        out = self.conv4(out)
        out = self.relu(out)
        out = self.conv5(out)
        out = self.relu(out)
        out = self.maxpool1d(out)
        out = out.view(out.size(0), 256 * 4)
        out = self.dropout(out)
        out = self.linear1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.linear2(out)
        out = self.relu(out)
        output: torch.Tensor = cast("torch.Tensor", self.linear3(out))
        return output


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Module:
    return nn.Conv1d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class _BasicBlock(nn.Module):
    def __init__(
        self,
        downsample: nn.Module | None,
        inplanes: int,
        planes: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        identity = signal
        out = self.conv1(signal)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(signal)
        out += identity
        output: torch.Tensor = cast("torch.Tensor", self.relu(out))
        return output


def _conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Module:
    return nn.Conv1d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class _Bottleneck(nn.Module):
    def __init__(
        self,
        downsample: nn.Module | None,
        inplanes: int,
        planes: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        expansion = 4
        self.conv1 = _conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = _conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv3 = _conv1x1(planes, planes * expansion)
        self.bn3 = nn.BatchNorm1d(planes * expansion)
        self.relu = nn.ReLU()
        self.downsample = downsample

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        identity = signal
        out = self.conv1(signal)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(signal)
        out += identity
        output: torch.Tensor = cast("torch.Tensor", self.relu(out))
        return output


def _replace_last_layer(
    num_classes: int,
    model_base: nn.Module,
    model_name: str,
) -> nn.Module:
    if model_name.startswith(("alexnet", "vgg")):
        classifier = cast("nn.Sequential", model_base.classifier)
        classifier[-1] = nn.Linear(
            cast("nn.Linear", classifier[-1]).in_features,
            num_classes,
        )
    elif model_name.startswith("resnet"):
        model_base.fc = nn.Linear(
            cast("nn.Linear", model_base.fc).in_features,
            num_classes,
        )
    elif model_name.startswith("densenet"):
        model_base.classifier = nn.Linear(
            cast("nn.Linear", model_base.classifier).in_features,
            num_classes,
        )
    return model_base


class _CNNOneLayer(nn.Module):
    def __init__(
        self,
        num_classes: int,
        model_base: nn.Module,
        model_name: str,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(1, 8, 3, padding=2)
        self.model_base = _replace_last_layer(num_classes, model_base, model_name)

    def image(self, signal: torch.Tensor) -> torch.Tensor:
        """Return the feature map passed to the image classifier."""
        return functional.interpolate(
            self.conv(signal).unsqueeze(1), signal.shape[-1], mode="bilinear"
        )

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        return cast(
            "torch.Tensor", self.model_base(self.image(signal).expand(-1, 3, -1, -1))
        )


class _CNNTwoLayers(nn.Module):
    def __init__(
        self,
        num_classes: int,
        model_base: nn.Module,
        model_name: str,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 8, 3, padding=2)
        self.conv2 = nn.Conv1d(8, 16, 3, padding=2)
        self.model_base = _replace_last_layer(num_classes, model_base, model_name)

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        out = functional.relu(self.conv1(signal))
        out = functional.max_pool1d(out, 2)
        out = functional.interpolate(
            self.conv2(out).unsqueeze(1), signal.shape[-1], mode="bilinear"
        )
        return cast("torch.Tensor", self.model_base(out.expand(-1, 3, -1, -1)))


class _DenseLayer(nn.Module):
    def __init__(
        self,
        bn_size: int,
        growth_rate: int,
        num_input_features: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm1d(num_input_features)
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv1d(
            num_input_features,
            bn_size * growth_rate,
            kernel_size=1,
            stride=1,
            bias=False,
        )
        self.norm2 = nn.BatchNorm1d(bn_size * growth_rate)
        self.relu2 = nn.ReLU()
        self.conv2 = nn.Conv1d(
            bn_size * growth_rate,
            growth_rate,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(self.relu1(self.norm1(signal)))
        new_features = self.conv2(self.relu2(self.norm2(hidden)))
        return torch.cat([signal, new_features], 1)


class _DenseBlock(nn.Sequential):
    def __init__(
        self,
        bn_size: int,
        growth_rate: int,
        num_input_features: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        for index in range(num_layers):
            layer = _DenseLayer(
                bn_size,
                growth_rate,
                num_input_features + index * growth_rate,
            )
            self.add_module(f"denselayer{index + 1}", layer)


class _Transition(nn.Sequential):
    def __init__(
        self,
        num_input_features: int,
        num_output_features: int,
    ) -> None:
        super().__init__()
        self.add_module("norm", nn.BatchNorm1d(num_input_features))
        self.add_module("relu", nn.ReLU())
        self.add_module(
            "conv",
            nn.Conv1d(
                num_input_features,
                num_output_features,
                kernel_size=1,
                stride=1,
                bias=False,
            ),
        )
        self.add_module("pool", nn.AvgPool1d(kernel_size=2, stride=2))


class _DenseNet(nn.Module):
    def __init__(
        self,
        block_config: tuple[int, ...],
        num_classes: int,
        growth_rate: int = 32,
        num_init_features: int = 64,
    ) -> None:
        super().__init__()
        bn_size = 4
        self.features = nn.Sequential(
            nn.Conv1d(
                1,
                num_init_features,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm1d(num_init_features),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        num_features = num_init_features
        for index, num_layers in enumerate(block_config):
            block = _DenseBlock(
                bn_size=bn_size,
                growth_rate=growth_rate,
                num_input_features=num_features,
                num_layers=num_layers,
            )
            self.features.add_module(f"denseblock{index + 1}", block)
            num_features = num_features + num_layers * growth_rate
            if index != len(block_config) - 1:
                trans = _Transition(
                    num_input_features=num_features,
                    num_output_features=num_features // 2,
                )
                self.features.add_module(f"transition{index + 1}", trans)
                num_features = num_features // 2
        self.features.add_module("norm5", nn.BatchNorm1d(num_features))
        self.classifier = nn.Linear(num_features, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.constant_(module.bias, 0)

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        features = self.features(signal)
        out = functional.relu(features)
        out = functional.adaptive_avg_pool1d(out, 1).view(features.size(0), -1)
        output: torch.Tensor = cast("torch.Tensor", self.classifier(out))
        return output


class _LeNet2D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, 5)
        self.conv2 = nn.Conv2d(3, 16, 5)
        self.fc1 = nn.Linear(41 * 41 * 16, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 5)

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        out = functional.relu(self.conv1(signal))
        out = functional.max_pool2d(out, 2)
        out = functional.relu(self.conv2(out))
        out = functional.max_pool2d(out, 2)
        out = out.view(out.size(0), -1)
        out = functional.relu(self.fc1(out))
        out = functional.relu(self.fc2(out))
        output: torch.Tensor = cast("torch.Tensor", self.fc3(out))
        return output


class _Lenet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 3, 5)
        self.conv2 = nn.Conv1d(3, 16, 5)
        self.fc1 = nn.Linear(656, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        out = functional.relu(self.conv1(signal))
        out = functional.max_pool1d(out, 2)
        out = functional.relu(self.conv2(out))
        out = functional.max_pool1d(out, 2)
        out = out.view(out.size(0), -1)
        out = functional.relu(self.fc1(out))
        out = functional.relu(self.fc2(out))
        output: torch.Tensor = cast("torch.Tensor", self.fc3(out))
        return output


class _ResNet(nn.Module):
    def _make_layer(
        self,
        block: type[_BasicBlock | _Bottleneck],
        blocks: int,
        expansion: int,
        planes: int,
        stride: int = 1,
    ) -> nn.Module:
        downsample = None
        if stride != 1 or self.inplanes != planes * expansion:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes * expansion, stride),
                nn.BatchNorm1d(planes * expansion),
            )
        layers = [block(downsample, self.inplanes, planes, stride)]
        self.inplanes = planes * expansion
        layers.extend(block(None, self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def __init__(
        self,
        block: type[_BasicBlock | _Bottleneck],
        num_classes: int,
        expansion: int,
        layers: list[int],
    ) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, layers[0], expansion, 64)
        self.layer2 = self._make_layer(block, layers[1], expansion, 128, stride=2)
        self.layer3 = self._make_layer(block, layers[2], expansion, 256, stride=2)
        self.layer4 = self._make_layer(block, layers[3], expansion, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * expansion, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        out = self.conv1(signal)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        output: torch.Tensor = cast("torch.Tensor", self.fc(out))
        return output


def signal_image(signal: torch.Tensor) -> torch.Tensor:
    """Map EEG values to inverted pixel rows, including both amplitude endpoints."""
    batch, _, length = signal.shape
    levels = (signal - _SIGNAL_MIN) * (length - 1) / (_SIGNAL_MAX - _SIGNAL_MIN)
    rows = (length - 1 - levels).round().long().clamp(0, length - 1)
    image = signal.new_zeros((batch, 1, length, length))
    return image.scatter_(2, rows.unsqueeze(2), 255)


def _spectrogram(signal: torch.Tensor) -> torch.Tensor:
    """Compute magnitude spectra along the last axis for all input signals."""
    _, _, magnitudes = spectrogram(
        signal.cpu().numpy(),
        fs=signal.shape[-1],
        noverlap=4,
        nperseg=8,
        nfft=64,
        mode="magnitude",
    )
    return functional.interpolate(
        torch.from_numpy(magnitudes), signal.shape[-1], mode="bilinear"
    ).to(signal.device)


class _ImageClassifier(nn.Module):
    def __init__(
        self,
        transform: Callable[[torch.Tensor], torch.Tensor],
        num_classes: int,
        model_base: nn.Module,
        model_name: str,
    ) -> None:
        super().__init__()
        self.transform = transform
        self.model_base = _replace_last_layer(num_classes, model_base, model_name)

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        image = self.transform(signal).expand(-1, 3, -1, -1)
        return cast("torch.Tensor", self.model_base(image))


@torch.inference_mode()
def _save_examples(
    model: _CNNOneLayer, signals: torch.Tensor, labels: torch.Tensor
) -> None:
    """Use one real example per CSV label for the plots and the prediction panel."""
    model.cpu().eval()
    examples = torch.stack(
        [signals[torch.where(labels == i)[0][-1]] for i in range(len(_CLASSES))]
    )
    maps = {
        "signal-as-image": signal_image(examples),
        "spectrogram": _spectrogram(examples),
        "cnn": model.image(examples),
    }
    for index, (filename, _) in enumerate(_CLASSES):
        fig, ax = plt.subplots()
        ax.plot(examples[index, 0], linewidth=4, color="k")
        ax.set_axis_off()
        ax.set_xlim(0, signals.shape[-1] - 1)
        ax.set_ylim(-1000, 1000)
        fig.savefig(RUNTIME_DIR / f"signal-{filename}.png")
        plt.close(fig)
        for prefix, images in maps.items():
            plt.imsave(
                RUNTIME_DIR / f"{prefix}-{filename}.png",
                images[index, 0].numpy(),
                cmap="gray",
            )

    probabilities = model(examples[:1]).softmax(dim=1)[0].tolist()
    rows = [
        rf"{label} {100 * probability:.1f}\%"
        for (_, label), probability in zip(_CLASSES, probabilities, strict=True)
    ]
    (RUNTIME_DIR / "predictions.tex").write_text(
        r"\\[5pt]".join(reversed(rows)), encoding="utf-8"
    )


class _VGG(nn.Module):
    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0)

    def __init__(self, num_classes: int, block_depths: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 1
        for out_channels, depth in zip(
            (64, 128, 256, 512, 512), block_depths, strict=True
        ):
            for _ in range(depth):
                layers.extend(
                    (
                        nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                        nn.ReLU(),
                    )
                )
                in_channels = out_channels
            layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(2560, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
        self._initialize_weights()

    @override
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        out = self.features(signal)
        out = out.view(out.size(0), -1)
        output: torch.Tensor = cast("torch.Tensor", self.classifier(out))
        return output


def main(*, smoke: bool = False) -> None:  # noqa: C901, PLR0915
    """Train EEG classification models and generate corresponding images and tables."""
    RUNTIME_DIR.mkdir(exist_ok=True, parents=True)
    if smoke:
        torch.set_num_threads(1)
    num_epochs = 1 if smoke else 100
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(_CLASSES)
    dataset = pd.read_csv(_PARENT_PATH / "data.csv")
    signals = torch.tensor(
        dataset.drop(columns=["Unnamed: 0", "y"]).to_numpy(), dtype=torch.float
    ).unsqueeze(1)
    labels = torch.tensor(dataset["y"].to_numpy()) - 1
    count = 10 if smoke else len(labels)
    train_end = int(count * 0.76)
    validation_end = int(count * 0.88)

    def loader(
        start: int, stop: int, *, shuffle: bool = False
    ) -> DataLoader[tuple[torch.Tensor, ...]]:
        split = TensorDataset(signals[start:stop], labels[start:stop])
        return DataLoader(split, batch_size=20, shuffle=shuffle)

    dataloader_train = loader(0, train_end, shuffle=True)
    validation_dataloader = loader(train_end, validation_end)
    dataloader_test = loader(validation_end, count)
    cross_entropy_loss = nn.CrossEntropyLoss()
    models_base_1d = {
        "lenet": _Lenet,
        "alexnet": _Alexnet,
        "vgg11": partial(_VGG, block_depths=(1, 1, 2, 2, 2)),
        "vgg13": partial(_VGG, block_depths=(2, 2, 2, 2, 2)),
        "vgg16": partial(_VGG, block_depths=(2, 2, 3, 3, 3)),
        "vgg19": partial(_VGG, block_depths=(2, 2, 4, 4, 4)),
        "resnet18": partial(_ResNet, _BasicBlock, expansion=1, layers=[2, 2, 2, 2]),
        "resnet34": partial(_ResNet, _BasicBlock, expansion=1, layers=[3, 4, 6, 3]),
        "resnet50": partial(_ResNet, _Bottleneck, expansion=4, layers=[3, 4, 6, 3]),
        "resnet101": partial(_ResNet, _Bottleneck, expansion=4, layers=[3, 4, 23, 3]),
        "resnet152": partial(_ResNet, _Bottleneck, expansion=4, layers=[3, 8, 36, 3]),
        "densenet121": partial(_DenseNet, (6, 12, 24, 16)),
        "densenet161": partial(
            _DenseNet, (6, 12, 36, 24), growth_rate=48, num_init_features=96
        ),
        "densenet169": partial(_DenseNet, (6, 12, 32, 32)),
        "densenet201": partial(_DenseNet, (6, 12, 48, 32)),
    }
    if smoke:
        models_base_1d = {"alexnet": _Alexnet}
    methods = (
        ("1D", "1D", None),
        (
            "signal-as-image",
            "2D, signal as image",
            partial(_ImageClassifier, signal_image),
        ),
        ("spectrogram", "2D, spectrogram", partial(_ImageClassifier, _spectrogram)),
        ("cnn-one-layer", "2D, one layer CNN", _CNNOneLayer),
        ("cnn-two-layers", "2D, two layer CNN", _CNNTwoLayers),
    )
    results = {}
    for name, model_1d in models_base_1d.items():
        model_2d = _LeNet2D if name == "lenet" else partial(models.get_model, name)
        results[name] = []
        for method, _, transform in methods:
            model_name = f"{name}-{method}"
            model = (
                model_1d(num_classes)
                if transform is None
                else transform(num_classes, model_2d(), model_name)
            )
            model.to(device)
            optimizer = Adam(model.parameters())
            model_file_name = RUNTIME_DIR / f"{model_name}.pt"
            accuracy_validation_best = -1.0
            for _ in range(num_epochs):
                model.train()
                for batch_data, batch_target in dataloader_train:
                    data = batch_data.to(device)
                    target = batch_target.to(device)
                    output = model(data)
                    loss = cross_entropy_loss(output, target)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                accuracy_validation = _accuracy(model, validation_dataloader, device)
                if accuracy_validation > accuracy_validation_best:
                    accuracy_validation_best = accuracy_validation
                    torch.save(model.state_dict(), model_file_name)
            model.load_state_dict(torch.load(model_file_name, weights_only=True))
            results[name].append(_accuracy(model, dataloader_test, device))
            if name == "alexnet" and isinstance(model, _CNNOneLayer):
                _save_examples(model, signals, labels)
            elif smoke:
                model_file_name.unlink()
    styler = pd.DataFrame(results, index=[title for _, title, _ in methods]).style
    styler.format(precision=1)
    styler.highlight_max(props="bfseries: ;")
    styler.to_latex(RUNTIME_DIR / "results.tex", hrules=True)
    compile_pdf(_PARENT_PATH, RUNTIME_DIR)


if __name__ == "__main__":
    main()
