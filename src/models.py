"""Model: ImageNet-pretrained ResNet encoder with a linear (or CORAL) output head."""
from copy import deepcopy

import torch
import torch.nn as nn
import torchvision

from layers import CoralLayer


def get_encoder_weights(model_name):
    if model_name == "resnet18":
        return torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    elif model_name == "resnet34":
        return torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.DEFAULT)
    elif model_name == "resnet50":
        return torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
    else:
        raise ValueError(f"Invalid model name: {model_name}")


class ResNetModel(nn.Module):
    def __init__(self, model_weights, num_classes, retrain_all=True, coral=False):
        """
        Args:
            model_weights: torchvision ResNet module with pretrained weights (see ``get_encoder_weights``)
            num_classes: number of outputs. K=4 for multi-class methods (CE, CE-Soft, SORD),
                K-1=3 for the ordinal methods (one logit per binary sub-task).
            retrain_all: whether to fine-tune all layers (paper setting) or only the output layer
            coral: use a CORAL head (shared weight vector + per-task bias) instead of a linear layer
        """
        super(ResNetModel, self).__init__()
        self.retrain_all = retrain_all
        self.resnet = model_weights
        self.coral = coral
        # Replace the first conv layer with a fresh module holding a copy of the pretrained weights. This is a
        # no-op for 3-channel input (the original code supported extra input channels); it is kept because creating
        # the module consumes random numbers and therefore determines the initialisation of the output layer below.
        self.resnet.conv1 = self.get_first_conv_layer()
        # replace the final fully connected layer
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
        if self.coral:
            # CoralLayer(size_in, n) produces n-1 outputs, so pass num_classes + 1 to obtain
            # num_classes (= K-1) outputs
            self.resnet.fc = CoralLayer(self.resnet.fc.in_features, num_classes + 1)
        if self.retrain_all:
            for param in self.resnet.parameters():
                param.requires_grad = True
        else:
            for param in self.resnet.parameters():
                param.requires_grad = False
            for param in self.resnet.fc.parameters():
                param.requires_grad = True

    def get_first_conv_layer(self):
        new_conv1 = nn.Conv2d(3, self.resnet.conv1.out_channels, kernel_size=self.resnet.conv1.kernel_size, stride=self.resnet.conv1.stride,
                              padding=self.resnet.conv1.padding, bias=self.resnet.conv1.bias is not None)
        with torch.no_grad():
            new_conv1.weight[:, 0:3, :, :] = deepcopy(self.resnet.conv1.weight)
        return new_conv1

    def forward(self, x):
        return self.resnet(x)
