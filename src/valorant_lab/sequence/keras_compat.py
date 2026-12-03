"""Explicit Keras2 spatial graph/ConvLSTM operations, checked against source FP32.

No torchvision/timm architecture substitution. Only whitelisted graph operations.
Weights arrive as non-pickle NumPy arrays exported by the isolated TF reference.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def activate(x, name):
    if name == "linear": return x
    if name == "swish": return F.silu(x)
    if name == "sigmoid": return torch.sigmoid(x)
    if name == "tanh": return torch.tanh(x)
    if name == "hard_sigmoid": return (x * .2 + .5).clamp(0, 1)
    if name == "softmax": return x.softmax(-1)
    raise ValueError(f"Unsupported activation {name}")


def same_pad(x, kernel, stride=(1, 1)):
    h, w = x.shape[-2:]
    ph = max((math.ceil(h / stride[0]) - 1) * stride[0] + kernel[0] - h, 0)
    pw = max((math.ceil(w / stride[1]) - 1) * stride[1] + kernel[1] - w, 0)
    return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))


class ChannelNormalization(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.register_buffer("mean", torch.zeros(channels))
        self.register_buffer("variance", torch.ones(channels))

    def forward(self, x):
        return (x - self.mean[None, :, None, None]) / self.variance.sqrt().clamp_min(1e-7)[None, :, None, None]


class SpatialEncoder(nn.Module):
    def __init__(self, spec, arrays=None):
        super().__init__()
        self.spec = spec
        self.layers = spec["config"]["layers"]
        self.nodes = nn.ModuleDict()
        channels = {}
        for layer in self.layers:
            cfg, kind = layer["config"], layer["class_name"]
            name = cfg["name"]
            parents = [row[0] for row in layer.get("inbound_nodes", [[]])[0]] if layer.get("inbound_nodes") else []
            cin = channels[parents[0]] if parents else 3
            cout = cin
            if kind in ("Conv2D", "DepthwiseConv2D"):
                if cfg.get("dilation_rate", [1, 1]) != [1, 1]:
                    raise ValueError("Unvalidated dilated source convolution")
                cout = cfg["filters"] if kind == "Conv2D" else cin * cfg["depth_multiplier"]
                self.nodes[name] = nn.Conv2d(cin, cout, cfg["kernel_size"], cfg["strides"],
                                           groups=1 if kind == "Conv2D" else cin, bias=cfg["use_bias"])
            elif kind == "BatchNormalization":
                self.nodes[name] = nn.BatchNorm2d(cin, eps=cfg["epsilon"], momentum=1-cfg["momentum"])
            elif kind == "Normalization":
                self.nodes[name] = ChannelNormalization(cin)
            elif kind not in {"InputLayer", "Rescaling", "ZeroPadding2D", "Activation", "GlobalAveragePooling2D",
                              "Reshape", "Multiply", "Dropout", "Add"}:
                raise ValueError(f"Unvalidated spatial operation {kind}")
            channels[name] = cout
        self.output_name = spec["config"]["output_layers"][0][0]
        self.output_channels = channels[self.output_name]
        if arrays is not None:
            self.load_keras(arrays)

    def load_keras(self, arrays):
        with torch.no_grad():
            for layer in self.layers:
                name, kind = layer["config"]["name"], layer["class_name"]
                if name not in self.nodes: continue
                values = [arrays[f"vision::{name}::{i}"] for i in range(8) if f"vision::{name}::{i}" in arrays]
                node = self.nodes[name]
                if kind == "Conv2D":
                    node.weight.copy_(torch.from_numpy(values[0].transpose(3, 2, 0, 1).copy()))
                    if node.bias is not None: node.bias.copy_(torch.from_numpy(values[1]))
                elif kind == "DepthwiseConv2D":
                    k = values[0]
                    node.weight.copy_(torch.from_numpy(k.transpose(2, 3, 0, 1).reshape(-1, 1, *k.shape[:2]).copy()))
                elif kind == "BatchNormalization":
                    for attr, value in zip(("weight", "bias", "running_mean", "running_var"), values):
                        getattr(node, attr).copy_(torch.from_numpy(value))
                elif kind == "Normalization":
                    node.mean.copy_(torch.from_numpy(values[0].reshape(-1)))
                    node.variance.copy_(torch.from_numpy(values[1].reshape(-1)))

    def forward(self, image, *, return_nodes=False):
        outputs = {}
        for layer in self.layers:
            c, kind = layer["config"], layer["class_name"]
            name = c["name"]
            parents = [row[0] for row in layer["inbound_nodes"][0]] if layer.get("inbound_nodes") else []
            x = outputs[parents[0]] if parents else image
            if kind in ("Conv2D", "DepthwiseConv2D"):
                if c["padding"] == "same": x = same_pad(x, c["kernel_size"], c["strides"])
                x = activate(self.nodes[name](x), c["activation"])
            elif kind == "BatchNormalization":
                # Small sequence batches use frozen population statistics, even
                # when affine/backbone parameters are explicitly unfrozen later.
                n = self.nodes[name]
                x = F.batch_norm(x, n.running_mean, n.running_var, n.weight, n.bias, False, 0., n.eps)
            elif kind == "Normalization": x = self.nodes[name](x)
            elif kind == "Rescaling": x = x * c["scale"] + c.get("offset", 0)
            elif kind == "ZeroPadding2D":
                (top, bottom), (left, right) = c["padding"]
                x = F.pad(x, (left, right, top, bottom))
            elif kind == "Activation": x = activate(x, c["activation"])
            elif kind == "GlobalAveragePooling2D": x = x.mean((-2, -1), keepdim=True)
            elif kind == "Reshape":
                if c["target_shape"] != [1, 1, x.shape[1]]:
                    raise ValueError("Only validated SE1x1reshape supported")
            elif kind == "Multiply": x = outputs[parents[0]] * outputs[parents[1]]
            elif kind == "Add": x = outputs[parents[0]] + outputs[parents[1]]
            elif kind == "Dropout" and self.training:
                keep = 1 - c["rate"]
                x = x * (torch.rand((len(x), 1, 1, 1), device=x.device) < keep) / keep
            outputs[name] = x
        return outputs if return_nodes else outputs[self.output_name]


class ConvLSTMCell(nn.Module):
    """Keras gate order i,f,c,o; VALID input and SAME recurrent convolution."""
    def __init__(self, input_channels=112, hidden_channels=256, kernel_size=3):
        super().__init__()
        self.hidden_channels, self.kernel_size = hidden_channels, kernel_size
        self.input_conv = nn.Conv2d(input_channels, 4*hidden_channels, kernel_size, bias=True)
        self.recurrent_conv = nn.Conv2d(hidden_channels, 4*hidden_channels, kernel_size, padding=kernel_size//2, bias=False)
        nn.init.orthogonal_(self.recurrent_conv.weight.flatten(1))
        with torch.no_grad():
            self.input_conv.bias.zero_()
            self.input_conv.bias[hidden_channels:2*hidden_channels].fill_(1)

    def load_keras(self, arrays):
        with torch.no_grad():
            self.input_conv.weight.copy_(torch.from_numpy(arrays["memory::0"].transpose(3, 2, 0, 1).copy()))
            self.recurrent_conv.weight.copy_(torch.from_numpy(arrays["memory::1"].transpose(3, 2, 0, 1).copy()))
            self.input_conv.bias.copy_(torch.from_numpy(arrays["memory::2"]))

    def forward(self, x, state=None):
        z = self.input_conv(x)
        if state is None:
            h = z.new_zeros((len(x), self.hidden_channels, *z.shape[-2:]))
            c = torch.zeros_like(h)
        else:
            h, c = state
        i, f, candidate, o = (z + self.recurrent_conv(h)).chunk(4, dim=1)
        c = activate(f, "hard_sigmoid") * c + activate(i, "hard_sigmoid") * candidate.tanh()
        h = activate(o, "hard_sigmoid") * c.tanh()
        return h, c


class SourcePolicy(nn.Module):
    """Exact pure source network in PyTorch, not the new eight-head policy."""
    def __init__(self, architecture, arrays):
        super().__init__()
        memory = architecture["memory"]
        if (memory["filters"] != 256 or memory["padding"] != "valid"
                or memory["recurrent_activation"] != "hard_sigmoid" or memory["activation"] != "tanh"):
            raise ValueError("Unexpected source memory contract")
        self.vision = SpatialEncoder(architecture["vision"], arrays)
        self.memory = ConvLSTMCell(); self.memory.load_keras(arrays)
        self.heads = nn.ModuleList()
        self.activations = []
        for i, config in enumerate(architecture["heads"]):
            weight = arrays[f"head::{i}::0"]
            head = nn.Linear(*weight.shape)
            with torch.no_grad():
                head.weight.copy_(torch.from_numpy(weight.T.copy()))
                head.bias.copy_(torch.from_numpy(arrays[f"head::{i}::1"]))
            self.heads.append(head); self.activations.append(config["activation"])

    def forward(self, rgb, state=None):
        features = self.encode(rgb)
        out, state = self.forward_features(features, state)
        return out, state, features

    def encode(self, rgb):
        return self.vision(rgb[:, [2, 1, 0]].float())

    def forward_features(self, features, state=None):
        state = self.memory(features, state)
        # Keras Flatten sees NHWC, not the PyTorch contiguous NCHW order.
        flat = state[0].permute(0, 2, 3, 1).reshape(len(features), -1)
        out = torch.cat([activate(h(flat), a) for h, a in zip(self.heads, self.activations)], -1)
        return out, state
