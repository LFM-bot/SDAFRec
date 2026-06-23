import os
import random
from typing import List

import numpy as np
import torch
from easydict import EasyDict

class EmbNormalize(torch.nn.Module):
    def __init__(self, l2_norm: bool, l2_norm_eps: float) -> None:
        super().__init__()
        self._l2_norm = l2_norm
        self._l2_norm_eps = l2_norm_eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._l2_norm:
            x = x / torch.clamp(torch.linalg.norm(x, ord=2, dim=-1, keepdim=True), min=self._l2_norm_eps)
        return x

def set_seed(seed):
    if seed == -1:
        return
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def tensor_to_device(tensor_dict: dict, dev):
    for key, obj in tensor_dict.items():
        if torch.is_tensor(obj):
            tensor_dict[key] = obj.to(dev)

class HyperParamDict(EasyDict):
    def __init__(self, description=None):
        super(HyperParamDict, self).__init__({})
        self.description = description
        self.attr_registered = []

    def add_argument(self, param_name, type=object, default=None, action=None, choices=None, help=None):
        param_name = self._parse_param_name(param_name)
        if default is not None and type:
            try:
                default = type(default)
            except Exception:
                assert isinstance(default, type)
        if choices:
            assert isinstance(choices, List)
            assert default in choices
        if action:
            default = self._parse_action(action)
        self.attr_registered.append(param_name)
        self.__setattr__(param_name, default)

    @staticmethod
    def _parse_param_name(param_name: str):
        index = param_name.rfind('-')
        return param_name[index + 1:]

    @staticmethod
    def _parse_action(action):
        action_infos = action.split('_')
        assert action_infos[0] == 'store' and action_infos[-1] in ['false', 'true']
        return False if action_infos[-1] == 'true' else True

    def keys(self):
        return self.attr_registered

    def values(self):
        return [self.get(key) for key in self.attr_registered]

    def items(self):
        return [(key, self.get(key)) for key in self.attr_registered]
