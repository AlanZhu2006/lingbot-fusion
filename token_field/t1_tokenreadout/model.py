import torch
from torch import nn
from .common import H

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset=nn.Parameter(torch.zeros(64))
        self.net=nn.Sequential(nn.Linear(141,64),nn.SiLU(),nn.Linear(64,32),
                               nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, geometry, token):
        x=torch.cat((geometry,token+self.offset),dim=-1)
        return 2*H*torch.tanh(self.net(x).squeeze(-1))
