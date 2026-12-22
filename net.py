import torch
from torch import nn
from torch.nn import functional as F

from world import LENGTH, VOCAB

WIDTH, HEADS, DEPTH = 384, 6, 11


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 1600, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(1600, WIDTH, bias=False),
        )

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, t, 3, HEADS, d // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class Model(nn.Module):
    def __init__(self, passes=1):
        super().__init__()
        self.passes = passes
        self.token = nn.Embedding(VOCAB, WIDTH)
        self.pos = nn.Parameter(torch.randn(LENGTH, WIDTH) * 0.02)
        self.layers = nn.Sequential(
            *(Block() for _ in range(DEPTH)), nn.LayerNorm(WIDTH)
        )
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for block in list(self.layers)[:-1]:
            assert isinstance(block, Block)
            for proj in [block.out, block.ff[-1]]:
                assert isinstance(proj, nn.Linear)
                nn.init.normal_(proj.weight, std=0.02 / (2 * DEPTH) ** 0.5)

    def forward(self, ids):
        x = self.token(ids) + self.pos[: ids.size(1)]
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index == 6:
                for _ in range(self.passes - 1):
                    for j in range(4, 7):
                        x = self.layers[j](x)
        return F.linear(x, self.token.weight)
