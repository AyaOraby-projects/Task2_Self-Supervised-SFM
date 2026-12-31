import torch, torch.nn as nn

class SpectralMAE(nn.Module):
    def __init__(self, length=272, patch=16, d=128, layers=4, heads=4):
        super().__init__()
        assert length % patch == 0
        self.patch, self.n, self.d = patch, length // patch, d
        self.embed = nn.Linear(2 * patch, d)            # a patch = its values + its validity flags
        self.pos = nn.Parameter(torch.randn(1, self.n, d) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.decode = nn.Linear(d, patch)

    def tokens(self, x, valid, hide=None):
        B = len(x)
        z = torch.cat([x.view(B, self.n, self.patch), valid.view(B, self.n, self.patch)], dim=-1)
        h = self.embed(z)
        if hide is not None:
            h = torch.where(hide[..., None], self.mask_token, h)
        return self.encoder(h + self.pos)

    def forward(self, x, valid, ratio=0.25):
        B = len(x)
        k = int(round(ratio * self.n))
        hide = torch.rand(B, self.n, device=x.device).argsort(1).argsort(1) < k
        rec = self.decode(self.tokens(x, valid, hide))
        w = valid.view(B, self.n, self.patch) * hide[..., None]         # hidden AND valid
        loss = (((rec - x.view(B, self.n, self.patch)) ** 2) * w).sum() / w.sum().clamp(min=1)
        return loss, rec.flatten(1), hide

class Head(nn.Module):
    """K presence logits + K concentrations (in units of each substance's mean positive ppm)."""
    def __init__(self, inputs, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2 * n))

    def forward(self, f):
        return self.net(f).chunk(2, dim=1)
