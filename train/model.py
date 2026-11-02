import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
        )
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.shortcut(x))


class UNetCore(nn.Module):
    def __init__(self, in_ch, base):
        super().__init__()
        self.e1 = nn.Sequential(ResidualBlock(in_ch, base), ResidualBlock(base, base))
        self.e2 = nn.Sequential(ResidualBlock(base, base * 2), ResidualBlock(base * 2, base * 2))
        self.e3 = nn.Sequential(ResidualBlock(base * 2, base * 4), ResidualBlock(base * 4, base * 4))
        self.bott = nn.Sequential(ResidualBlock(base * 4, base * 8), ResidualBlock(base * 8, base * 8))

        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(base * 8, base * 4, 3, padding=1))
        self.d1 = nn.Sequential(ResidualBlock(base * 8, base * 4), ResidualBlock(base * 4, base * 4))

        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(base * 4, base * 2, 3, padding=1))
        self.d2 = nn.Sequential(ResidualBlock(base * 4, base * 2), ResidualBlock(base * 2, base * 2))

        self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(base * 2, base, 3, padding=1))
        self.d3 = nn.Sequential(ResidualBlock(base * 2, base), ResidualBlock(base, base))

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bott(F.max_pool2d(e3, 2))

        d1 = self.d1(torch.cat([self.up1(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.up2(d1), e2], dim=1))
        d3 = self.d3(torch.cat([self.up3(d2), e1], dim=1))
        return d3


class AmpNet(nn.Module):
    def __init__(self, base, input_size, mask_beta):
        super().__init__()
        self.core = UNetCore(1, base)
        self.mask_head = nn.Conv2d(base, 1, 1)
        self.mask_beta = mask_beta
        
        slope_init = math.log(math.expm1(1.0))
        self.slope = nn.Parameter(torch.full((1, 1, input_size, 1), slope_init))
        
        nn.init.normal_(self.mask_head.weight, std=1e-3)
        nn.init.zeros_(self.mask_head.bias)

    def get_mask(self, amp):
        feat = self.core(amp)
        logits = self.mask_head(feat)
        mask = self.mask_beta * torch.sigmoid(F.softplus(self.slope) * logits)
        return mask

    def forward(self, amp):
        return amp * self.get_mask(amp)


class PhaseNet(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.core = UNetCore(3, base)
        self.head = nn.Sequential(
            nn.Conv2d(base, base, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, base), base),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(base, 2, 1),
        )
        
        last = self.head[-1]
        nn.init.normal_(last.weight, std=1e-3)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[1] = 1.0

    def _normalize(self, raw):
        q_sin, q_cos = raw[:, 0:1], raw[:, 1:2]
        norm = torch.sqrt(q_sin ** 2 + q_cos ** 2 + 1e-8)
        return q_sin / norm, q_cos / norm

    def forward(self, amp_mask, sin_n, cos_n):
        x1 = torch.cat([amp_mask, amp_mask * cos_n, amp_mask * sin_n], dim=1)
        raw1 = self.head(self.core(x1))
        sin1, cos1 = self._normalize(raw1)

        x2 = torch.cat([amp_mask, amp_mask * cos1, amp_mask * sin1], dim=1)
        raw2 = self.head(self.core(x2))
        sin2, cos2 = self._normalize(raw2)

        return sin2, cos2
