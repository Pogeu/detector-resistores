"""Segmentador semantico de faixas (UNet++ / EfficientNet) com TTA."""
from __future__ import annotations

import numpy as np
import torch

from .align import letterbox
from .seg_data import NUM_CLASSES, normalize


class BandSegmenter:
    def __init__(self, weights: str, encoder: str = "efficientnet-b2", arch: str = "UnetPlusPlus",
                 size: int = 384, device: str | None = None, half: bool = True):
        import segmentation_models_pytorch as smp
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.size = size
        self.model = getattr(smp, arch)(encoder_name=encoder, encoder_weights=None,
                                        in_channels=3, classes=NUM_CLASSES)
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.to(self.dev).eval()
        self.amp = half and self.dev.type == "cuda"

    @torch.no_grad()
    def _forward(self, batch: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.amp):
            lg = self.model(batch)
        return lg.float().softmax(1)

    @torch.no_grad()
    def predict(self, img_rgb: np.ndarray, tta: bool = True) -> np.ndarray:
        """Probabilidades (13, H, W) float32 no tamanho de ``img_rgb``."""
        h, w = img_rgb.shape[:2]
        lb, s, (ox, oy) = letterbox(np.ascontiguousarray(img_rgb), self.size, fill=114)
        x = torch.from_numpy(normalize(lb))[None].to(self.dev)
        if tta:
            xs = torch.cat([x, x.flip(3), x.flip(2), x.flip((2, 3))])
            p = self._forward(xs)
            p = (p[0] + p[1].flip(2) + p[2].flip(1) + p[3].flip((1, 2))) / 4
        else:
            p = self._forward(x)[0]
        nh, nw = int(round(h * s)), int(round(w * s))
        p = p[:, oy:oy + nh, ox:ox + nw][None]
        p = torch.nn.functional.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)[0]
        return p.cpu().numpy()
