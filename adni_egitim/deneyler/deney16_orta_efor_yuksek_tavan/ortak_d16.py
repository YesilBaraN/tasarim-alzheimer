# -*- coding: utf-8 -*-
r"""
ortak_d16.py — Deney 16 (Orta Efor / Yuksek Tavan) ortak PyTorch, FiLM,
Tarayici-Fizigi Alan Rastgelelestirme (Domain Randomization) ve kayip yardimcilari.
"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler

from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.ortak_d15 import (
    ADNI_ROOT,
    KOK,
    VARSAYILAN_BOLME_V2,
    VARSAYILAN_CIKTI_D14,
    VARSAYILAN_CIKTI_D15,
    VARSAYILAN_GM_3T,
    VARSAYILAN_GM_714,
    VARSAYILAN_T1_3T,
    VARSAYILAN_T1_714,
)

VARSAYILAN_PRETRAINED_MEDNET = ADNI_ROOT / "pretrained" / "resnet_18_23dataset.pth"
VARSAYILAN_CIKTI_D16 = KOK / "adni_egitim" / "cikti" / "deney16_orta_efor_yuksek_tavan"


def tohum_sabitle(tohum: int = 42) -> None:
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tohum)
        # Dilated 3D conv katmanlarinda Windows cuDNN benchmark kilitlenmesini onle
        torch.backends.cudnn.benchmark = False


def tiv_sozlugu_yukle(d15_dir: Path = VARSAYILAN_CIKTI_D15) -> dict[str, float]:
    """Deney 15'te cikarilmis N=2692 tiv_proxy sozlugunu 0.1 saniyede yukler."""
    p = d15_dir / "cache_d15_vbm_roi60.npz"
    d = np.load(p, allow_pickle=False)
    return {str(s): float(t) for s, t in zip(d["sids"], d["tivs"])}


def demo_ve_yas_hazirla(
    df: pd.DataFrame,
    tiv_map: dict[str, float],
    tiv_mean: float | None = None,
    tiv_std: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    FiLM icin 4 fizyolojik kovaryat [age_norm, age_norm^2, sex_M, tiv_norm]
    (tarayici/uretici kasitli olarak VERILMEZ -> kisayol ogrenmesini engeller)
    ve Brain-Age yardimci basligi icin hedef age_norm = (Age - 75) / 10.
    """
    age = pd.to_numeric(df["Age"], errors="coerce").fillna(75.0).to_numpy(dtype=np.float32)
    age_n = (age - 75.0) / 10.0
    sex = np.array(
        [1.0 if str(s).strip().upper().startswith("M") else 0.0 for s in df["Sex"]],
        dtype=np.float32,
    )
    tiv = np.array([tiv_map.get(str(s), 0.39) for s in df["Subject ID"]], dtype=np.float32)
    if tiv_mean is None or tiv_std is None:
        tiv_mean = float(tiv.mean())
        tiv_std = max(float(tiv.std()), 1e-4)
    tiv_n = (tiv - tiv_mean) / tiv_std
    demo = np.column_stack([age_n, age_n * age_n, sex, tiv_n]).astype(np.float32)
    return demo, age_n.astype(np.float32), tiv_mean, tiv_std


def t1_gm_csf_yukle(sid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_npz = VARSAYILAN_GM_714 / f"{sid}_gm_csf.npz"
    if p_npz.exists():
        p_t1 = VARSAYILAN_T1_714 / f"{sid}.npy"
    else:
        p_npz = VARSAYILAN_GM_3T / f"{sid}_gm_csf.npz"
        p_t1 = VARSAYILAN_T1_3T / f"{sid}.npy"
    t1 = np.load(p_t1).astype(np.float32)
    d = np.load(p_npz)
    return t1, d["gm"].astype(np.float32), d["csf"].astype(np.float32)


# ---------------- FiLM KOSULLAMA & KAYIP & EMA ---------------- #


class FiLMConditioner(nn.Module):
    """
    Yas, Yas^2, Cinsiyet ve TIV ile oznitelik haritasini olcekleyip oteler:
      h_out = (1 + 0.25 * tanh(gamma)) * h + 0.25 * beta
    Birim donusum civarinda baslatildigi icin on-egitimli omurgayi bozmaz.
    """

    def __init__(self, demo_dim: int, feat_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(demo_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, feat_dim * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, demo: torch.Tensor) -> torch.Tensor:
        gb = self.net(demo)
        g, b = gb.chunk(2, dim=-1)
        return h * (1.0 + 0.35 * torch.tanh(g)) + 0.35 * b


def siralama_olasiligi(logits_ord: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(logits_ord.float())
    s1 = s[:, 0]
    s2 = torch.minimum(s[:, 1], s1)
    p0 = torch.clamp(1.0 - s1, min=0.0, max=1.0)
    p1 = torch.clamp(s1 - s2, min=0.0, max=1.0)
    p2 = torch.clamp(s2, min=0.0, max=1.0)
    p = torch.stack([p0, p1, p2], dim=1)
    return p / torch.clamp(p.sum(dim=1, keepdim=True), min=1e-6)


def birlesik_olasilik(logits_3: torch.Tensor, logits_ord: torch.Tensor) -> torch.Tensor:
    p3 = torch.softmax(logits_3.float(), dim=1)
    po = siralama_olasiligi(logits_ord)
    return 0.75 * p3 + 0.25 * po


class SiralamaDestekliKayip(nn.Module):
    def __init__(self, ce_smoothing: float = 0.04, ord_w: float = 0.30, uc_w: float = 0.25):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=ce_smoothing)
        self.bce = nn.BCEWithLogitsLoss()
        self.ord_w = ord_w
        self.uc_w = uc_w

    def forward(self, logits_3: torch.Tensor, logits_ord: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        l_ce = self.ce(logits_3, y)
        t_ord = torch.stack([(y >= 1).float(), (y >= 2).float()], dim=1)
        l_ord = self.bce(logits_ord, t_ord)
        p = torch.softmax(logits_3, dim=1)
        cn_m = (y == 0).float()
        ad_m = (y == 2).float()
        l_uc = ((cn_m * p[:, 2]).sum() / cn_m.sum().clamp_min(1.0)) + (
            (ad_m * p[:, 0]).sum() / ad_m.sum().clamp_min(1.0)
        )
        return l_ce + self.ord_w * l_ord + self.uc_w * l_uc


class IkiliYumusakKayip(nn.Module):
    def __init__(self, smoothing: float = 0.04):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        yf = y.float() * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits, yf)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.95):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            mv = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(mv, alpha=1.0 - self.decay)
            else:
                v.copy_(mv)


class DengeliOrnekleyici(Sampler[int]):
    """Her epoch'ta tum siniflardan esit sayida ornek ceken dengeli ornekleyici."""

    def __init__(self, y: np.ndarray, tohum: int = 42, max_per_class: int = 450):
        self.y = np.asarray(y, dtype=np.int64)
        self.siniflar = sorted(np.unique(self.y).tolist())
        self.idx_by_c = {c: np.where(self.y == c)[0] for c in self.siniflar}
        self.per_class = min(max(len(v) for v in self.idx_by_c.values()), max_per_class)
        self.rng = np.random.default_rng(tohum)

    def __iter__(self):
        parts = []
        for c in self.siniflar:
            arr = self.idx_by_c[c]
            rep = len(arr) < self.per_class
            parts.append(self.rng.choice(arr, size=self.per_class, replace=rep))
        all_idx = np.concatenate(parts)
        self.rng.shuffle(all_idx)
        return iter(all_idx.tolist())

    def __len__(self) -> int:
        return self.per_class * len(self.siniflar)


# ---------------- GPU TARAYICI-FIZIGI ALAN RASTGELELESTIRME ---------------- #


@torch.no_grad()
def gpu_scanner_augment_3d(x4: torch.Tensor) -> torch.Tensor:
    """
    Vektorize GPU 3B Tarayici-Fizigi Alan Rastgelelestirme (1.5T/3.0T & GE/Philips/Siemens uyumu):
      - Yumusak 3B B1 bias alani (duzgun dusuk frekansli carpimsal alan)
      - T1 kanalinda gamma kontrast kaymasi
      - Rician / Gaussian gurultu
      - Olcek dalgalanmasi
    x4: (B, 4, D, H, W) [GM, CSF, T1, Asym]
    """
    B, _, D, H, W = x4.shape
    dev = x4.device
    out = x4.clone()

    # 1) 3B dusuk frekansli B1 bias alani (sadece GM, CSF, T1'i hafif, T1'i daha belirgin etkiler)
    if torch.rand(1, device=dev).item() < 0.75:
        grid = torch.randn(B, 1, 4, 4, 4, device=dev) * 0.14
        bf = F.interpolate(grid, size=(D, H, W), mode="trilinear", align_corners=False)
        bf_t1 = torch.exp(bf)
        bf_gm = torch.exp(0.45 * bf)
        out[:, 0:1] = (out[:, 0:1] * bf_gm).clamp(0.0, 1.0)
        out[:, 1:2] = (out[:, 1:2] * bf_gm).clamp(0.0, 1.0)
        out[:, 2:3] = (out[:, 2:3] * bf_t1).clamp(-1.5, 1.5)
        # Asimetri kanalini yeni GM'den tutarli guncelle
        out[:, 3:4] = out[:, 0:1] - torch.flip(out[:, 0:1], dims=[-1])

    # 2) T1 kontrast / gamma kaymasi (1.5T vs 3.0T kontrast farkini simule eder)
    if torch.rand(1, device=dev).item() < 0.7:
        gamma = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.80, 1.25)
        t1_01 = ((out[:, 2:3] + 1.0) * 0.5).clamp(1e-4, 1.0)
        out[:, 2:3] = (t1_01.pow(gamma) * 2.0 - 1.0)

    # 3) Rician / Gaussian sensor gurultusu
    if torch.rand(1, device=dev).item() < 0.7:
        sig = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.005, 0.035)
        out[:, 0:3] = out[:, 0:3] + torch.randn_like(out[:, 0:3]) * sig
        out[:, 0:2] = out[:, 0:2].clamp(0.0, 1.0)

    return out


@torch.no_grad()
def gpu_scanner_augment_25d(x: torch.Tensor) -> torch.Tensor:
    """
    Vektorize GPU 2.5D Tarayici-Fizigi Alan Rastgelelestirme:
      x: (B, K, 3, H, W) in [0, 1] ([GM, CSF, T1_01])
      - 2B yumusak B1 bias alani (denek bazli tutarli)
      - T1 kanalinda gamma kontrast kaymasi (denek bazli)
      - Gaussian gurultu + hafif parlaklik/olcek
    """
    B, K, C, H, W = x.shape
    dev = x.device
    out = x.clone()

    # 1) 2B B1 bias alani
    if torch.rand(1, device=dev).item() < 0.75:
        grid = torch.randn(B, 1, 1, 4, 4, device=dev) * 0.14
        bf = F.interpolate(grid.view(B, 1, 4, 4), size=(H, W), mode="bilinear", align_corners=False).unsqueeze(1)
        out[:, :, 2:3] = (out[:, :, 2:3] * torch.exp(bf)).clamp(0.0, 1.0)
        out[:, :, 0:2] = (out[:, :, 0:2] * torch.exp(0.45 * bf)).clamp(0.0, 1.0)

    # 2) T1 gamma kontrast kaymasi
    if torch.rand(1, device=dev).item() < 0.7:
        gamma = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.78, 1.28)
        out[:, :, 2:3] = out[:, :, 2:3].clamp(1e-4, 1.0).pow(gamma)

    # 3) Sensor gurultusu
    if torch.rand(1, device=dev).item() < 0.7:
        sig = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.005, 0.03)
        out = (out + torch.randn_like(out) * sig).clamp(0.0, 1.0)

    return out
