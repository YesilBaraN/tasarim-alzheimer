# -*- coding: utf-8 -*-
"""
modeller_v4.py — MNI-kayıtlı (96, 112, 96) 3B MRI için:
  1) 17 stereotaktik anatomik bölge + Yaş/Cinsiyet (19 özellik, L-R simetri uyumlu)
  2) Hipokampal yakınlaştırmalı 10 kesitli (160x160) tek-havuzlu kapılı MIL dikkat + slice dropout
  3) Sınırlı FiLM yaş/atrofi koşullandırması + Çift Başlık (3'lü Softmax + 2'li Sıralı Ordinal)
  4) Sıralı-Hibrit Kayıp + ModelEMA (0.990)
"""
from __future__ import annotations

import copy
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

V4_OMURGALAR = ["efficientnet_b0", "resnet50", "convnext_tiny"]


def _roi_ozet(roi: np.ndarray, uc_ozellik: bool = True) -> list[float]:
    m = np.abs(roi) > 1e-4
    if int(m.sum()) < 10:
        return [0.0, 0.0, 0.0] if uc_ozellik else [0.0, 0.0]
    v = roi[m]
    csf = float(np.mean(v < -0.55))
    gm = float(np.mean((v >= -0.55) & (v < 0.45)))
    if uc_ozellik:
        return [csf, gm, float(np.mean(v))]
    return [csf, gm]


def stereotaktik_klinik_ozellikler(vol_np: np.ndarray, age: float, sex: str) -> np.ndarray:
    """
    MNI-kayıtlı (Z=96, Y=112, X=96) hacimden 17 stereotaktik morfometrik + 2 klinik özellik (19) çıkarır:
      0..2   : Sol Medyal-Temporal / Hipokampal [csf, gm, ort]
      3..5   : Sağ Medyal-Temporal / Hipokampal [csf, gm, ort]
      6..7   : Bilateral Asimetri [|L_csf - R_csf|, |L_gm - R_gm|]
      8..10  : Merkezi Ventrikül [csf, gm, ort]
      11..12 : Posterior Singulat / Prekuneus [csf, gm]
      13..16 : Global Beyin [csf, gm, wm, doluluk_orani]
      17..18 : Klinik [Age, sex_male]
    """
    sol_hip = _roi_ozet(vol_np[24:48, 40:70, 52:76], uc_ozellik=True)
    sag_hip = _roi_ozet(vol_np[24:48, 40:70, 20:44], uc_ozellik=True)
    asim = [abs(sol_hip[0] - sag_hip[0]), abs(sol_hip[1] - sag_hip[1])]
    vent = _roi_ozet(vol_np[40:64, 38:76, 32:64], uc_ozellik=True)
    prec = _roi_ozet(vol_np[50:76, 58:88, 34:62], uc_ozellik=False)

    m_glob = np.abs(vol_np) > 1e-4
    if int(m_glob.sum()) < 100:
        glob = [0.0, 0.0, 0.0, 0.0]
    else:
        vg = vol_np[m_glob]
        glob = [
            float(np.mean(vg < -0.55)),
            float(np.mean((vg >= -0.55) & (vg < 0.45))),
            float(np.mean(vg >= 0.45)),
            float(m_glob.sum() / max(vol_np.size, 1)),
        ]

    sex_male = 1.0 if str(sex).strip().upper().startswith("M") else 0.0
    yas_f = float(age) if np.isfinite(age) else 75.0
    return np.array(sol_hip + sag_hip + asim + vent + prec + glob + [yas_f, sex_male], dtype=np.float32)


def tablo_sol_sag_degistir(x_tab: np.ndarray) -> np.ndarray:
    """Sol-sağ hacim çevirmede (flip) Sol [0..2] ve Sağ [3..5] hipokampal ROI özelliklerini takas eder."""
    out = x_tab.copy()
    if out.ndim == 1:
        out[0:3], out[3:6] = x_tab[3:6].copy(), x_tab[0:3].copy()
    else:
        out[:, 0:3], out[:, 3:6] = x_tab[:, 3:6].copy(), x_tab[:, 0:3].copy()
    return out


class HibritMNI25DModeli(nn.Module):
    """
    10 kesitli (4 Hipokampal Coronal Yakınlaştırma + 3 Axial + 3 Sagittal, 160x160),
    tek-havuzlu kapılı MIL dikkat + slice attention dropout + Yaş/Morfometri FiLM koşullandırmalı
    ve 3'lü Softmax + 2'li Sıralı Ordinal başlıklı hibrit model.
    """

    def __init__(
        self,
        omurga_adi: str,
        on_egitimli: bool = True,
        tab_boyut: int = 19,
        darbogaz: int = 192,
        giris_boyut: int = 160,
    ):
        super().__init__()
        self.omurga_adi = omurga_adi
        self.giris_boyut = giris_boyut
        self.govde, ozellik_boyut = self._omurga_yukle(omurga_adi, on_egitimli)
        self.ozellik_boyut = ozellik_boyut

        self.kesit_proj = nn.Sequential(
            nn.Linear(ozellik_boyut, darbogaz),
            nn.LayerNorm(darbogaz),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.konum_tip_emb = nn.Parameter(torch.zeros(1, 10, darbogaz))
        nn.init.trunc_normal_(self.konum_tip_emb, std=0.02)

        self.att_V = nn.Sequential(nn.Linear(darbogaz, 64), nn.Tanh())
        self.att_U = nn.Sequential(nn.Linear(darbogaz, 64), nn.Sigmoid())
        self.att_w = nn.Linear(64, 1)

        self.klinik_kodlayici = nn.Sequential(
            nn.Linear(tab_boyut, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.film_gb = nn.Linear(48, 2 * darbogaz)

        self.fuzyon_ara = nn.Sequential(
            nn.Linear(darbogaz + 48, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.sinif_baslik = nn.Linear(128, 3)
        self.sira_baslik = nn.Linear(128, 2)

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def _omurga_yukle(omurga_adi: str, on_egitimli: bool) -> tuple[nn.Module, int]:
        if omurga_adi == "efficientnet_b0":
            w = models.EfficientNet_B0_Weights.DEFAULT if on_egitimli else None
            net = models.efficientnet_b0(weights=w)
            oz = net.classifier[1].in_features
            return nn.Sequential(net.features, net.avgpool, nn.Flatten(1)), oz
        if omurga_adi == "convnext_tiny":
            w = models.ConvNeXt_Tiny_Weights.DEFAULT if on_egitimli else None
            net = models.convnext_tiny(weights=w)
            oz = net.classifier[2].in_features
            net.classifier = nn.Identity()
            return nn.Sequential(net.features, net.avgpool, nn.Flatten(1)), oz
        if omurga_adi == "resnet50":
            w = models.ResNet50_Weights.DEFAULT if on_egitimli else None
            net = models.resnet50(weights=w)
            oz = net.fc.in_features
            net.fc = nn.Identity()
            return net, oz
        raise ValueError(f"Bilinmeyen v4 omurga: {omurga_adi}")

    def govde_ac(self, seviye: str = "son_blok") -> None:
        for p in self.govde.parameters():
            p.requires_grad = False
        if seviye == "donuk":
            return
        if seviye == "son_blok":
            if self.omurga_adi in ("efficientnet_b0", "convnext_tiny"):
                for blok in self.govde[0][6:]:
                    for p in blok.parameters():
                        p.requires_grad = True
            elif self.omurga_adi == "resnet50":
                for p in self.govde.layer4.parameters():
                    p.requires_grad = True
            return
        raise ValueError(f"Bilinmeyen govde_ac seviyesi: {seviye}")

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for mod in self.govde.modules():
                params = list(mod.parameters(recurse=False))
                if params and not any(p.requires_grad for p in params):
                    mod.eval()
        return self

    def parametre_gruplari(self, lr: float) -> list[dict]:
        govde_params = [p for p in self.govde.parameters() if p.requires_grad]
        kafa_params = (
            list(self.kesit_proj.parameters())
            + [self.konum_tip_emb]
            + list(self.att_V.parameters())
            + list(self.att_U.parameters())
            + list(self.att_w.parameters())
            + list(self.klinik_kodlayici.parameters())
            + list(self.film_gb.parameters())
            + list(self.fuzyon_ara.parameters())
            + list(self.sinif_baslik.parameters())
            + list(self.sira_baslik.parameters())
        )
        gruplar = [{"params": kafa_params, "lr": lr}]
        if govde_params:
            oran = 0.15 if self.omurga_adi == "efficientnet_b0" else 0.12
            gruplar.append({"params": govde_params, "lr": lr * oran})
        return gruplar

    def _indeks_sec(self, oranlar: list[float], boyut: int, cihaz: torch.device) -> torch.Tensor:
        idx = torch.tensor([round(r * (boyut - 1)) for r in oranlar], device=cihaz, dtype=torch.long)
        if self.training:
            idx = idx + torch.randint(-1, 2, idx.shape, device=cihaz)
        return idx.clamp(1, boyut - 2)

    def _hipokampal_triplanar_dilimler(self, x_vol: torch.Tensor) -> torch.Tensor:
        """
        (B, 1, 96, 112, 96) ->
          4 Hipokampal-Odaklı Coronal kesit [Z: 14..78, X: 12..84] -> 160x160
          3 Axial kesit -> 160x160
          3 Sagittal kesit -> 160x160
        Toplam 10 adet 3-kanallı (B*10, 3, 160, 160) tensör döndürür.
        """
        b, _, d, h, w = x_vol.shape
        parcalar = []

        # 4 Coronal Hipokampal yakınlaştırma kesiti
        for y in self._indeks_sec([0.38, 0.45, 0.52, 0.59], h, x_vol.device):
            sl = x_vol[:, 0, 14:78, y - 1 : y + 2, 12:84].permute(0, 2, 1, 3)
            parcalar.append(
                F.interpolate(sl, size=(self.giris_boyut, self.giris_boyut), mode="bilinear", align_corners=False)
            )

        # 3 Axial kesit
        for z in self._indeks_sec([0.32, 0.45, 0.58], d, x_vol.device):
            sl = x_vol[:, 0, z - 1 : z + 2, :, :]
            parcalar.append(
                F.interpolate(sl, size=(self.giris_boyut, self.giris_boyut), mode="bilinear", align_corners=False)
            )

        # 3 Sagittal kesit
        for xi in self._indeks_sec([0.32, 0.50, 0.68], w, x_vol.device):
            sl = x_vol[:, 0, :, :, xi - 1 : xi + 2].permute(0, 3, 1, 2)
            parcalar.append(
                F.interpolate(sl, size=(self.giris_boyut, self.giris_boyut), mode="bilinear", align_corners=False)
            )

        yigin = torch.stack(parcalar, dim=1)  # (B, 10, 3, S, S)
        yigin = yigin.view(b * 10, 3, self.giris_boyut, self.giris_boyut)
        yigin = torch.clamp((yigin + 2.5) / 5.0, 0.0, 1.0)
        return (yigin - self.img_mean) / self.img_std

    def ozellik_cikar(self, x_vol: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        b = x_vol.size(0)
        dilimler = self._hipokampal_triplanar_dilimler(x_vol)
        f = self.kesit_proj(self.govde(dilimler).view(b, 10, -1)) + self.konum_tip_emb

        att_logits = self.att_w(self.att_V(f) * self.att_U(f)).squeeze(-1)  # (B, 10)
        if self.training:
            drop_mask = torch.rand_like(att_logits) < 0.15
            # En az 8 kesitin aktif kalmasını garanti et
            for bi in range(b):
                if int((~drop_mask[bi]).sum()) < 8:
                    aktif_idx = torch.randperm(10, device=att_logits.device)[:8]
                    drop_mask[bi] = True
                    drop_mask[bi, aktif_idx] = False
            att_logits = att_logits.masked_fill(drop_mask, -1e4)

        a = torch.softmax(att_logits.float(), dim=1).to(f.dtype).unsqueeze(-1)
        h_img = torch.sum(a * f, dim=1)  # (B, 192)

        h_tab = self.klinik_kodlayici(x_tab)  # (B, 48)
        gamma, beta = self.film_gb(h_tab).chunk(2, dim=1)
        h_mod = h_img * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta

        return self.fuzyon_ara(torch.cat([h_mod, h_tab], dim=1))

    def forward(self, x_vol: torch.Tensor, x_tab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.ozellik_cikar(x_vol, x_tab)
        return self.sinif_baslik(h), self.sira_baslik(h)


class ModelEMA:
    """Eğitilebilir ağırlık ve buffer'ların üstel hareketli ortalamasını (EMA) tutar."""

    def __init__(self, model: nn.Module, decay: float = 0.990):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def guncelle(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.copy_(self.decay * v + (1.0 - self.decay) * src)
            else:
                v.copy_(src)


def siralama_olasiligi(logits_ord: torch.Tensor) -> torch.Tensor:
    """2'li kümülatif sıralı çıktıdan [P(y>=1), P(y>=2)] -> 3'lü olasılık dağılımı üretir."""
    s = torch.sigmoid(logits_ord.float())
    s1 = s[:, 0]
    s2 = torch.minimum(s[:, 1], s1)
    p0 = torch.clamp(1.0 - s1, min=0.0, max=1.0)
    p1 = torch.clamp(s1 - s2, min=0.0, max=1.0)
    p2 = torch.clamp(s2, min=0.0, max=1.0)
    p = torch.stack([p0, p1, p2], dim=1)
    return p / torch.clamp(p.sum(dim=1, keepdim=True), min=1e-6)


def birlesik_olasilik(logits_3: torch.Tensor, logits_ord: torch.Tensor) -> torch.Tensor:
    """0.75 * Softmax(logits_3) + 0.25 * P_ordinal birleşimi."""
    p3 = torch.softmax(logits_3.float(), dim=1)
    po = siralama_olasiligi(logits_ord)
    return 0.75 * p3 + 0.25 * po


class SiralamaDestekliKayip(nn.Module):
    """
    CE(label_smoothing=0.04) + 0.30 * Ordinal_BCE + 0.25 * Simetrik_Uc_Hata_Cezasi.
    """

    def __init__(self, ce_smoothing: float = 0.04, ord_w: float = 0.30, uc_w: float = 0.25):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=ce_smoothing)
        self.bce = nn.BCEWithLogitsLoss()
        self.ord_w = ord_w
        self.uc_w = uc_w

    def forward(self, logits_3: torch.Tensor, logits_ord: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss_ce = self.ce(logits_3, y)
        y_ord = torch.stack([(y >= 1).float(), (y >= 2).float()], dim=1)
        loss_ord = self.bce(logits_ord, y_ord)

        probs = torch.softmax(logits_3.float(), dim=1)
        is_cn = (y == 0).float()
        is_ad = (y == 2).float()
        loss_uc = torch.mean(probs[:, 2] * is_cn + probs[:, 0] * is_ad)
        return loss_ce + self.ord_w * loss_ord + self.uc_w * loss_uc
