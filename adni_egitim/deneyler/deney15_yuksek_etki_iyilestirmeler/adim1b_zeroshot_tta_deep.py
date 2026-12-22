# -*- coding: utf-8 -*-
r"""
adim1b_zeroshot_tta_deep.py — Deney 15 (Adim 1B):
Mevcut egitilmis Deney 14 derin ag agirliklarindan (0 yeniden egitim, ~1 dk GPU cikarimi)
iki yuksek-etkili, sifir-sizintili sinyal uretir:
  1. Denek-ayrik sCN/cAD -> sMCI/pMCI Sifir-Atis AD-Benzerlik Transferi (0/701 ortak denek!):
     - ConvNeXtTiny_25D_MIL_scn_cad_kat0..4.pt (OOF AUC 0.9446) -> sMCI/pMCI OOF & Test
     - MedicalNet3D_Sym4Ch_scn_cad_kat0..4.pt  (OOF AUC 0.9059) -> sMCI/pMCI OOF & Test
  2. Es-degiskenli Test-Zamani Artirma (TTA: Orijinal + L-R Flip):
     - Her kat k yalnizca kendi dogrulama kati va_m ve kilitli Test uzerinde degerlendirilir.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import convnext_tiny

torch.set_num_threads(4)

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.ortak_d15 import (  # noqa: E402
    VARSAYILAN_BOLME_V2,
    VARSAYILAN_CIKTI_D14,
    VARSAYILAN_CIKTI_D15,
    VARSAYILAN_GM_3T,
    VARSAYILAN_GM_714,
    VARSAYILAN_T1_3T,
    VARSAYILAN_T1_714,
    bolme_yukle,
    olasilik_satir_metrik,
)

COR_Y = [46, 51, 56, 61]
AX_Z = [34, 42, 50]
SAG_X = [32, 48, 64]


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


# ---------------- DENEY 14 BIREBIR MIMARI TANIMLARI ---------------- #


class ConvNeXtTinyMIL(nn.Module):
    def __init__(self, uc_sinif: bool = False):
        super().__init__()
        self.uc_sinif = uc_sinif
        base = convnext_tiny(weights=None)
        self.features = base.features
        self.avgpool = base.avgpool
        self.norm_bb = nn.LayerNorm(768)

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.kesit_proj = nn.Sequential(nn.Linear(768, 192), nn.LayerNorm(192), nn.GELU())
        self.konum_emb = nn.Parameter(torch.randn(1, 10, 192) * 0.02)

        self.att_V = nn.Sequential(nn.Linear(192, 96), nn.Tanh())
        self.att_U = nn.Sequential(nn.Linear(192, 96), nn.Sigmoid())
        self.att_w = nn.Linear(96, 1)

        self.kafa = nn.Sequential(
            nn.LayerNorm(192),
            nn.Dropout(0.35),
            nn.Linear(192, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        if uc_sinif:
            self.sinif_baslik = nn.Linear(128, 3)
            self.sira_baslik = nn.Linear(128, 2)
        else:
            self.ikili_baslik = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor):
        B, K, C, H, W = x.shape
        y = x.reshape(B * K, C, H, W)
        y = (y - self.img_mean) / self.img_std
        h = self.avgpool(self.features(y)).flatten(1)
        h = self.norm_bb(h)
        f = self.kesit_proj(h).view(B, K, -1) + self.konum_emb
        att = torch.softmax(
            self.att_w(self.att_V(f) * self.att_U(f)).squeeze(-1).float(), dim=1
        ).to(f.dtype).unsqueeze(-1)
        bag = torch.sum(att * f, dim=1)
        oz = self.kafa(bag)
        if self.uc_sinif:
            return self.sinif_baslik(oz), self.sira_baslik(oz)
        return self.ikili_baslik(oz).squeeze(-1)


class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, dilation: int = 1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3, stride=1, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class MedicalNet3DSym(nn.Module):
    def __init__(self, uc_sinif: bool = False):
        super().__init__()
        self.inplanes = 64
        self.uc_sinif = uc_sinif
        self.conv1 = nn.Conv3d(4, 64, kernel_size=7, stride=(2, 2, 2), padding=(3, 3, 3), bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2, stride=1, dilation=1)
        self.layer2 = self._make_layer(128, 2, stride=2, dilation=1)
        self.layer3 = self._make_layer(256, 2, stride=1, dilation=2)
        self.layer4 = self._make_layer(512, 2, stride=1, dilation=4)
        self.kafa = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Dropout(0.35),
            nn.Linear(1024, 128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        if uc_sinif:
            self.sinif_baslik = nn.Linear(128, 3)
            self.sira_baslik = nn.Linear(128, 2)
        else:
            self.ikili_baslik = nn.Linear(128, 1)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1, dilation: int = 1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes),
            )
        layers = [BasicBlock3D(self.inplanes, planes, stride=stride, dilation=dilation, downsample=downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock3D(self.inplanes, planes, stride=1, dilation=dilation))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        avg_p = F.adaptive_avg_pool3d(x, 1).flatten(1)
        max_p = F.adaptive_max_pool3d(x, 1).flatten(1)
        oz = self.kafa(torch.cat([avg_p, max_p], dim=1))
        if self.uc_sinif:
            return self.sinif_baslik(oz), self.sira_baslik(oz)
        return self.ikili_baslik(oz).squeeze(-1)


# ---------------- VERI YUKLEME + TTA CIKARIMI ---------------- #


def _t1_gm_csf(sid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_npz = VARSAYILAN_GM_714 / f"{sid}_gm_csf.npz"
    if p_npz.exists():
        p_t1 = VARSAYILAN_T1_714 / f"{sid}.npy"
    else:
        p_npz = VARSAYILAN_GM_3T / f"{sid}_gm_csf.npz"
        p_t1 = VARSAYILAN_T1_3T / f"{sid}.npy"
    t1 = np.load(p_t1).astype(np.float32)
    d = np.load(p_npz)
    return t1, d["gm"].astype(np.float32), d["csf"].astype(np.float32)


def _yukle_10kesit_ve_3d(sids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Tek disk gecisiyle hem (N,10,3,160,160) hem (N,3,64,72,64) float16 uretir."""
    N = len(sids)
    x10 = np.empty((N, 10, 3, 160, 160), dtype=np.float16)
    x3d = np.empty((N, 3, 64, 72, 64), dtype=np.float16)
    for i, sid in enumerate(sids):
        t1, gm, csf = _t1_gm_csf(str(sid))
        # 2.5D 10 kesit
        v2 = np.stack(
            [np.clip(gm, 0.0, 1.0), np.clip(csf, 0.0, 1.0), np.clip((t1 + 2.5) / 5.0, 0.0, 1.0)],
            axis=0,
        ).astype(np.float32)
        kesitler = [v2[:, :, y, :] for y in COR_Y] + [v2[:, z, :, :] for z in AX_Z] + [v2[:, :, :, x] for x in SAG_X]
        for k, sl in enumerate(kesitler):
            r = F.interpolate(torch.from_numpy(sl).unsqueeze(0), size=(160, 160), mode="bilinear", align_corners=False).squeeze(0)
            x10[i, k] = r.numpy().astype(np.float16)
        # 3D (3,64,72,64)
        v3 = np.stack(
            [np.clip(gm, 0.0, 1.0), np.clip(csf, 0.0, 1.0), np.clip(t1, -2.5, 3.5) / 3.0],
            axis=0,
        ).astype(np.float32)
        r3 = F.interpolate(torch.from_numpy(v3).unsqueeze(0), size=(64, 72, 64), mode="trilinear", align_corners=False).squeeze(0)
        x3d[i] = r3.numpy().astype(np.float16)
    return x10, x3d


@torch.no_grad()
def _predict_convnext_tta(model: nn.Module, X10: np.ndarray, device: torch.device, uc_sinif: bool, batch_size: int = 24) -> np.ndarray:
    model.eval()
    dl = DataLoader(TensorDataset(torch.from_numpy(X10)), batch_size=batch_size, shuffle=False)
    out_probs = []
    for (xb,) in dl:
        xb = xb.to(device, dtype=torch.float32, non_blocking=True)
        xb_flip = torch.flip(xb, dims=[-1])
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            o1 = model(xb)
            o2 = model(xb_flip)
            if uc_sinif:
                p = 0.5 * (birlesik_olasilik(o1[0], o1[1]) + birlesik_olasilik(o2[0], o2[1]))
            else:
                p1 = 0.5 * (torch.sigmoid(o1) + torch.sigmoid(o2)).unsqueeze(-1)
                p = torch.cat([1.0 - p1, p1], dim=-1)
        out_probs.append(p.float().cpu().numpy())
    return np.concatenate(out_probs, axis=0)


@torch.no_grad()
def _predict_mednet_tta(model: nn.Module, X3d: np.ndarray, device: torch.device, uc_sinif: bool, batch_size: int = 16) -> np.ndarray:
    model.eval()
    dl = DataLoader(TensorDataset(torch.from_numpy(X3d)), batch_size=batch_size, shuffle=False)
    out_probs = []
    for (xb3,) in dl:
        xb3 = xb3.to(device, dtype=torch.float32, non_blocking=True)
        asym = xb3[:, 0:1] - torch.flip(xb3[:, 0:1], dims=[-1])
        xb4 = torch.cat([xb3, asym], dim=1)
        xb4_flip = torch.flip(xb4, dims=[-1]).clone()
        xb4_flip[:, 3] = -xb4_flip[:, 3]
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            o1 = model(xb4)
            o2 = model(xb4_flip)
            if uc_sinif:
                p = 0.5 * (birlesik_olasilik(o1[0], o1[1]) + birlesik_olasilik(o2[0], o2[1]))
            else:
                p1 = 0.5 * (torch.sigmoid(o1) + torch.sigmoid(o2)).unsqueeze(-1)
                p = torch.cat([1.0 - p1, p1], dim=-1)
        out_probs.append(p.float().cpu().numpy())
    return np.concatenate(out_probs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME_V2)
    ap.add_argument("--d14-dizini", type=Path, default=VARSAYILAN_CIKTI_D14)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI_D15)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agirlik_dir = args.d14_dizini / "agirliklar"
    cdir = args.cikti_dizini
    cdir.mkdir(parents=True, exist_ok=True)
    print(f"[ADIM 1B] Cihaz={device} | Agirliklar={agirlik_dir}", flush=True)

    sonuclar = []

    # ---- 1) sMCI/pMCI: Hem Zero-Shot (sCN/cAD) hem Direct TTA ---- #
    t0 = time.time()
    sm_cv, sm_te, y_sm_cv, y_sm_te, _ = bolme_yukle("smci_pmci", args.bolme_dizini)
    scn_cv, _, _, _, _ = bolme_yukle("scn_cad", args.bolme_dizini)
    assert set(scn_cv["Subject ID"].astype(str)).isdisjoint(
        set(sm_cv["Subject ID"].astype(str)) | set(sm_te["Subject ID"].astype(str))
    ), "sCN/cAD ile sMCI/pMCI denek kesisimi!"

    print(f"\n[sMCI/pMCI] 701 denek (601 CV + 100 Test) 2.5D+3D RAM'e yukleniyor...", flush=True)
    X10_cv, X3d_cv = _yukle_10kesit_ve_3d(sm_cv["Subject ID"].astype(str).tolist())
    X10_te, X3d_te = _yukle_10kesit_ve_3d(sm_te["Subject ID"].astype(str).tolist())
    print(f"  Yuklendi ({time.time()-t0:.1f}s)", flush=True)

    # 1a) Zero-Shot sCN/cAD -> sMCI/pMCI (5-kat topluluk + TTA)
    p_cn_zs_cv = np.zeros((len(sm_cv), 2), dtype=np.float32)
    p_cn_zs_te = np.zeros((len(sm_te), 2), dtype=np.float32)
    p_mn_zs_cv = np.zeros((len(sm_cv), 2), dtype=np.float32)
    p_mn_zs_te = np.zeros((len(sm_te), 2), dtype=np.float32)

    for kat in range(5):
        m_cn = ConvNeXtTinyMIL(uc_sinif=False).to(device)
        m_cn.load_state_dict(torch.load(agirlik_dir / f"ConvNeXtTiny_25D_MIL_scn_cad_kat{kat}.pt", map_location=device, weights_only=True))
        p_cn_zs_cv += _predict_convnext_tta(m_cn, X10_cv, device, False) / 5.0
        p_cn_zs_te += _predict_convnext_tta(m_cn, X10_te, device, False) / 5.0
        del m_cn

        m_mn = MedicalNet3DSym(uc_sinif=False).to(device)
        m_mn.load_state_dict(torch.load(agirlik_dir / f"MedicalNet3D_Sym4Ch_scn_cad_kat{kat}.pt", map_location=device, weights_only=True))
        p_mn_zs_cv += _predict_mednet_tta(m_mn, X3d_cv, device, False) / 5.0
        p_mn_zs_te += _predict_mednet_tta(m_mn, X3d_te, device, False) / 5.0
        del m_mn
        torch.cuda.empty_cache()

    np.save(cdir / "oof_convnext_zeroshot_smci_pmci.npy", p_cn_zs_cv)
    np.save(cdir / "test_convnext_zeroshot_smci_pmci.npy", p_cn_zs_te)
    np.save(cdir / "oof_mednet_sym_zeroshot_smci_pmci.npy", p_mn_zs_cv)
    np.save(cdir / "test_mednet_sym_zeroshot_smci_pmci.npy", p_mn_zs_te)

    for ad, po, pt in [
        ("ConvNeXt_ZeroShot_sCN_cAD_TTA", p_cn_zs_cv, p_cn_zs_te),
        ("MedNet3D_ZeroShot_sCN_cAD_TTA", p_mn_zs_cv, p_mn_zs_te),
    ]:
        s = olasilik_satir_metrik("smci_pmci", ad, y_sm_cv, po, y_sm_te, pt, 2)
        sonuclar.append(s)
        print(f"  >> [smci_pmci] {ad:32s} | OOF F1={s['oof_f1']:.4f} AUC={s['oof_auc']:.4f} | Test F1={s['test_f1']:.4f} AUC={s['test_auc']:.4f}", flush=True)

    # 1b) Direct sMCI/pMCI checkpoints with TTA (kat k -> sadece va_m + test)
    p_cn_tta_cv = np.zeros((len(sm_cv), 2), dtype=np.float32)
    p_cn_tta_te = np.zeros((len(sm_te), 2), dtype=np.float32)
    p_mn_tta_cv = np.zeros((len(sm_cv), 2), dtype=np.float32)
    p_mn_tta_te = np.zeros((len(sm_te), 2), dtype=np.float32)
    vk_sm = sm_cv["val_kat"].values

    for kat in range(5):
        va_m = vk_sm == kat
        m_cn = ConvNeXtTinyMIL(uc_sinif=False).to(device)
        m_cn.load_state_dict(torch.load(agirlik_dir / f"ConvNeXtTiny_25D_MIL_smci_pmci_kat{kat}.pt", map_location=device, weights_only=True))
        p_cn_tta_cv[va_m] = _predict_convnext_tta(m_cn, X10_cv[va_m], device, False)
        p_cn_tta_te += _predict_convnext_tta(m_cn, X10_te, device, False) / 5.0
        del m_cn

        m_mn = MedicalNet3DSym(uc_sinif=False).to(device)
        m_mn.load_state_dict(torch.load(agirlik_dir / f"MedicalNet3D_Sym4Ch_smci_pmci_kat{kat}.pt", map_location=device, weights_only=True))
        p_mn_tta_cv[va_m] = _predict_mednet_tta(m_mn, X3d_cv[va_m], device, False)
        p_mn_tta_te += _predict_mednet_tta(m_mn, X3d_te, device, False) / 5.0
        del m_mn
        torch.cuda.empty_cache()

    np.save(cdir / "oof_convnext_tta_smci_pmci.npy", p_cn_tta_cv)
    np.save(cdir / "test_convnext_tta_smci_pmci.npy", p_cn_tta_te)
    np.save(cdir / "oof_mednet_sym_tta_smci_pmci.npy", p_mn_tta_cv)
    np.save(cdir / "test_mednet_sym_tta_smci_pmci.npy", p_mn_tta_te)

    for ad, po, pt in [
        ("ConvNeXt_Direct_TTA", p_cn_tta_cv, p_cn_tta_te),
        ("MedNet3D_Direct_TTA", p_mn_tta_cv, p_mn_tta_te),
    ]:
        s = olasilik_satir_metrik("smci_pmci", ad, y_sm_cv, po, y_sm_te, pt, 2)
        sonuclar.append(s)
        print(f"  >> [smci_pmci] {ad:32s} | OOF F1={s['oof_f1']:.4f} AUC={s['oof_auc']:.4f} | Test F1={s['test_f1']:.4f} AUC={s['test_auc']:.4f}", flush=True)

    del X10_cv, X3d_cv, X10_te, X3d_te
    gc.collect()

    # ---- 2) uc_sinif: Direct TTA (2392 CV + 300 Test, kat bazli RAM dostu) ---- #
    t1 = time.time()
    uc_cv, uc_te, y_uc_cv, y_uc_te, _ = bolme_yukle("uc_sinif", args.bolme_dizini)
    vk_uc = uc_cv["val_kat"].values
    print(f"\n[uc_sinif] 300 Test + 5 kat (2392 CV) TTA cikarimi basliyor...", flush=True)
    X10_te_uc, X3d_te_uc = _yukle_10kesit_ve_3d(uc_te["Subject ID"].astype(str).tolist())

    p_cn_uc_cv = np.zeros((len(uc_cv), 3), dtype=np.float32)
    p_cn_uc_te = np.zeros((len(uc_te), 3), dtype=np.float32)
    p_mn_uc_cv = np.zeros((len(uc_cv), 3), dtype=np.float32)
    p_mn_uc_te = np.zeros((len(uc_te), 3), dtype=np.float32)

    for kat in range(5):
        va_m = vk_uc == kat
        va_sids = uc_cv.loc[va_m, "Subject ID"].astype(str).tolist()
        X10_va, X3d_va = _yukle_10kesit_ve_3d(va_sids)

        m_cn = ConvNeXtTinyMIL(uc_sinif=True).to(device)
        m_cn.load_state_dict(torch.load(agirlik_dir / f"ConvNeXtTiny_25D_MIL_uc_sinif_kat{kat}.pt", map_location=device, weights_only=True))
        p_cn_uc_cv[va_m] = _predict_convnext_tta(m_cn, X10_va, device, True)
        p_cn_uc_te += _predict_convnext_tta(m_cn, X10_te_uc, device, True) / 5.0
        del m_cn

        m_mn = MedicalNet3DSym(uc_sinif=True).to(device)
        m_mn.load_state_dict(torch.load(agirlik_dir / f"MedicalNet3D_Sym4Ch_uc_sinif_kat{kat}.pt", map_location=device, weights_only=True))
        p_mn_uc_cv[va_m] = _predict_mednet_tta(m_mn, X3d_va, device, True)
        p_mn_uc_te += _predict_mednet_tta(m_mn, X3d_te_uc, device, True) / 5.0
        del m_mn, X10_va, X3d_va
        torch.cuda.empty_cache()
        gc.collect()
        print(f"  [uc_sinif Kat {kat}] TTA bitti ({time.time()-t1:.1f}s)", flush=True)

    np.save(cdir / "oof_convnext_tta_uc_sinif.npy", p_cn_uc_cv)
    np.save(cdir / "test_convnext_tta_uc_sinif.npy", p_cn_uc_te)
    np.save(cdir / "oof_mednet_sym_tta_uc_sinif.npy", p_mn_uc_cv)
    np.save(cdir / "test_mednet_sym_tta_uc_sinif.npy", p_mn_uc_te)

    for ad, po, pt in [
        ("ConvNeXt_Direct_TTA", p_cn_uc_cv, p_cn_uc_te),
        ("MedNet3D_Direct_TTA", p_mn_uc_cv, p_mn_uc_te),
    ]:
        s = olasilik_satir_metrik("uc_sinif", ad, y_uc_cv, po, y_uc_te, pt, 3)
        sonuclar.append(s)
        print(f"  >> [uc_sinif] {ad:32s} | OOF F1={s['oof_f1']:.4f} AUC={s['oof_auc']:.4f} | Test F1={s['test_f1']:.4f} AUC={s['test_auc']:.4f}", flush=True)

    df_s = pd.DataFrame(sonuclar)
    df_s.to_csv(cdir / "sonuc_adim1b_zeroshot_tta.csv", index=False)
    print("\n[TAMAM] Adim 1B (Zero-Shot Transfer + TTA) kaydedildi.", flush=True)
    print(df_s.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
