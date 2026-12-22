# -*- coding: utf-8 -*-
r"""
adim1_mtl3d_dualscale_film.py — Deney 16 (Yontem 1 — Cift-Olcekli 3B MTL + FiLM + Brain-Age + Alan Rastgelelestirme):
Mevcut MedicalNet3D_Sym4Ch darbogazlarini asmak icin 4 mimari yenilik birlestirilir:
  1. Cift-Olcekli 3B Temsil:
     - Yerel Yuksek-Cozunurluklu Bilateral MTL Kirpimi [z=14:54, y=34:78, x=16:80] -> (4, 40, 44, 64)
       tam dogal MNI cozunurlugunde (sifir bulaniklastirma, orta hata gore tam simetrik!) + ResSE3D
     - Kuresel Tum-Beyin (4, 48, 56, 48) + 23 tibbi veri setinde on-egitimli MedicalNet ResNet3D-18
  2. FiLM Fizyolojik Kosullama: (Age, Age^2, Sex, TIV) ile yaslanmaya bagli yanlis pozitifleri azaltir
     (tarayici/uretici FiLM'e VERILMEZ -> kisayol engellenir).
  3. Cok-Gorevli Yardimci Brain-Age Basligi (SmoothL1Loss, lambda=0.15) -> tum deneklerden ek denetim.
  4. GPU Tarayici-Fizigi Alan Rastgelelestirme (3B B1 bias alani + T1 gamma + Rician gurultu +
     es-degiskenli L-R flip) + 2-gorunumlu es-degiskenli TTA.
  5. sMCI/pMCI icin denek-ayrik sCN/cAD agirliklarindan hem Sifir-Atis hem Ince-Ayar Transferi.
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
from torch.utils.data import DataLoader, Dataset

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
    bolme_yukle,
    dengeli_metrik_hesapla,
    ikili_metrik_hesapla,
    olasilik_satir_metrik,
    val_esik_bul,
)
from adni_egitim.deneyler.deney16_orta_efor_yuksek_tavan.ortak_d16 import (  # noqa: E402
    DengeliOrnekleyici,
    FiLMConditioner,
    IkiliYumusakKayip,
    ModelEMA,
    SiralamaDestekliKayip,
    VARSAYILAN_CIKTI_D16,
    VARSAYILAN_PRETRAINED_MEDNET,
    birlesik_olasilik,
    demo_ve_yas_hazirla,
    gpu_scanner_augment_3d,
    t1_gm_csf_yukle,
    tiv_sozlugu_yukle,
    tohum_sabitle,
)


# ---------------- MIMARI BILESENLERI ---------------- #


class SEBlock3D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool3d(x, 1).flatten(1)
        w = self.fc(w).view(x.size(0), x.size(1), 1, 1, 1)
        return x * w


class ResSEBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.se = SEBlock3D(out_ch)
        self.act = nn.GELU()
        self.short = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return self.act(h + self.short(x))


class BasicBlock3D(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1, dilation: int = 1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(planes, planes, 3, stride=1, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            res = self.downsample(x)
        return self.relu(out + res)


class MedicalNetBackbone(nn.Module):
    def __init__(self, in_ch: int = 4, pretrained_path: Path | None = None):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv3d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2, stride=1, dilation=1)
        self.layer2 = self._make_layer(128, 2, stride=2, dilation=1)
        self.layer3 = self._make_layer(256, 2, stride=1, dilation=2)
        self.layer4 = self._make_layer(512, 2, stride=1, dilation=4)

        if pretrained_path is not None and pretrained_path.exists():
            ckpt = torch.load(str(pretrained_path), map_location="cpu", weights_only=False)
            sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            temiz = {}
            for k, v in sd.items():
                nk = k[7:] if k.startswith("module.") else k
                if nk == "conv1.weight" and v.shape[1] == 1 and in_ch != 1:
                    v = v.repeat(1, in_ch, 1, 1, 1) / float(in_ch)
                temiz[nk] = v
            self.load_state_dict(temiz, strict=False)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1, dilation: int = 1):
        ds = None
        if stride != 1 or self.inplanes != planes:
            ds = nn.Sequential(
                nn.Conv3d(self.inplanes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm3d(planes),
            )
        layers = [BasicBlock3D(self.inplanes, planes, stride=stride, dilation=dilation, downsample=ds)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock3D(self.inplanes, planes, stride=1, dilation=dilation))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return torch.cat([F.adaptive_avg_pool3d(x, 1).flatten(1), F.adaptive_max_pool3d(x, 1).flatten(1)], dim=1)


class DualScaleMTL3DFiLM(nn.Module):
    """
    Cift-Olcekli 3B Ag:
      - Yerel Yuksek-Cozunurluklu MTL Kolu (4, 40, 44, 64) -> ResSE3D -> 192-d
      - Kuresel MedicalNet3D-ResNet18 Kolu (4, 48, 56, 48) -> 1024-d -> 192-d
      - FiLM(Age, Age^2, Sex, TIV) -> 384 -> 192 -> Sinif Basligi + Yardimci Brain-Age Basligi
    """

    def __init__(self, uc_sinif: bool = False, pretrained_path: Path | None = None):
        super().__init__()
        self.uc_sinif = uc_sinif

        # Kol 1: Dogal cozunurluklu Bilateral MTL / Hipokampus kodlayicisi (VRAM dostu 24->48->96->192)
        self.mtl_enc = nn.Sequential(
            nn.Conv3d(4, 24, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(24),
            nn.GELU(),
            ResSEBlock3D(24, 48, stride=2),    # 20 x 22 x 32
            ResSEBlock3D(48, 96, stride=2),    # 10 x 11 x 16
            ResSEBlock3D(96, 192, stride=2),   # 5 x 6 x 8
            ResSEBlock3D(192, 192, stride=1),
        )
        self.mtl_proj = nn.Sequential(
            nn.LayerNorm(384),
            nn.Dropout(0.30),
            nn.Linear(384, 192),
            nn.GELU(),
        )

        # Kol 2: Kuresel MedicalNet3D-ResNet18
        self.glob_enc = MedicalNetBackbone(in_ch=4, pretrained_path=pretrained_path)
        self.glob_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Dropout(0.35),
            nn.Linear(1024, 192),
            nn.GELU(),
        )

        # Capraz-olcek FiLM kosullamasi
        self.film = FiLMConditioner(demo_dim=4, feat_dim=384)
        self.kafa = nn.Sequential(
            nn.LayerNorm(384),
            nn.Dropout(0.35),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        if uc_sinif:
            self.sinif_baslik = nn.Linear(192, 3)
            self.sira_baslik = nn.Linear(192, 2)
        else:
            self.ikili_baslik = nn.Linear(192, 1)

        # Yardimci cok-gorevli Brain-Age basligi (sadece MR temsilinden kronolojik yasi tahmin eder ->
        # biyolojik yaslanma ve atrofi temsilini keskinlestirir!)
        self.age_baslik = nn.Linear(384, 1)

    def forward(self, x_mtl: torch.Tensor, x_glob: torch.Tensor, demo: torch.Tensor):
        fm = self.mtl_enc(x_mtl)
        hm = self.mtl_proj(
            torch.cat([F.adaptive_avg_pool3d(fm, 1).flatten(1), F.adaptive_max_pool3d(fm, 1).flatten(1)], dim=1)
        )
        hg = self.glob_proj(self.glob_enc(x_glob))
        h_raw = torch.cat([hm, hg], dim=1)  # (B, 384) — yas bilgisi girmeden once!
        age_pred = self.age_baslik(h_raw).squeeze(-1)

        # Yas/Cinsiyet/TIV FiLM kosullamasi
        h_cond = self.film(h_raw, demo)
        oz = self.kafa(h_cond)
        if self.uc_sinif:
            return (self.sinif_baslik(oz), self.sira_baslik(oz)), age_pred
        return self.ikili_baslik(oz).squeeze(-1), age_pred


# ---------------- VERI YUKLEME VE DATASET ---------------- #


def _ram_dualscale_yukle(sids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Tek disk gecisiyle her denek icin:
      - X_mtl:  (N, 3, 40, 44, 64) float16 (tam dogal MNI cozunurlukte bilateral MTL!)
      - X_glob: (N, 3, 48, 56, 48) float16 (2x kucultulmus tum beyin)
    """
    N = len(sids)
    x_mtl = np.empty((N, 3, 40, 44, 64), dtype=np.float16)
    x_glob = np.empty((N, 3, 48, 56, 48), dtype=np.float16)
    for i, sid in enumerate(sids):
        t1, gm, csf = t1_gm_csf_yukle(str(sid))
        vol = np.stack(
            [
                np.clip(gm, 0.0, 1.0),
                np.clip(csf, 0.0, 1.0),
                np.clip(t1, -2.5, 3.5) / 3.0,
            ],
            axis=0,
        ).astype(np.float32)  # (3, 96, 112, 96)
        # Tam orta-hat simetrik bilateral MTL kirpimi (x=16..80 -> 96-80=16!)
        x_mtl[i] = vol[:, 14:54, 34:78, 16:80].astype(np.float16)
        # Hizli 2x2x2 blok ortalamali tum-beyin (48x56x48)
        x_glob[i] = vol.reshape(3, 48, 2, 56, 2, 48, 2).mean(axis=(2, 4, 6)).astype(np.float16)
    return x_mtl, x_glob


class DualScaleDataset(Dataset):
    def __init__(
        self,
        X_mtl: np.ndarray,
        X_glob: np.ndarray,
        demo: np.ndarray,
        age_t: np.ndarray,
        y: np.ndarray,
        egitim: bool = False,
    ):
        self.X_mtl = X_mtl
        self.X_glob = X_glob
        self.demo = demo.astype(np.float32)
        self.age_t = age_t.astype(np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.egitim = egitim

    def __len__(self) -> int:
        return len(self.y)

    @staticmethod
    def _ekle_asym(v3: np.ndarray) -> np.ndarray:
        asym = v3[0] - v3[0, :, :, ::-1]
        return np.concatenate([v3, asym[None, ...]], axis=0)

    def __getitem__(self, idx: int):
        xm = self._ekle_asym(self.X_mtl[idx].astype(np.float32))
        xg = self._ekle_asym(self.X_glob[idx].astype(np.float32))

        if self.egitim:
            # Ortak es-degiskenli L-R flip (iki olcekte birden tutarli!)
            if np.random.rand() < 0.5:
                xm = xm[:, :, :, ::-1].copy()
                xm[3] = -xm[3]
                xg = xg[:, :, :, ::-1].copy()
                xg[3] = -xg[3]
            # Hafif 3B oteleme
            for ax in (1, 2, 3):
                sm = int(np.random.randint(-2, 3))
                if sm != 0:
                    xm = np.roll(xm, sm, axis=ax)
                sg = int(np.random.randint(-2, 3))
                if sg != 0:
                    xg = np.roll(xg, sg, axis=ax)

        return (
            torch.from_numpy(xm),
            torch.from_numpy(xg),
            torch.from_numpy(self.demo[idx]),
            torch.tensor(self.age_t[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long),
        )


@torch.no_grad()
def _tahmin_tta(model: nn.Module, loader: DataLoader, device: torch.device, uc_sinif: bool, tta: bool = True) -> np.ndarray:
    """2-gorunumlu es-degiskenli L-R flip TTA (tta=False iken hizli 1-gorunum)."""
    model.eval()
    probs = []
    for xm, xg, dm, _, _ in loader:
        xm = xm.to(device, non_blocking=True)
        xg = xg.to(device, non_blocking=True)
        dm = dm.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            o1, _ = model(xm, xg, dm)
            if tta:
                xm_f = torch.flip(xm, dims=[-1]).clone()
                xm_f[:, 3] = -xm_f[:, 3]
                xg_f = torch.flip(xg, dims=[-1]).clone()
                xg_f[:, 3] = -xg_f[:, 3]
                o2, _ = model(xm_f, xg_f, dm)
                if uc_sinif:
                    p = 0.5 * (birlesik_olasilik(o1[0], o1[1]) + birlesik_olasilik(o2[0], o2[1]))
                else:
                    p1 = 0.5 * (torch.sigmoid(o1) + torch.sigmoid(o2)).unsqueeze(-1)
                    p = torch.cat([1.0 - p1, p1], dim=-1)
            else:
                if uc_sinif:
                    p = birlesik_olasilik(o1[0], o1[1])
                else:
                    p1 = torch.sigmoid(o1).unsqueeze(-1)
                    p = torch.cat([1.0 - p1, p1], dim=-1)
        probs.append(p.float().cpu().numpy())
    return np.concatenate(probs, axis=0)


def gorev_egit(
    gorev: str,
    bolme_dizini: Path,
    cikti_dizini: Path,
    tiv_map: dict[str, float],
    epochs: int = 16,
    batch_size: int = 16,
    lr: float = 4e-4,
    warmstart_gorev: str | None = None,
    tohum: int = 42,
) -> dict:
    model_adi = "MTL3D_DualScale_FiLM"
    ok_bayrak = cikti_dizini / f"_{gorev}_{model_adi}.ok"
    oof_yol = cikti_dizini / f"oof_mtl3d_film_{gorev}.npy"
    te_yol = cikti_dizini / f"test_mtl3d_film_{gorev}.npy"
    agirlik_dir = cikti_dizini / "agirliklar"
    agirlik_dir.mkdir(parents=True, exist_ok=True)

    cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, bolme_dizini)
    has_test = len(test_df) > 0
    uc_sinif = n_sinif == 3

    if ok_bayrak.exists() and oof_yol.exists() and (not has_test or te_yol.exists()):
        print(f"[ATLA] {gorev} / {model_adi} zaten tamam.", flush=True)
        p_oof = np.load(oof_yol)
        p_te = np.load(te_yol) if has_test else None
        return olasilik_satir_metrik(gorev, model_adi, y_cv, p_oof, y_te, p_te, n_sinif)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"\n{'='*76}\n[ADIM 1 - 3B] {model_adi} | gorev={gorev} | CV={len(cv_df)} Test={len(test_df)} | warmstart={warmstart_gorev}\n{'='*76}", flush=True)
    Xm_cv, Xg_cv = _ram_dualscale_yukle(cv_df["Subject ID"].astype(str).tolist())
    Xm_te, Xg_te = _ram_dualscale_yukle(test_df["Subject ID"].astype(str).tolist()) if has_test else (None, None)
    print(f"  [RAM] Cift-olcekli 3B hacimler yuklendi ({time.time()-t0:.1f}s)", flush=True)

    p_oof = np.zeros((len(cv_df), n_sinif), dtype=np.float32)
    p_te = np.zeros((len(test_df), n_sinif), dtype=np.float32) if has_test else None
    val_kat = cv_df["val_kat"].values
    katlar = sorted(np.unique(val_kat))
    huber = nn.SmoothL1Loss()

    for kat in katlar:
        tk = time.time()
        tohum_sabitle(tohum + int(kat) * 37)
        tr_m = val_kat != kat
        va_m = val_kat == kat

        # TIV istatistikleri YALNIZCA egitim katindan!
        dm_tr, age_tr, tiv_mu, tiv_sd = demo_ve_yas_hazirla(cv_df.loc[tr_m], tiv_map)
        dm_va, age_va, _, _ = demo_ve_yas_hazirla(cv_df.loc[va_m], tiv_map, tiv_mu, tiv_sd)
        dm_te, age_te, _, _ = demo_ve_yas_hazirla(test_df, tiv_map, tiv_mu, tiv_sd) if has_test else (None, None, 0.0, 1.0)

        tr_ds = DualScaleDataset(Xm_cv[tr_m], Xg_cv[tr_m], dm_tr, age_tr, y_cv[tr_m], egitim=True)
        va_ds = DualScaleDataset(Xm_cv[va_m], Xg_cv[va_m], dm_va, age_va, y_cv[va_m], egitim=False)
        te_ds = DualScaleDataset(Xm_te, Xg_te, dm_te, age_te, y_te, egitim=False) if has_test else None

        sampler = DengeliOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True) if has_test else None

        pre_p = None if warmstart_gorev else VARSAYILAN_PRETRAINED_MEDNET
        model = DualScaleMTL3DFiLM(uc_sinif=uc_sinif, pretrained_path=pre_p).to(device)
        if warmstart_gorev:
            ws_yol = agirlik_dir / f"{model_adi}_{warmstart_gorev}_kat{kat}.pt"
            model.load_state_dict(torch.load(ws_yol, map_location=device, weights_only=True))

        # Diferansiyel ogrenme orani: MedicalNet omurga 0.25x, MTL+FiLM+Kafa 1.0x
        glob_params = list(model.glob_enc.parameters())
        glob_ids = {id(p) for p in glob_params}
        head_params = [p for p in model.parameters() if id(p) not in glob_ids]
        opt = torch.optim.AdamW(
            [
                {"params": glob_params, "lr": lr * 0.25, "weight_decay": 1e-4},
                {"params": head_params, "lr": lr, "weight_decay": 2e-4},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        ema = ModelEMA(model, decay=0.95)
        kayip_fn = SiralamaDestekliKayip() if uc_sinif else IkiliYumusakKayip()

        en_iyi_skor, en_iyi_ep, sabir = -1e9, 0, 0
        en_va_p, en_te_p = None, None
        sabir_limit = 5

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            n_b = 0
            for xm, xg, dm, age_b, yb in tr_loader:
                xm = xm.to(device, non_blocking=True)
                xg = xg.to(device, non_blocking=True)
                dm = dm.to(device, non_blocking=True)
                age_b = age_b.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                # GPU Tarayici-Fizigi Alan Rastgelelestirme
                xm = gpu_scanner_augment_3d(xm)
                xg = gpu_scanner_augment_3d(xg)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out, age_pred = model(xm, xg, dm)
                    l_cls = kayip_fn(out[0], out[1], yb) if uc_sinif else kayip_fn(out, yb)
                    l_age = huber(age_pred, age_b)
                    loss = l_cls + 0.15 * l_age
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                ema.update(model)
                tr_loss += float(loss.item())
                n_b += 1

            sched.step()
            va_p = _tahmin_tta(ema.ema, va_loader, device, uc_sinif, tta=False)
            if uc_sinif:
                m_va = dengeli_metrik_hesapla(y_cv[va_m], va_p)
                skor = 0.5 * m_va["bf1"] + 0.5 * m_va["auc"]
                va_str = f"va_bf1={m_va['bf1']:.4f} va_auc={m_va['auc']:.4f}"
            else:
                es = val_esik_bul(y_cv[va_m], va_p[:, 1])
                m_va = ikili_metrik_hesapla(y_cv[va_m], va_p[:, 1], es)
                skor = m_va["auc"]
                va_str = f"va_f1={m_va['f1']:.4f} va_auc={m_va['auc']:.4f}"

            if skor > en_iyi_skor:
                en_iyi_skor, en_iyi_ep, sabir = skor, ep, 0
                torch.save(ema.ema.state_dict(), agirlik_dir / f"{model_adi}_{gorev}_kat{kat}.pt")
                mark = "*"
            else:
                sabir += 1
                mark = " "

            if ep == 1 or ep % 4 == 0 or mark == "*" or sabir >= sabir_limit:
                print(f"  [Kat {kat} Ep {ep:02d}/{epochs}] tr_loss={tr_loss/max(n_b,1):.4f} | {va_str} {mark}", flush=True)
            if sabir >= sabir_limit:
                break

        # En iyi agirlikla 2-gorunumlu es-degiskenli TTA tahmini
        ema.ema.load_state_dict(torch.load(agirlik_dir / f"{model_adi}_{gorev}_kat{kat}.pt", map_location=device, weights_only=True))
        p_oof[va_m] = _tahmin_tta(ema.ema, va_loader, device, uc_sinif, tta=True)
        if has_test and te_loader is not None:
            p_te += _tahmin_tta(ema.ema, te_loader, device, uc_sinif, tta=True) / len(katlar)
        print(f"  >> [Kat {kat} BITTI] en_iyi_ep={en_iyi_ep} skor={en_iyi_skor:.4f} ({time.time()-tk:.1f}s)", flush=True)

        del model, ema, opt, sched
        torch.cuda.empty_cache()
        gc.collect()

    del Xm_cv, Xg_cv, Xm_te, Xg_te
    gc.collect()
    np.save(oof_yol, p_oof)
    if has_test:
        np.save(te_yol, p_te)
    ok_bayrak.write_text("ok", encoding="utf-8")

    s = olasilik_satir_metrik(gorev, model_adi, y_cv, p_oof, y_te, p_te, n_sinif)
    te_s = f"Test F1={s['test_f1']:.4f} AUC={s['test_auc']:.4f} BAcc={s['test_bacc']:.4f}" if has_test else "Test=N/A"
    print(f"\n  ==> [{gorev}] {model_adi} | OOF F1={s['oof_f1']:.4f} AUC={s['oof_auc']:.4f} | {te_s}", flush=True)
    return s


def zeroshot_scn_to_smci(bolme_dizini: Path, cikti_dizini: Path, tiv_map: dict[str, float]) -> dict:
    """Denek-ayrik sCN/cAD 5-kat toplulugunu sMCI/pMCI uzerinde 0-atis TTA ile degerlendirir."""
    model_adi = "MTL3D_DualScale_FiLM"
    agirlik_dir = cikti_dizini / "agirliklar"
    scn_cv, _, _, _, _ = bolme_yukle("scn_cad", bolme_dizini)
    sm_cv, sm_te, y_sm_cv, y_sm_te, _ = bolme_yukle("smci_pmci", bolme_dizini)
    assert set(scn_cv["Subject ID"].astype(str)).isdisjoint(
        set(sm_cv["Subject ID"].astype(str)) | set(sm_te["Subject ID"].astype(str))
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xm_cv, Xg_cv = _ram_dualscale_yukle(sm_cv["Subject ID"].astype(str).tolist())
    Xm_te, Xg_te = _ram_dualscale_yukle(sm_te["Subject ID"].astype(str).tolist())
    _, _, tiv_mu, tiv_sd = demo_ve_yas_hazirla(scn_cv, tiv_map)
    dm_cv, age_cv, _, _ = demo_ve_yas_hazirla(sm_cv, tiv_map, tiv_mu, tiv_sd)
    dm_te, age_te, _, _ = demo_ve_yas_hazirla(sm_te, tiv_map, tiv_mu, tiv_sd)

    dl_cv = DataLoader(DualScaleDataset(Xm_cv, Xg_cv, dm_cv, age_cv, y_sm_cv, False), batch_size=16, shuffle=False)
    dl_te = DataLoader(DualScaleDataset(Xm_te, Xg_te, dm_te, age_te, y_sm_te, False), batch_size=16, shuffle=False)

    p_cv = np.zeros((len(sm_cv), 2), dtype=np.float32)
    p_te = np.zeros((len(sm_te), 2), dtype=np.float32)
    for kat in range(5):
        m = DualScaleMTL3DFiLM(uc_sinif=False, pretrained_path=None).to(device)
        m.load_state_dict(torch.load(agirlik_dir / f"{model_adi}_scn_cad_kat{kat}.pt", map_location=device, weights_only=True))
        p_cv += _tahmin_tta(m, dl_cv, device, False) / 5.0
        p_te += _tahmin_tta(m, dl_te, device, False) / 5.0
        del m
        torch.cuda.empty_cache()

    np.save(cikti_dizini / "oof_mtl3d_film_zeroshot_smci_pmci.npy", p_cv)
    np.save(cikti_dizini / "test_mtl3d_film_zeroshot_smci_pmci.npy", p_te)
    s = olasilik_satir_metrik("smci_pmci", "MTL3D_DualScale_FiLM_ZeroShot", y_sm_cv, p_cv, y_sm_te, p_te, 2)
    print(f"  ==> [smci_pmci] MTL3D_DualScale_FiLM_ZeroShot | OOF F1={s['oof_f1']:.4f} AUC={s['oof_auc']:.4f} | Test F1={s['test_f1']:.4f} AUC={s['test_auc']:.4f} BAcc={s['test_bacc']:.4f}", flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME_V2)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI_D16)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    tiv_map = tiv_sozlugu_yukle()
    sonuclar = []

    sonuclar.append(gorev_egit("scn_cad", args.bolme_dizini, args.cikti_dizini, tiv_map, epochs=14, batch_size=12, lr=3.5e-4, tohum=args.tohum))
    sonuclar.append(zeroshot_scn_to_smci(args.bolme_dizini, args.cikti_dizini, tiv_map))
    sonuclar.append(gorev_egit("smci_pmci", args.bolme_dizini, args.cikti_dizini, tiv_map, epochs=12, batch_size=12, lr=1.5e-4, warmstart_gorev="scn_cad", tohum=args.tohum))
    sonuclar.append(gorev_egit("uc_sinif", args.bolme_dizini, args.cikti_dizini, tiv_map, epochs=14, batch_size=12, lr=3.0e-4, tohum=args.tohum))

    df = pd.DataFrame(sonuclar)
    df.to_csv(args.cikti_dizini / "sonuc_adim1_mtl3d_film.csv", index=False)
    print("\n[TAMAM] Adim 1 (MTL3D_DualScale_FiLM) sonuclari:", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
