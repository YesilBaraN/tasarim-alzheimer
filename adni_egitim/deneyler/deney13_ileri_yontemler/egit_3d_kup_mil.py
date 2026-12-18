# -*- coding: utf-8 -*-
"""
egit_3d_kup_mil.py — Deney 13 (Bolum 3):
3B Beyin MR'ini Kucuk 3B Kuplere (36 x 32^3) Bolerek Egitim:
  - Girdi: (3, 96, 112, 96) = [Diffeo Mod_GM, CSF, log_Jacobian]
  - Beyin ici 3x4x3 = 36 adet ortusen 32x32x32 3B kup (patch).
  - Paylasilan 3B ResNet-SE Kup Kodlayici + 3B Konumsal Gomme (3D Positional Embedding).
  - Iki mimari kiyaslamasi:
      1) Cube3D_GatedMIL         : Gated Attention MIL + dogal 3B kup XAI dikkat agirliklari
      2) Cube3D_PatchTransformer : 2-katmanli Kupler-Arasi Transformer + Gated Attention Pooling
  - Gorevler: scn_cad (5-kat OOF), smci_pmci (5-kat + Kilitli Test), uc_sinif (5-kat + Kilitli Test).
  - Standart ortak_log.py her-epoch Train | Val | Test loglamasi ve .ok kaldigi-yerden-devam destegi.
"""
from __future__ import annotations

import argparse
import gc
import json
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
torch.set_num_threads(4)
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import (  # noqa: E402
    DengeliEpochOrnekleyici,
    _amp_scaler,
    dengeli_metrik_hesapla,
    oof_carpan_ara_bf1,
    tohum_sabitle,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    DengeliIkiliOrnekleyici,
    IkiliYumusakKayip,
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.deneyler.deney13_ileri_yontemler.ortak_deney13 import (  # noqa: E402
    VARSAYILAN_CIKTI,
    VARSAYILAN_DIFFEO,
    VARSAYILAN_GM_3T,
    VARSAYILAN_GM_714,
    VARSAYILAN_T1_3T,
    VARSAYILAN_T1_714,
    bolme_yukle,
    olasilik_satir_metrik,
    ram_3ch_yukle,
)
from adni_egitim.ortak.modeller_v4 import (  # noqa: E402
    ModelEMA,
    SiralamaDestekliKayip,
    birlesik_olasilik,
)
from adni_egitim.ortak.ortak_log import (  # noqa: E402
    early_stop_yaz,
    epoch_satiri_yaz,
    kat_basligi_yaz,
    kat_ozeti_yaz,
)

# 3x3x3 = 27 ortusen 24x24x24 kup baslangic koordinatlari (64 x 72 x 64 RAM hacminde)
KUP_BOYUT = 24
KUP_D = [4, 20, 36]
KUP_H = [4, 24, 44]
KUP_W = [4, 20, 36]
KUP_KOORD = [(d, h, w) for d in KUP_D for h in KUP_H for w in KUP_W]
N_KUP = len(KUP_KOORD)  # 27


class Kup3BVeriSeti(Dataset):
    """RAM'deki float16 (N, 3, 64, 72, 64) dizisinden 27 adet (3,24,24,24) 3B kup cikarir."""

    def __init__(self, X_ram: np.ndarray, y: np.ndarray, egitim: bool = False):
        self.X = X_ram
        self.y = np.asarray(y, dtype=np.int64)
        self.egitim = egitim

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        vol = self.X[idx].astype(np.float32)
        dd = dh = dw = 0
        if self.egitim:
            if np.random.rand() < 0.5:
                vol = vol[:, :, :, ::-1].copy()
            dd = int(np.random.randint(-2, 3))
            dh = int(np.random.randint(-2, 3))
            dw = int(np.random.randint(-2, 3))
            scale = float(np.random.uniform(0.92, 1.08))
            vol[0] *= scale
            vol[2] *= scale

        D, H, W = vol.shape[1:]
        kupler = np.empty((N_KUP, 3, KUP_BOYUT, KUP_BOYUT, KUP_BOYUT), dtype=np.float32)
        for k, (d0, h0, w0) in enumerate(KUP_KOORD):
            d = max(0, min(D - KUP_BOYUT, d0 + dd))
            h = max(0, min(H - KUP_BOYUT, h0 + dh))
            w = max(0, min(W - KUP_BOYUT, w0 + dw))
            kupler[k] = vol[:, d:d + KUP_BOYUT, h:h + KUP_BOYUT, w:w + KUP_BOYUT]

        return torch.from_numpy(kupler), torch.tensor(self.y[idx], dtype=torch.long)


class SEBlock3D(nn.Module):
    def __init__(self, c: int, r: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(c, max(c // r, 8)),
            nn.SiLU(inplace=True),
            nn.Linear(max(c // r, 8), c),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1, 1)
        return x * w


class ResBlock3D(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        g = 8 if cout % 8 == 0 else 4
        self.conv1 = nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, cout)
        self.se = SEBlock3D(cout)
        self.act = nn.SiLU(inplace=True)
        self.short = (
            nn.Sequential(nn.Conv3d(cin, cout, 1, stride=stride, bias=False), nn.GroupNorm(g, cout))
            if (cin != cout or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.se(self.gn2(self.conv2(h)))
        return self.act(h + self.short(x))


class Shared3DCubeEncoder(nn.Module):
    """32x32x32 3B kupler icin paylasilan hafif 3B ResNet-SE kodlayici -> d_model=128."""

    def __init__(self, in_ch: int = 3, d_model: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, 24, 3, stride=2, padding=1, bias=False),  # 16^3
            nn.GroupNorm(8, 24),
            nn.SiLU(inplace=True),
        )
        self.b1 = ResBlock3D(24, 48, stride=2)   # 8^3
        self.b2 = ResBlock3D(48, 96, stride=2)   # 4^3
        self.b3 = ResBlock3D(96, 128, stride=2)  # 2^3
        self.proj = nn.Sequential(
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b3(self.b2(self.b1(self.stem(x))))
        avg_p = F.adaptive_avg_pool3d(h, 1).flatten(1)
        max_p = F.adaptive_max_pool3d(h, 1).flatten(1)
        return self.proj(torch.cat([avg_p, max_p], dim=1))


class Cube3DMILModel(nn.Module):
    """
    use_transformer=False -> Cube3D_GatedMIL
    use_transformer=True  -> Cube3D_PatchTransformer (2-katmanli Kupler-Arasi Self-Attention)
    """

    def __init__(self, uc_sinif: bool = False, use_transformer: bool = False,
                 d_model: int = 128, patch_dropout: float = 0.15):
        super().__init__()
        self.uc_sinif = uc_sinif
        self.use_transformer = use_transformer
        self.patch_dropout = patch_dropout
        self.encoder = Shared3DCubeEncoder(in_ch=3, d_model=d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, N_KUP, d_model) * 0.02)

        if use_transformer:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                dropout=0.20, activation="gelu", batch_first=True, norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        else:
            self.transformer = None

        self.att_V = nn.Sequential(nn.Linear(d_model, 64), nn.Tanh())
        self.att_U = nn.Sequential(nn.Linear(d_model, 64), nn.Sigmoid())
        self.att_w = nn.Linear(64, 1)

        self.kafa = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.30),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        if uc_sinif:
            self.sinif_baslik = nn.Linear(64, 3)
            self.sira_baslik = nn.Linear(64, 2)
        else:
            self.ikili_baslik = nn.Linear(64, 1)

    def forward(self, kupler: torch.Tensor, return_att: bool = False):
        B, K, C, D, H, W = kupler.shape
        feat = self.encoder(kupler.reshape(B * K, C, D, H, W)).view(B, K, -1)
        feat = feat + self.pos_emb

        if self.training and self.patch_dropout > 0:
            keep = (torch.rand(B, K, 1, device=feat.device) > self.patch_dropout).float()
            # En az 1 kup acik kalsin
            keep[:, 0, :] = 1.0
            feat = feat * keep

        if self.transformer is not None:
            feat = self.transformer(feat)

        logits_att = self.att_w(self.att_V(feat) * self.att_U(feat)).squeeze(-1)
        att = torch.softmax(logits_att.float(), dim=1).to(feat.dtype)
        bag = torch.sum(att.unsqueeze(-1) * feat, dim=1)
        oz = self.kafa(bag)
        if self.uc_sinif:
            out = (self.sinif_baslik(oz), self.sira_baslik(oz))
        else:
            out = self.ikili_baslik(oz).squeeze(-1)
        if return_att:
            return out, att
        return out


@torch.no_grad()
def _tahmin_al(model: nn.Module, loader: DataLoader, device: torch.device,
               uc_sinif: bool, return_att: bool = False):
    model.eval()
    probs_all, atts_all = [], []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out, att = model(xb, return_att=True)
            if uc_sinif:
                p = birlesik_olasilik(out[0], out[1])
            else:
                p1 = torch.sigmoid(out).unsqueeze(-1)
                p = torch.cat([1.0 - p1, p1], dim=-1)
        probs_all.append(p.float().cpu().numpy())
        if return_att:
            atts_all.append(att.float().cpu().numpy())
    probs = np.concatenate(probs_all, axis=0)
    if return_att:
        return probs, np.concatenate(atts_all, axis=0)
    return probs


def model_egit_gorev(gorev: str, model_adi: str, use_transformer: bool,
                     cv_df: pd.DataFrame, test_df: pd.DataFrame, y_cv: np.ndarray, y_te: np.ndarray, n_sinif: int,
                     X_cv_ram: np.ndarray, X_te_ram: np.ndarray | None,
                     cikti_dizini: Path, epoch_sayisi: int = 24, batch_size: int = 12, lr: float = 8e-4,
                     tohum: int = 42) -> dict:
    ok_bayrak = cikti_dizini / f"_{gorev}_{model_adi}.ok"
    oof_yol = cikti_dizini / f"oof_kup_{gorev}_{model_adi}.npy"
    te_yol = cikti_dizini / f"test_kup_{gorev}_{model_adi}.npy"
    att_yol = cikti_dizini / f"att_kup_{gorev}_{model_adi}.npy"

    has_test = len(test_df) > 0
    uc_sinif = (n_sinif == 3)

    if ok_bayrak.exists() and oof_yol.exists():
        print(f"[ATLA] {gorev} / {model_adi} zaten tamamlanmis.", flush=True)
        p_oof = np.load(oof_yol)
        p_te = np.load(te_yol) if has_test and te_yol.exists() else None
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        p_oof = np.zeros((len(cv_df), n_sinif), dtype=np.float32)
        p_te = np.zeros((len(test_df), n_sinif), dtype=np.float32) if has_test else None
        att_te = np.zeros((len(test_df), N_KUP), dtype=np.float32) if has_test else None

        te_loader = None
        if has_test:
            te_ds = Kup3BVeriSeti(X_te_ram, y_te, egitim=False)
            te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        katlar = sorted(cv_df["val_kat"].unique())
        agirlik_dir = cikti_dizini / "agirliklar"
        agirlik_dir.mkdir(parents=True, exist_ok=True)

        for kat in katlar:
            t_kat = time.time()
            tohum_sabitle(tohum + int(kat) * 17)
            tr_m = (cv_df["val_kat"].values != kat)
            va_m = (cv_df["val_kat"].values == kat)
            kat_basligi_yaz(model_adi, gorev, int(kat), int(tr_m.sum()), int(va_m.sum()), len(test_df))

            tr_ds = Kup3BVeriSeti(X_cv_ram[tr_m], y_cv[tr_m], egitim=True)
            va_ds = Kup3BVeriSeti(X_cv_ram[va_m], y_cv[va_m], egitim=False)

            if uc_sinif:
                sampler = DengeliEpochOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
                tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
                kayip_fn = SiralamaDestekliKayip()
            else:
                sampler = DengeliIkiliOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
                tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
                kayip_fn = IkiliYumusakKayip()

            va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

            model = Cube3DMILModel(uc_sinif=uc_sinif, use_transformer=use_transformer).to(device)
            ema = ModelEMA(model, decay=0.992)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoch_sayisi, eta_min=lr * 0.05)
            scaler = _amp_scaler(device)

            en_iyi_skor = -1.0
            en_iyi_ep = 0
            sabir = 0
            sabir_limit = 7
            en_iyi_va_p = None
            en_iyi_te_p = None
            en_iyi_te_att = None
            en_iyi_va_d, en_iyi_te_d = {}, None

            for ep in range(1, epoch_sayisi + 1):
                t_ep = time.time()
                model.train()
                tr_loss_top, tr_n = 0.0, 0
                tr_probs, tr_ys = [], []

                for xb, yb in tr_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        out = model(xb)
                        if uc_sinif:
                            loss = kayip_fn(out[0], out[1], yb)
                            p = birlesik_olasilik(out[0].detach(), out[1].detach())
                        else:
                            loss = kayip_fn(out, yb.float())
                            p1 = torch.sigmoid(out.detach()).unsqueeze(-1)
                            p = torch.cat([1.0 - p1, p1], dim=-1)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                    ema.guncelle(model)

                    tr_loss_top += float(loss.item()) * len(yb)
                    tr_n += len(yb)
                    tr_probs.append(p.float().cpu().numpy())
                    tr_ys.append(yb.cpu().numpy())

                sched.step()
                tr_loss = tr_loss_top / max(tr_n, 1)
                tr_p = np.concatenate(tr_probs, axis=0)
                tr_y = np.concatenate(tr_ys, axis=0)

                va_p = _tahmin_al(ema.ema, va_loader, device, uc_sinif, return_att=False)
                if has_test:
                    te_p_ep, te_att_ep = _tahmin_al(ema.ema, te_loader, device, uc_sinif, return_att=True)
                else:
                    te_p_ep, te_att_ep = None, None

                va_loss = float(-np.mean(np.log(np.clip(va_p[np.arange(len(va_p)), y_cv[va_m]], 1e-6, 1.0))))
                te_loss = float(-np.mean(np.log(np.clip(te_p_ep[np.arange(len(te_p_ep)), y_te], 1e-6, 1.0)))) if has_test else None

                if uc_sinif:
                    m_tr = dengeli_metrik_hesapla(tr_y, tr_p)
                    m_va = dengeli_metrik_hesapla(y_cv[va_m], va_p)
                    m_te = dengeli_metrik_hesapla(y_te, te_p_ep) if has_test else None
                    skor = 0.5 * m_va["bf1"] + 0.5 * m_va["auc"]
                    tr_d = {"acc": m_tr["acc"], "f1": m_tr["f1"], "auc": m_tr["auc"], "bacc": m_tr["bacc"]}
                    va_d = {"acc": m_va["acc"], "bf1": m_va["bf1"], "f1": m_va["f1"], "auc": m_va["auc"], "bacc": m_va["bacc"]}
                    te_d = {"acc": m_te["acc"], "f1": m_te["f1"], "auc": m_te["auc"], "bacc": m_te["bacc"]} if m_te else None
                else:
                    m_tr = ikili_metrik_hesapla(tr_y, tr_p[:, 1], 0.5)
                    esik_va = val_esik_bul(y_cv[va_m], va_p[:, 1])
                    m_va = ikili_metrik_hesapla(y_cv[va_m], va_p[:, 1], esik_va)
                    m_te = ikili_metrik_hesapla(y_te, te_p_ep[:, 1], esik_va) if has_test else None
                    skor = m_va["auc"]
                    tr_d = {"acc": m_tr.get("acc"), "f1": m_tr["f1"], "auc": m_tr["auc"], "bacc": m_tr["bacc"]}
                    va_d = {"acc": m_va.get("acc"), "f1": m_va["f1"], "auc": m_va["auc"], "bacc": m_va["bacc"]}
                    te_d = {"acc": m_te.get("acc"), "f1": m_te["f1"], "auc": m_te["auc"], "bacc": m_te["bacc"]} if m_te else None

                iyilesti = skor > en_iyi_skor
                epoch_satiri_yaz(
                    ep, epoch_sayisi, tr_loss, tr_d, va_loss, va_d,
                    te_loss=te_loss, te_m=te_d, en_iyi=iyilesti, sure_sn=time.time() - t_ep, uc_sinif=uc_sinif,
                )

                if iyilesti:
                    en_iyi_skor, en_iyi_ep, sabir = skor, ep, 0
                    en_iyi_va_p, en_iyi_te_p, en_iyi_te_att = va_p, te_p_ep, te_att_ep
                    en_iyi_va_d, en_iyi_te_d = va_d, te_d
                    torch.save(ema.ema.state_dict(), agirlik_dir / f"{model_adi}_{gorev}_kat{kat}.pt")
                else:
                    sabir += 1
                    if sabir >= sabir_limit:
                        early_stop_yaz(ep, sabir_limit, en_iyi_ep, en_iyi_skor)
                        break

            p_oof[va_m] = en_iyi_va_p
            if has_test and en_iyi_te_p is not None:
                p_te += en_iyi_te_p / len(katlar)
                att_te += en_iyi_te_att / len(katlar)
            kat_ozeti_yaz(model_adi, gorev, int(kat), en_iyi_ep, en_iyi_va_d, en_iyi_te_d, sure_sn=time.time() - t_kat, uc_sinif=uc_sinif)

            del model, ema, opt, sched
            torch.cuda.empty_cache()
            gc.collect()

        np.save(oof_yol, p_oof)
        if has_test:
            np.save(te_yol, p_te)
            np.save(att_yol, att_te)
        ok_bayrak.write_text("ok", encoding="utf-8")

    satir = olasilik_satir_metrik(gorev, model_adi, y_cv, p_oof, y_te, p_te, n_sinif)
    te_str = f"Test F1={satir['test_f1']:.4f} AUC={satir['test_auc']:.4f}" if has_test else "Test=N/A"
    print(f"  >> [{gorev}] {model_adi:26s} | OOF F1={satir['oof_f1']:.4f} AUC={satir['oof_auc']:.4f} | {te_str}", flush=True)
    return satir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_T1_3T)
    ap.add_argument("--diffeo-dir", type=Path, default=VARSAYILAN_DIFFEO)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI)
    ap.add_argument("--t1-714", type=Path, default=VARSAYILAN_T1_714)
    ap.add_argument("--gm-714", type=Path, default=VARSAYILAN_GM_714)
    ap.add_argument("--t1-3t", type=Path, default=VARSAYILAN_T1_3T)
    ap.add_argument("--gm-3t", type=Path, default=VARSAYILAN_GM_3T)
    ap.add_argument("--epoch", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    tum = []
    for gorev in ["scn_cad", "smci_pmci", "uc_sinif"]:
        cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, args.bolme_dizini)
        t0 = time.time()
        print(f"\n[RAM] {gorev} hacimleri (64x72x64, float16) yukleniyor...", flush=True)
        X_cv_ram = ram_3ch_yukle(cv_df["Subject ID"].astype(str).tolist(), (64, 72, 64), args.t1_714, args.gm_714, args.t1_3t, args.gm_3t)
        X_te_ram = ram_3ch_yukle(test_df["Subject ID"].astype(str).tolist(), (64, 72, 64), args.t1_714, args.gm_714, args.t1_3t, args.gm_3t) if len(test_df) > 0 else None
        print(f"[RAM] {gorev} hazir: CV={X_cv_ram.shape}, Test={X_te_ram.shape if X_te_ram is not None else None} ({time.time()-t0:.1f}s)", flush=True)

        for model_adi, use_tr in [("Cube3D_GatedMIL", False), ("Cube3D_PatchTransformer", True)]:
            tum.append(
                model_egit_gorev(
                    gorev, model_adi, use_tr,
                    cv_df, test_df, y_cv, y_te, n_sinif, X_cv_ram, X_te_ram,
                    args.cikti_dizini, epoch_sayisi=args.epoch, batch_size=args.batch_size, tohum=args.tohum,
                )
            )
        del X_cv_ram, X_te_ram
        gc.collect()

    df_out = pd.DataFrame(tum)
    out_csv = args.cikti_dizini / "sonuc_3_3d_kup_mil.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[TAMAM] 3B Kup MIL/Transformer sonuclari kaydedildi: {out_csv}", flush=True)
    print(df_out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
