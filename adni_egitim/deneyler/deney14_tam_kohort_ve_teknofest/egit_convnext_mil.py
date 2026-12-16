# -*- coding: utf-8 -*-
r"""
egit_convnext_mil.py — Deney 14 (Yontem 2):
ConvNeXt-Tiny (ImageNet on-egitimli, 7x7 genis cekirdek — Teknofest Rapor 2'nin en iyi dis-dogrulama omurgasi)
2.5D Hipokampal + Triplanar Gated Attention MIL:
  - Girdi: 10 adet 160x160 3-kanalli [GM, CSF, T1_MNI] kesit
    (4 koronal hipokampal + 3 aksiyal + 3 sagittal), tek seferde RAM'e float16 yuklenir.
  - Gated Attention MIL + 128-boyutlu derin gomme vektorleri (oof_emb / test_emb) kaydi.
  - Gorevler: scn_cad, smci_pmci, uc_sinif (5-kat CV + Kilitli Test).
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
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

torch.set_num_threads(4)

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
    tohum_sabitle,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    DengeliIkiliOrnekleyici,
    IkiliYumusakKayip,
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.deneyler.deney13_ileri_yontemler.ortak_deney13 import (  # noqa: E402
    ADNI_ROOT,
    VARSAYILAN_GM_3T,
    VARSAYILAN_GM_714,
    VARSAYILAN_T1_3T,
    VARSAYILAN_T1_714,
    bolme_yukle,
    olasilik_satir_metrik,
    t1_gm_csf_yukle,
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

VARSAYILAN_BOLME_V2 = ADNI_ROOT / "cache_tam_v2"
VARSAYILAN_CIKTI_D14 = KOK / "adni_egitim" / "cikti" / "deney14_tam_kohort_ve_teknofest"

# 10 hipokampal / triplanar kesit (96 x 112 x 96 MNI hacimde)
COR_Y = [46, 51, 56, 61]   # 4 koronal hipokampal kesit
AX_Z = [34, 42, 50]        # 3 aksiyal kesit
SAG_X = [32, 48, 64]       # 3 sagittal kesit


def _hacimden_10_kesit_3ch(t1: np.ndarray, gm: np.ndarray, csf: np.ndarray, boyut: int = 160) -> np.ndarray:
    """(10, 3, 160, 160) float16 kesit yigini uretir."""
    v = np.stack(
        [
            np.clip(gm, 0.0, 1.0),
            np.clip(csf, 0.0, 1.0),
            np.clip((t1 + 2.5) / 5.0, 0.0, 1.0),
        ],
        axis=0,
    ).astype(np.float32)  # (3, 96, 112, 96)

    kesitler = []
    for y in COR_Y:
        kesitler.append(v[:, :, y, :])
    for z in AX_Z:
        kesitler.append(v[:, z, :, :])
    for x in SAG_X:
        kesitler.append(v[:, :, :, x])

    out = np.empty((10, 3, boyut, boyut), dtype=np.float16)
    for k, sl in enumerate(kesitler):
        t = torch.from_numpy(sl).unsqueeze(0)
        r = F.interpolate(t, size=(boyut, boyut), mode="bilinear", align_corners=False).squeeze(0)
        out[k] = r.numpy().astype(np.float16)
    return out


def ram_10kesit_yukle(sids: list[str], boyut: int = 160) -> np.ndarray:
    arr = np.empty((len(sids), 10, 3, boyut, boyut), dtype=np.float16)
    for i, sid in enumerate(sids):
        t1, gm, csf = t1_gm_csf_yukle(str(sid), VARSAYILAN_T1_714, VARSAYILAN_GM_714, VARSAYILAN_T1_3T, VARSAYILAN_GM_3T)
        arr[i] = _hacimden_10_kesit_3ch(t1, gm, csf, boyut=boyut)
    return arr


class Kesit10VeriSeti(Dataset):
    def __init__(self, X_ram: np.ndarray, y: np.ndarray, egitim: bool = False):
        self.X = X_ram
        self.y = np.asarray(y, dtype=np.int64)
        self.egitim = egitim

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        x = self.X[idx].astype(np.float32)  # (10, 3, 160, 160)
        if self.egitim:
            if np.random.rand() < 0.5:
                x = x[:, :, :, ::-1].copy()
            # Hafif 2D oteleme ve olcek
            dy = int(np.random.randint(-6, 7))
            dx = int(np.random.randint(-6, 7))
            if dy != 0:
                x = np.roll(x, dy, axis=2)
            if dx != 0:
                x = np.roll(x, dx, axis=3)
            scale = float(np.random.uniform(0.92, 1.08))
            x = np.clip(x * scale, 0.0, 1.0)
        return torch.from_numpy(x), torch.tensor(self.y[idx], dtype=torch.long)


class ConvNeXtTinyMIL(nn.Module):
    """ImageNet on-egitimli ConvNeXt-Tiny + Konumsal Gomme + Gated Attention MIL."""

    def __init__(self, uc_sinif: bool = False):
        super().__init__()
        self.uc_sinif = uc_sinif
        base = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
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

        # Teknofest Rapor 2 ilhamli 256 -> 128 BN+ReLU+Dropout kafa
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

    def forward(self, x: torch.Tensor, return_emb: bool = False):
        B, K, C, H, W = x.shape
        y = x.reshape(B * K, C, H, W)
        y = (y - self.img_mean) / self.img_std
        h = self.avgpool(self.features(y)).flatten(1)
        h = self.norm_bb(h)
        f = self.kesit_proj(h).view(B, K, -1) + self.konum_emb

        att = torch.softmax(self.att_w(self.att_V(f) * self.att_U(f)).squeeze(-1).float(), dim=1).to(f.dtype).unsqueeze(-1)
        bag = torch.sum(att * f, dim=1)
        oz = self.kafa(bag)
        if self.uc_sinif:
            out = (self.sinif_baslik(oz), self.sira_baslik(oz))
        else:
            out = self.ikili_baslik(oz).squeeze(-1)
        if return_emb:
            return out, oz
        return out


@torch.no_grad()
def _tahmin_ve_emb(model: nn.Module, loader: DataLoader, device: torch.device, uc_sinif: bool):
    model.eval()
    probs, embs = [], []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out, emb = model(xb, return_emb=True)
            if uc_sinif:
                p = birlesik_olasilik(out[0], out[1])
            else:
                p1 = torch.sigmoid(out).unsqueeze(-1)
                p = torch.cat([1.0 - p1, p1], dim=-1)
        probs.append(p.float().cpu().numpy())
        embs.append(emb.float().cpu().numpy())
    return np.concatenate(probs, axis=0), np.concatenate(embs, axis=0)


def gorev_egit(gorev: str, bolme_dizini: Path, cikti_dizini: Path,
               epoch_sayisi: int = 18, batch_size: int = 12, lr: float = 3e-4, tohum: int = 42) -> dict:
    model_adi = "ConvNeXtTiny_25D_MIL"
    ok_bayrak = cikti_dizini / f"_{gorev}_{model_adi}.ok"
    oof_yol = cikti_dizini / f"oof_convnext_{gorev}.npy"
    te_yol = cikti_dizini / f"test_convnext_{gorev}.npy"
    oof_emb_yol = cikti_dizini / f"oof_emb_convnext_{gorev}.npy"
    te_emb_yol = cikti_dizini / f"test_emb_convnext_{gorev}.npy"

    cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, bolme_dizini)
    has_test = len(test_df) > 0
    uc_sinif = (n_sinif == 3)

    if ok_bayrak.exists() and oof_yol.exists() and oof_emb_yol.exists():
        print(f"[ATLA] {gorev} / {model_adi} zaten tamamlanmis.", flush=True)
        p_oof = np.load(oof_yol)
        p_te = np.load(te_yol) if has_test and te_yol.exists() else None
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        p_oof = np.zeros((len(cv_df), n_sinif), dtype=np.float32)
        emb_oof = np.zeros((len(cv_df), 128), dtype=np.float32)
        p_te = np.zeros((len(test_df), n_sinif), dtype=np.float32) if has_test else None
        emb_te = np.zeros((len(test_df), 128), dtype=np.float32) if has_test else None

        t0_ram = time.time()
        print(f"\n[RAM-10Kesit] {gorev} (N_cv={len(cv_df)}, N_test={len(test_df)}) yukleniyor...", flush=True)
        X_cv_ram = ram_10kesit_yukle(cv_df["Subject ID"].astype(str).tolist(), boyut=160)
        X_te_ram = ram_10kesit_yukle(test_df["Subject ID"].astype(str).tolist(), boyut=160) if has_test else None
        print(f"[RAM-10Kesit] {gorev} hazir ({time.time()-t0_ram:.1f}s)", flush=True)

        te_loader = DataLoader(Kesit10VeriSeti(X_te_ram, y_te, egitim=False), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True) if has_test else None

        katlar = sorted(cv_df["val_kat"].unique())
        agirlik_dir = cikti_dizini / "agirliklar"
        agirlik_dir.mkdir(parents=True, exist_ok=True)

        for kat in katlar:
            t_kat = time.time()
            tohum_sabitle(tohum + int(kat) * 31)
            tr_m = (cv_df["val_kat"].values != kat)
            va_m = (cv_df["val_kat"].values == kat)
            kat_basligi_yaz(model_adi, gorev, int(kat), int(tr_m.sum()), int(va_m.sum()), len(test_df))

            tr_ds = Kesit10VeriSeti(X_cv_ram[tr_m], y_cv[tr_m], egitim=True)
            va_ds = Kesit10VeriSeti(X_cv_ram[va_m], y_cv[va_m], egitim=False)

            if uc_sinif:
                sampler = DengeliEpochOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
                kayip_fn = SiralamaDestekliKayip()
            else:
                sampler = DengeliIkiliOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
                kayip_fn = IkiliYumusakKayip()

            tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
            va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

            model = ConvNeXtTinyMIL(uc_sinif=uc_sinif).to(device)
            ema = ModelEMA(model, decay=0.95)

            bb_p, head_p = [], []
            for n, p in model.named_parameters():
                (bb_p if n.startswith("features.") else head_p).append(p)
            opt = torch.optim.AdamW([{"params": bb_p, "lr": lr * 0.2}, {"params": head_p, "lr": lr}], weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoch_sayisi, eta_min=lr * 0.02)
            scaler = _amp_scaler(device)

            en_iyi_skor, en_iyi_ep, sabir, sabir_limit = -1.0, 0, 0, 5
            en_va_p = en_va_e = en_te_p = en_te_e = None
            en_va_d, en_te_d = {}, None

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

                va_p, va_e = _tahmin_ve_emb(ema.ema, va_loader, device, uc_sinif)
                if has_test:
                    te_p_ep, te_e_ep = _tahmin_ve_emb(ema.ema, te_loader, device, uc_sinif)
                else:
                    te_p_ep, te_e_ep = None, None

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
                    tr_d = {"acc": m_tr["acc"], "f1": m_tr["f1"], "auc": m_tr["auc"], "bacc": m_tr["bacc"]}
                    va_d = {"acc": m_va["acc"], "f1": m_va["f1"], "auc": m_va["auc"], "bacc": m_va["bacc"]}
                    te_d = {"acc": m_te["acc"], "f1": m_te["f1"], "auc": m_te["auc"], "bacc": m_te["bacc"]} if m_te else None

                iyilesti = skor > en_iyi_skor
                epoch_satiri_yaz(
                    ep, epoch_sayisi, tr_loss, tr_d, va_loss, va_d,
                    te_loss=te_loss, te_m=te_d, en_iyi=iyilesti, sure_sn=time.time() - t_ep, uc_sinif=uc_sinif,
                )

                if iyilesti:
                    en_iyi_skor, en_iyi_ep, sabir = skor, ep, 0
                    en_va_p, en_va_e, en_te_p, en_te_e = va_p, va_e, te_p_ep, te_e_ep
                    en_va_d, en_te_d = va_d, te_d
                    torch.save(ema.ema.state_dict(), agirlik_dir / f"{model_adi}_{gorev}_kat{kat}.pt")
                else:
                    sabir += 1
                    if sabir >= sabir_limit:
                        early_stop_yaz(ep, sabir_limit, en_iyi_ep, en_iyi_skor)
                        break

            p_oof[va_m] = en_va_p
            emb_oof[va_m] = en_va_e
            if has_test and en_te_p is not None:
                p_te += en_te_p / len(katlar)
                emb_te += en_te_e / len(katlar)
            kat_ozeti_yaz(model_adi, gorev, int(kat), en_iyi_ep, en_va_d, en_te_d, sure_sn=time.time() - t_kat, uc_sinif=uc_sinif)

            del model, ema, opt, sched
            torch.cuda.empty_cache()
            gc.collect()

        del X_cv_ram, X_te_ram
        gc.collect()
        np.save(oof_yol, p_oof)
        np.save(oof_emb_yol, emb_oof)
        if has_test:
            np.save(te_yol, p_te)
            np.save(te_emb_yol, emb_te)
        ok_bayrak.write_text("ok", encoding="utf-8")

    satir = olasilik_satir_metrik(gorev, model_adi, y_cv, p_oof, y_te, p_te, n_sinif)
    te_str = f"Test F1={satir['test_f1']:.4f} AUC={satir['test_auc']:.4f}" if has_test else "Test=N/A"
    print(f"  >> [{gorev}] {model_adi:26s} | OOF F1={satir['oof_f1']:.4f} AUC={satir['oof_auc']:.4f} | {te_str}", flush=True)
    return satir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME_V2)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI_D14)
    ap.add_argument("--epoch", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    tum = []
    for gorev in ["scn_cad", "smci_pmci", "uc_sinif"]:
        tum.append(gorev_egit(gorev, args.bolme_dizini, args.cikti_dizini, args.epoch, args.batch_size, tohum=args.tohum))

    df_out = pd.DataFrame(tum)
    out_csv = args.cikti_dizini / "sonuc_2_convnext_mil.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[TAMAM] ConvNeXt-Tiny 2.5D MIL sonuclari kaydedildi: {out_csv}", flush=True)
    print(df_out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
