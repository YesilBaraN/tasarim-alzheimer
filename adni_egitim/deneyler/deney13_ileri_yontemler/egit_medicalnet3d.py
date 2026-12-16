# -*- coding: utf-8 -*-
r"""
egit_medicalnet3d.py — Deney 13 (Bolum 4):
3B Tibbi On-Egitimli Omurga (Tencent MedicalNet ResNet3D-18, 23 tibbi MR/BT veri setinde on-egitimli):
  - Agirlik: c:\Users\ahmet\Desktop\ADNI_Dataset\pretrained\resnet_18_23dataset.pth (git disinda)
  - Girdi: (3, 96, 112, 96) = [Diffeo Mod_GM, CSF, log_Jacobian]
  - 1-kanalli MedicalNet conv1 agirligi 3 kanala ortalamali aktarilir (pretraining korunur).
  - Diferansiyel ogrenme orani (omurga: lr/5, baslik: lr) + EMA + CosineAnnealingLR + ortak_log.py.
  - Gorevler: scn_cad, smci_pmci, uc_sinif (5-kat CV + Kilitli Test).
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import urllib.request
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
    VARSAYILAN_PRETRAINED,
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

MEDICALNET_URL = "https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet18/resolve/main/resnet_18_23dataset.pth"


def medicalnet_indir(hedef: Path) -> Path:
    hedef.parent.mkdir(parents=True, exist_ok=True)
    if hedef.exists() and hedef.stat().st_size > 100_000_000:
        return hedef
    print(f"[MedicalNet] Indiriliyor -> {hedef}", flush=True)
    urllib.request.urlretrieve(MEDICALNET_URL, str(hedef))
    print(f"[MedicalNet] Indirildi ({hedef.stat().st_size / 1e6:.1f} MB)", flush=True)
    return hedef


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


class MedicalNetResNet18(nn.Module):
    """Tencent MedicalNet ResNet-18 3D (layer3 dilation=2, layer4 dilation=4; shortcut_type='A' veya conv)."""

    def __init__(self, in_ch: int = 3, uc_sinif: bool = False, pretrained_path: Path | None = None):
        super().__init__()
        self.inplanes = 64
        self.uc_sinif = uc_sinif
        self.conv1 = nn.Conv3d(in_ch, 64, kernel_size=7, stride=(2, 2, 2), padding=(3, 3, 3), bias=False)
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

        if pretrained_path is not None and pretrained_path.exists():
            self._medicalnet_yukle(pretrained_path, in_ch)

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

    def _medicalnet_yukle(self, yol: Path, in_ch: int) -> None:
        ckpt = torch.load(str(yol), map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        temiz = {}
        for k, v in sd.items():
            nk = k[7:] if k.startswith("module.") else k
            if nk == "conv1.weight" and v.shape[1] == 1 and in_ch != 1:
                v = v.repeat(1, in_ch, 1, 1, 1) / float(in_ch)
            temiz[nk] = v
        eksik, fazla = self.load_state_dict(temiz, strict=False)
        yuklenen = len(temiz) - len(fazla)
        print(f"  [MedicalNet] Yuklenen tensor={yuklenen}, eksik={len(eksik)} (beklenen: downsample/kafa)", flush=True)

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


class Hacim3BVeriSeti(Dataset):
    """RAM'deki float16 (N, 3, 64, 72, 64) [GM, CSF, T1_MNI] 3B hacmi."""

    def __init__(self, X_ram: np.ndarray, y: np.ndarray, egitim: bool = False):
        self.X = X_ram
        self.y = np.asarray(y, dtype=np.int64)
        self.egitim = egitim

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        vol = self.X[idx].astype(np.float32)
        if self.egitim:
            if np.random.rand() < 0.5:
                vol = vol[:, :, :, ::-1].copy()
            for ax in (1, 2, 3):
                sh = int(np.random.randint(-3, 4))
                if sh != 0:
                    vol = np.roll(vol, sh, axis=ax)
            scale = float(np.random.uniform(0.92, 1.08))
            vol[0] *= scale
            vol[2] *= scale
        return torch.from_numpy(vol), torch.tensor(self.y[idx], dtype=torch.long)


@torch.no_grad()
def _tahmin_al(model: nn.Module, loader: DataLoader, device: torch.device, uc_sinif: bool) -> np.ndarray:
    model.eval()
    probs = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(xb)
            if uc_sinif:
                p = birlesik_olasilik(out[0], out[1])
            else:
                p1 = torch.sigmoid(out).unsqueeze(-1)
                p = torch.cat([1.0 - p1, p1], dim=-1)
        probs.append(p.float().cpu().numpy())
    return np.concatenate(probs, axis=0)


def gorev_egit(gorev: str, bolme_dizini: Path, diffeo_dir: Path, cikti_dizini: Path,
               pretrained_path: Path, t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path,
               epoch_sayisi: int = 22, batch_size: int = 6, lr: float = 5e-4, tohum: int = 42) -> dict:
    model_adi = "MedicalNet3D_ResNet18"
    ok_bayrak = cikti_dizini / f"_{gorev}_{model_adi}.ok"
    oof_yol = cikti_dizini / f"oof_mednet_{gorev}.npy"
    te_yol = cikti_dizini / f"test_mednet_{gorev}.npy"

    cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, bolme_dizini)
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

        t0_ram = time.time()
        print(f"\n[RAM] {gorev} hacimleri (64x72x64, float16) yukleniyor...", flush=True)
        X_cv_ram = ram_3ch_yukle(cv_df["Subject ID"].astype(str).tolist(), (64, 72, 64), t1_714, gm_714, t1_3t, gm_3t)
        X_te_ram = ram_3ch_yukle(test_df["Subject ID"].astype(str).tolist(), (64, 72, 64), t1_714, gm_714, t1_3t, gm_3t) if has_test else None
        print(f"[RAM] {gorev} hazir ({time.time()-t0_ram:.1f}s)", flush=True)

        te_loader = None
        if has_test:
            te_ds = Hacim3BVeriSeti(X_te_ram, y_te, egitim=False)
            te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        katlar = sorted(cv_df["val_kat"].unique())
        agirlik_dir = cikti_dizini / "agirliklar"
        agirlik_dir.mkdir(parents=True, exist_ok=True)

        for kat in katlar:
            t_kat = time.time()
            tohum_sabitle(tohum + int(kat) * 23)
            tr_m = (cv_df["val_kat"].values != kat)
            va_m = (cv_df["val_kat"].values == kat)
            kat_basligi_yaz(model_adi, gorev, int(kat), int(tr_m.sum()), int(va_m.sum()), len(test_df))

            tr_ds = Hacim3BVeriSeti(X_cv_ram[tr_m], y_cv[tr_m], egitim=True)
            va_ds = Hacim3BVeriSeti(X_cv_ram[va_m], y_cv[va_m], egitim=False)

            if uc_sinif:
                sampler = DengeliEpochOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
                tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
                kayip_fn = SiralamaDestekliKayip()
            else:
                sampler = DengeliIkiliOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
                tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
                kayip_fn = IkiliYumusakKayip()

            va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

            model = MedicalNetResNet18(in_ch=3, uc_sinif=uc_sinif, pretrained_path=pretrained_path).to(device)
            ema = ModelEMA(model, decay=0.95)

            head_params, bb_params = [], []
            for n, p in model.named_parameters():
                if any(k in n for k in ("kafa", "baslik")):
                    head_params.append(p)
                else:
                    bb_params.append(p)
            opt = torch.optim.AdamW(
                [{"params": bb_params, "lr": lr * 0.25}, {"params": head_params, "lr": lr}],
                weight_decay=2e-2,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoch_sayisi, eta_min=lr * 0.02)
            scaler = _amp_scaler(device)

            en_iyi_skor, en_iyi_ep, sabir, sabir_limit = -1.0, 0, 0, 6
            en_iyi_va_p, en_iyi_te_p = None, None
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

                va_p = _tahmin_al(ema.ema, va_loader, device, uc_sinif)
                te_p_ep = _tahmin_al(ema.ema, te_loader, device, uc_sinif) if has_test else None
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
                    en_iyi_va_p, en_iyi_te_p = va_p, te_p_ep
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
            kat_ozeti_yaz(model_adi, gorev, int(kat), en_iyi_ep, en_iyi_va_d, en_iyi_te_d, sure_sn=time.time() - t_kat, uc_sinif=uc_sinif)

            del model, ema, opt, sched
            torch.cuda.empty_cache()
            gc.collect()

        np.save(oof_yol, p_oof)
        if has_test:
            np.save(te_yol, p_te)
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
    ap.add_argument("--pretrained-yol", type=Path, default=VARSAYILAN_PRETRAINED / "resnet_18_23dataset.pth")
    ap.add_argument("--t1-714", type=Path, default=VARSAYILAN_T1_714)
    ap.add_argument("--gm-714", type=Path, default=VARSAYILAN_GM_714)
    ap.add_argument("--t1-3t", type=Path, default=VARSAYILAN_T1_3T)
    ap.add_argument("--gm-3t", type=Path, default=VARSAYILAN_GM_3T)
    ap.add_argument("--epoch", type=int, default=22)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    pt_yol = medicalnet_indir(args.pretrained_yol)

    tum = []
    for gorev in ["scn_cad", "smci_pmci", "uc_sinif"]:
        tum.append(
            gorev_egit(
                gorev, args.bolme_dizini, args.diffeo_dir, args.cikti_dizini, pt_yol,
                args.t1_714, args.gm_714, args.t1_3t, args.gm_3t,
                epoch_sayisi=args.epoch, batch_size=args.batch_size, tohum=args.tohum,
            )
        )

    df_out = pd.DataFrame(tum)
    out_csv = args.cikti_dizini / "sonuc_4_medicalnet3d.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[TAMAM] MedicalNet3D sonuclari kaydedildi: {out_csv}", flush=True)
    print(df_out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
