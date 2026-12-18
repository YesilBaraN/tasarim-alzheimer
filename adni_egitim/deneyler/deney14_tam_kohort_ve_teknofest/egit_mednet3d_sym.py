# -*- coding: utf-8 -*-
r"""
egit_mednet3d_sym.py — Deney 14 (Yontem 1):
MedicalNet3D-ResNet18 + 4. Kanal Sol-Sag Yarimkure Asimetrisi (3D-SymNet fikri):
  - Girdi: (4, 64, 72, 64) float16 RAM onbellegi:
      ch0 = GM (Afin MNI v4 + GMM-MRF)
      ch1 = CSF
      ch2 = T1_MNI
      ch3 = GM - flip_LR(GM)  (MNI orta hat boyunca sol-sag asimetri fark haritasi!)
  - Egitimde sag-sol cevirme (flip_LR) yapildiginda ch3 isareti (-ch3) tutarli terslenir.
  - Her gorevde hem OOF/Test olasiliklarini hem de 128-boyutlu derin gomme vektorlerini
    (oof_emb / test_emb) kaydeder -> Yontem 3 (mRMR + CatBoost + K4 AT(N)) icin girdi!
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
from adni_egitim.deneyler.deney13_ileri_yontemler.egit_medicalnet3d import (  # noqa: E402
    MedicalNetResNet18,
    medicalnet_indir,
)
from adni_egitim.deneyler.deney13_ileri_yontemler.ortak_deney13 import (  # noqa: E402
    ADNI_ROOT,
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

VARSAYILAN_BOLME_V2 = ADNI_ROOT / "cache_tam_v2"
VARSAYILAN_CIKTI_D14 = KOK / "adni_egitim" / "cikti" / "deney14_tam_kohort_ve_teknofest"


class MedicalNet3DSym(MedicalNetResNet18):
    """4-kanalli MedicalNet3D-ResNet18: return_emb=True ile 128-boyutlu gomme dondurur."""

    def __init__(self, uc_sinif: bool = False, pretrained_path: Path | None = None):
        super().__init__(in_ch=4, uc_sinif=uc_sinif, pretrained_path=pretrained_path)

    def forward(self, x: torch.Tensor, return_emb: bool = False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        avg_p = F.adaptive_avg_pool3d(x, 1).flatten(1)
        max_p = F.adaptive_max_pool3d(x, 1).flatten(1)
        oz = self.kafa(torch.cat([avg_p, max_p], dim=1))
        if self.uc_sinif:
            out = (self.sinif_baslik(oz), self.sira_baslik(oz))
        else:
            out = self.ikili_baslik(oz).squeeze(-1)
        if return_emb:
            return out, oz
        return out


class Sym4ChVeriSeti(Dataset):
    """3-kanalli RAM hacminden anlik 4. kanal (GM - flip_LR(GM)) uretir."""

    def __init__(self, X_3ch: np.ndarray, y: np.ndarray, egitim: bool = False):
        self.X = X_3ch
        self.y = np.asarray(y, dtype=np.int64)
        self.egitim = egitim

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        vol3 = self.X[idx].astype(np.float32)  # (3, D, H, W)
        # 4. kanal: Sol-Sag yarimkure GM asimetri haritasi (W ekseni sol-sag)
        asym = vol3[0] - vol3[0, :, :, ::-1]
        vol4 = np.concatenate([vol3, asym[None, ...]], axis=0)  # (4, D, H, W)

        if self.egitim:
            if np.random.rand() < 0.5:
                vol4 = vol4[:, :, :, ::-1].copy()
                # Flip edildiginde (sol-sag) farki isaret degistirir; isareti koruyarak tutarli tut
                vol4[3] = -vol4[3]
            for ax in (1, 2, 3):
                sh = int(np.random.randint(-3, 4))
                if sh != 0:
                    vol4 = np.roll(vol4, sh, axis=ax)
            scale = float(np.random.uniform(0.92, 1.08))
            vol4[0] *= scale
            vol4[2] *= scale
            vol4[3] *= scale

        return torch.from_numpy(vol4), torch.tensor(self.y[idx], dtype=torch.long)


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


def gorev_egit(gorev: str, bolme_dizini: Path, cikti_dizini: Path, pretrained_path: Path,
               epoch_sayisi: int = 20, batch_size: int = 12, lr: float = 5e-4, tohum: int = 42) -> dict:
    model_adi = "MedicalNet3D_Sym4Ch"
    ok_bayrak = cikti_dizini / f"_{gorev}_{model_adi}.ok"
    oof_yol = cikti_dizini / f"oof_mednet_sym_{gorev}.npy"
    te_yol = cikti_dizini / f"test_mednet_sym_{gorev}.npy"
    oof_emb_yol = cikti_dizini / f"oof_emb_mednet_sym_{gorev}.npy"
    te_emb_yol = cikti_dizini / f"test_emb_mednet_sym_{gorev}.npy"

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
        print(f"\n[RAM] {gorev} (N_cv={len(cv_df)}, N_test={len(test_df)}) yukleniyor...", flush=True)
        X_cv_ram = ram_3ch_yukle(cv_df["Subject ID"].astype(str).tolist(), (64, 72, 64), VARSAYILAN_T1_714, VARSAYILAN_GM_714, VARSAYILAN_T1_3T, VARSAYILAN_GM_3T)
        X_te_ram = ram_3ch_yukle(test_df["Subject ID"].astype(str).tolist(), (64, 72, 64), VARSAYILAN_T1_714, VARSAYILAN_GM_714, VARSAYILAN_T1_3T, VARSAYILAN_GM_3T) if has_test else None
        print(f"[RAM] {gorev} hazir ({time.time()-t0_ram:.1f}s)", flush=True)

        te_loader = DataLoader(Sym4ChVeriSeti(X_te_ram, y_te, egitim=False), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True) if has_test else None

        katlar = sorted(cv_df["val_kat"].unique())
        agirlik_dir = cikti_dizini / "agirliklar"
        agirlik_dir.mkdir(parents=True, exist_ok=True)

        for kat in katlar:
            t_kat = time.time()
            tohum_sabitle(tohum + int(kat) * 29)
            tr_m = (cv_df["val_kat"].values != kat)
            va_m = (cv_df["val_kat"].values == kat)
            kat_basligi_yaz(model_adi, gorev, int(kat), int(tr_m.sum()), int(va_m.sum()), len(test_df))

            tr_ds = Sym4ChVeriSeti(X_cv_ram[tr_m], y_cv[tr_m], egitim=True)
            va_ds = Sym4ChVeriSeti(X_cv_ram[va_m], y_cv[va_m], egitim=False)

            if uc_sinif:
                sampler = DengeliEpochOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
                kayip_fn = SiralamaDestekliKayip()
            else:
                sampler = DengeliIkiliOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
                kayip_fn = IkiliYumusakKayip()

            tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
            va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

            model = MedicalNet3DSym(uc_sinif=uc_sinif, pretrained_path=pretrained_path).to(device)
            ema = ModelEMA(model, decay=0.95)

            head_p, bb_p = [], []
            for n, p in model.named_parameters():
                (head_p if any(k in n for k in ("kafa", "baslik")) else bb_p).append(p)
            opt = torch.optim.AdamW([{"params": bb_p, "lr": lr * 0.25}, {"params": head_p, "lr": lr}], weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoch_sayisi, eta_min=lr * 0.02)
            scaler = _amp_scaler(device)

            en_iyi_skor, en_iyi_ep, sabir, sabir_limit = -1.0, 0, 0, 6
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
    ap.add_argument("--pretrained-yol", type=Path, default=VARSAYILAN_PRETRAINED / "resnet_18_23dataset.pth")
    ap.add_argument("--epoch", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    pt_yol = medicalnet_indir(args.pretrained_yol)

    tum = []
    for gorev in ["scn_cad", "smci_pmci", "uc_sinif"]:
        tum.append(gorev_egit(gorev, args.bolme_dizini, args.cikti_dizini, pt_yol, args.epoch, args.batch_size, tohum=args.tohum))

    df_out = pd.DataFrame(tum)
    out_csv = args.cikti_dizini / "sonuc_1_mednet3d_sym4ch.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[TAMAM] MedicalNet3D-Sym4Ch sonuclari kaydedildi: {out_csv}", flush=True)
    print(df_out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
