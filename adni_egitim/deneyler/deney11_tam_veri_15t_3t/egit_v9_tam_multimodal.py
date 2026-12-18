# -*- coding: utf-8 -*-
"""
egit_v9_tam_multimodal.py — Deney 11 (Bolum B):
1.5T + 3.0T birlesik tam veri (N>=2162) uzerinde:
  - Yalniz-MR sinyalleri + 36 ROI_res (is_3T kovaryatli) + ADNIMERGE2
  - 4-Katmanli Seffaf Ablasyon (K0..K3 & Yalniz Klinik) — sMCI/pMCI ve CN/MCI/AD
  - E2E 3-Kanalli [GM_res, CSF_res, T1] + ADNIMERGE2 FiLM CNN (ortak_log.py ile)
  - 1.5T vs 3.0T alt-grup kirilimi & Deney 8/9 (N=714) vs Deney 11 (N>=2162) olcekleme kiyasi
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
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
    ETIKET_HARITASI as ETIKET_3SINIF,
    _amp_scaler,
    dengeli_metrik_hesapla,
    oof_carpan_ara_bf1,
    tohum_sabitle,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    DengeliIkiliOrnekleyici,
    IkiliYumusakKayip,
    _git_commit_al,
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.deneyler.deney7_adnimerge_multimodal_v5.adnimerge_hazirla import (  # noqa: E402
    KATMAN1_KOLONLAR,
    KATMAN2_KOLONLAR,
    TUM_KLINIK_KOLONLAR,
)
from adni_egitim.deneyler.deney7_adnimerge_multimodal_v5.egit_v6_multimodal import (  # noqa: E402
    _guvenli_logit,
    _kat_tablo_egit_degerlendir,
)
from adni_egitim.deneyler.deney8_gm_kovaryat_v6.egit_v7_gm_kovaryat import _tta_flip  # noqa: E402
from adni_egitim.deneyler.deney9_gm_multimodal_v7.egit_v8_gm_multimodal import (  # noqa: E402
    DokuArtikMultimodalMIL,
    _eval_mm,
    _tab_flip_roi36_ve_klinik,
)
from adni_egitim.deneyler.deney11_tam_veri_15t_3t.egit_v9_tam_yalniz_mr import (  # noqa: E402
    KovaryatArtikModeliV2,
    _mil_10kesit_topla,
    _mil_fit_km_v2,
    _topla,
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

ADNI_ROOT = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset")
VARSAYILAN_T1_714 = ADNI_ROOT / "cache_714_mni_v4"
VARSAYILAN_GM_714 = ADNI_ROOT / "cache_714_gm_v6"
VARSAYILAN_T1_3T = ADNI_ROOT / "cache_3t_mni_v4"
VARSAYILAN_GM_3T = ADNI_ROOT / "cache_3t_gm_v6"
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney11_tam_veri_15t_3t"


class HafifMMVeriSeti(Dataset):
    def __init__(self, x10: torch.Tensor, y: np.ndarray, tab_ham: np.ndarray, imputer: SimpleImputer, scaler: StandardScaler, egitim: bool = False, tohum: int = 2026):
        self.x10 = x10
        self.y = y.astype(np.int64)
        self.tab_ham = tab_ham.astype(np.float32)
        self.imputer = imputer
        self.scaler = scaler
        self.egitim = egitim
        self.tohum = tohum
        self._rng = None

    def _rng_al(self):
        if self._rng is None:
            self._rng = np.random.default_rng((torch.initial_seed() + self.tohum) % 2**32)
        return self._rng

    def __len__(self) -> int:
        return len(self.y)

    def etiketler(self) -> np.ndarray:
        return self.y

    def __getitem__(self, idx: int):
        x = self.x10[idx].float()
        t_ham = self.tab_ham[idx].copy()
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.5:
                x = torch.flip(x, dims=[-1]).clone()
                x[[7, 8, 9]] = x[[9, 8, 7]]
                t_ham = _tab_flip_roi36_ve_klinik(t_ham)
            if rng.random() < 0.4:
                x = x + torch.randn_like(x) * 0.03

        t_ol = self.scaler.transform(self.imputer.transform(t_ham[None, :]))[0].astype(np.float32)
        t_fl = self.scaler.transform(self.imputer.transform(_tab_flip_roi36_ve_klinik(t_ham)[None, :]))[0].astype(np.float32)
        if self.egitim and self._rng_al().random() < 0.75:
            t_ol = t_ol + self._rng_al().normal(0.0, 0.06, size=t_ol.shape).astype(np.float32)
        return x, torch.from_numpy(t_ol), torch.from_numpy(t_fl), int(self.y[idx])


def _roi36_kat_ici_cikar(cv_df: pd.DataFrame, te_df: pd.DataFrame, cn_ref_df: pd.DataFrame | None, t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path) -> tuple[np.ndarray, np.ndarray]:
    roi_cv = np.zeros((len(cv_df), 36), dtype=np.float32)
    te_list = []
    _, te_r, te_t = _topla(te_df, t1_714, gm_714, t1_3t, gm_3t)
    for kat in range(5):
        tr_idx = (cv_df["val_kat"] != kat).to_numpy()
        va_idx = (cv_df["val_kat"] == kat).to_numpy()
        tr_df = cv_df.loc[tr_idx].reset_index(drop=True)
        va_df = cv_df.loc[va_idx].reset_index(drop=True)
        _, va_r, va_t = _topla(va_df, t1_714, gm_714, t1_3t, gm_3t)
        if cn_ref_df is not None:
            _, cn_r, cn_t = _topla(cn_ref_df, t1_714, gm_714, t1_3t, gm_3t)
            cn_fit = cn_ref_df
        else:
            _, tr_r, tr_t = _topla(tr_df, t1_714, gm_714, t1_3t, gm_3t)
            cm = tr_df["label"].isin(["CN", "sCN"]).to_numpy()
            cn_r, cn_t = tr_r[cm], tr_t[cm]
            cn_fit = tr_df.loc[cm].reset_index(drop=True)
        km = KovaryatArtikModeliV2(lam=2.0)
        km.fit(cn_r, cn_fit, cn_t)
        roi_cv[va_idx] = km.transform(va_r, va_df, va_t)
        te_list.append(km.transform(te_r, te_df, te_t))
    return roi_cv, np.mean(te_list, axis=0)


def _e2e_mm_egit_tam(
    gorev_adi: str, cv_df: pd.DataFrame, te_df: pd.DataFrame,
    y_cv: np.ndarray, y_te: np.ndarray,
    roi_cv: np.ndarray, roi_te: np.ndarray,
    klinik_df: pd.DataFrame, klinik_kolonlar: list[str],
    t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path,
    cikti_kok: Path, cihaz: torch.device, uc_sinif: bool,
    cn_ref_df: pd.DataFrame | None, ckpt_prefix: str,
    epoch: int = 20, isinma: int = 3, sabir: int = 6, batch: int = 12, lr: float = 1.5e-4, tohum: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    k_cv = cv_df[["Subject ID"]].merge(klinik_df[["Subject ID"] + klinik_kolonlar], on="Subject ID", how="left")[klinik_kolonlar].to_numpy(dtype=np.float32)
    k_te = te_df[["Subject ID"]].merge(klinik_df[["Subject ID"] + klinik_kolonlar], on="Subject ID", how="left")[klinik_kolonlar].to_numpy(dtype=np.float32)
    tab_cv = np.hstack([roi_cv, k_cv]).astype(np.float32)
    tab_te = np.hstack([roi_te, k_te]).astype(np.float32)
    tab_boyut = tab_cv.shape[1]

    oof_l, te_l = [], []
    for kat in range(5):
        tohum_sabitle(tohum + kat)
        tr_idx = (cv_df["val_kat"] != kat).to_numpy()
        va_idx = (cv_df["val_kat"] == kat).to_numpy()
        tr_df = cv_df.loc[tr_idx].reset_index(drop=True)
        va_df = cv_df.loc[va_idx].reset_index(drop=True)
        y_tr, y_va = y_cv[tr_idx], y_cv[va_idx]

        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        sc.fit(imp.fit_transform(tab_cv[tr_idx]))

        cn_k = cn_ref_df if cn_ref_df is not None else tr_df[tr_df["label"].isin(["CN", "sCN"])].reset_index(drop=True)
        kmg, kmc, st = _mil_fit_km_v2(cn_k, t1_714, gm_714, t1_3t, gm_3t)
        x_tr = _mil_10kesit_topla(tr_df, kmg, kmc, st, t1_714, gm_714, t1_3t, gm_3t)
        x_va = _mil_10kesit_topla(va_df, kmg, kmc, st, t1_714, gm_714, t1_3t, gm_3t)
        x_te = _mil_10kesit_topla(te_df, kmg, kmc, st, t1_714, gm_714, t1_3t, gm_3t)

        tr_ds = HafifMMVeriSeti(x_tr, y_tr, tab_cv[tr_idx], imp, sc, True, tohum + kat)
        va_ds = HafifMMVeriSeti(x_va, y_va, tab_cv[va_idx], imp, sc, False, tohum + kat)
        te_ds = HafifMMVeriSeti(x_te, y_te, tab_te, imp, sc, False, tohum + kat)

        smp = DengeliEpochOrnekleyici(y_tr, tohum=tohum + kat) if uc_sinif else DengeliIkiliOrnekleyici(y_tr, tohum=tohum + kat)
        tr_dl = DataLoader(tr_ds, batch_size=batch, sampler=smp, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=True)
        va_dl = DataLoader(va_ds, batch_size=batch * 2, shuffle=False, num_workers=0)
        te_dl = DataLoader(te_ds, batch_size=batch * 2, shuffle=False, num_workers=0)

        model = DokuArtikMultimodalMIL(tab_boyut=tab_boyut, uc_sinif=uc_sinif, on_egitimli=True).to(cihaz)
        model.govde_ac("donuk" if isinma > 0 else "son_blok")
        kriter = SiralamaDestekliKayip() if uc_sinif else IkiliYumusakKayip(eps=0.05)
        opt = torch.optim.AdamW(model.parametre_gruplari(lr), weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch, 1))
        amp = _amp_scaler(cihaz)
        ema = None

        en_iyi, en_iyi_ep, sayac = -1e9, 1, 0
        en_iyi_va_m, en_iyi_te_m = {}, None
        ckpt_yol = cikti_kok / "agirliklar" / f"{ckpt_prefix}_kat{kat}.pth"
        ok_flag = ckpt_yol.with_suffix(".ok")
        if ckpt_yol.exists() and ok_flag.exists():
            model.load_state_dict(torch.load(ckpt_yol, map_location=cihaz, weights_only=False)["model"])
            _, _, va_p = _eval_mm(model, va_dl, cihaz, uc_sinif, kriter=None, tta=True)
            _, _, te_p = _eval_mm(model, te_dl, cihaz, uc_sinif, kriter=None, tta=True)
            if uc_sinif:
                wk = oof_carpan_ara_bf1(y_va, va_p)
                te_p = te_p * wk[None, :]; te_p /= te_p.sum(axis=1, keepdims=True)
            oof_l.append((va_idx, va_p))
            te_l.append(te_p)
            print(f"  [RESUME] {gorev_adi} kat {kat} mevcut -> TTA degerlendirildi.", flush=True)
            del x_tr, x_va, x_te; gc.collect(); torch.cuda.empty_cache()
            continue

        kat_basligi_yaz("E2E_GM_3chMIL_FiLM", gorev_adi, kat, len(tr_ds), len(va_ds), len(te_ds))
        t_kat = time.time()

        for ep in range(1, epoch + 1):
            ep_bas = time.time()
            if isinma > 0 and ep == isinma + 1:
                model.govde_ac("son_blok")
                opt = torch.optim.AdamW(model.parametre_gruplari(lr * 0.5), weight_decay=2e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch - isinma, 1))
                ema = ModelEMA(model, decay=0.990)

            model.train()
            tr_top, tr_n, tr_ys, tr_ps = 0.0, 0, [], []
            for x, tab, _, y in tr_dl:
                x, tab, y = x.to(cihaz, non_blocking=True), tab.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                    out = model(x, tab)
                    loss = kriter(out[0], out[1], y) if uc_sinif else kriter(out, y)
                amp.scale(loss).backward()
                amp.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                amp.step(opt)
                amp.update()
                if ema is not None:
                    ema.guncelle(model)
                tr_top += float(loss.item()) * x.size(0)
                tr_n += x.size(0)
                tr_ys.append(y.detach().cpu().numpy())
                tr_ps.append(birlesik_olasilik(out[0].detach(), out[1].detach()).cpu().numpy() if uc_sinif else torch.sigmoid(out.detach().float()).cpu().numpy())
            sched.step()

            tr_loss = tr_top / max(tr_n, 1)
            tr_m = dengeli_metrik_hesapla(np.concatenate(tr_ys), np.concatenate(tr_ps)) if uc_sinif else ikili_metrik_hesapla(np.concatenate(tr_ys), np.concatenate(tr_ps))
            em = ema.ema if ema is not None else model
            va_loss, vy, vp = _eval_mm(em, va_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
            va_m = dengeli_metrik_hesapla(vy, vp) if uc_sinif else ikili_metrik_hesapla(vy, vp)
            te_loss, ty, tp = _eval_mm(em, te_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
            te_m = dengeli_metrik_hesapla(ty, tp) if uc_sinif else ikili_metrik_hesapla(ty, tp)

            skor = (va_m["bf1"] + 1e-3 * (va_m["auc"] if np.isfinite(va_m["auc"]) else 0.0)) if uc_sinif else ((va_m["auc"] if np.isfinite(va_m["auc"]) else 0.5) + 0.05 * va_m["bacc"])
            en_iyi_mi = skor > en_iyi
            if en_iyi_mi:
                en_iyi, en_iyi_ep, sayac = skor, ep, 0
                en_iyi_va_m, en_iyi_te_m = va_m, te_m
                torch.save({"model": em.state_dict(), "epoch": ep, "skor": float(skor), "imp": imp, "sc": sc, "tab_boyut": tab_boyut}, ckpt_yol)
            else:
                sayac += 1
            epoch_satiri_yaz(ep, epoch, tr_loss, tr_m, va_loss, va_m, te_loss, te_m, time.time() - ep_bas, en_iyi_mi, uc_sinif)
            if sayac >= sabir:
                early_stop_yaz(ep, sabir, en_iyi_ep, en_iyi)
                break

        model.load_state_dict(torch.load(ckpt_yol, map_location=cihaz, weights_only=False)["model"])
        ok_flag.write_text("ok", encoding="utf-8")
        _, _, va_p = _eval_mm(model, va_dl, cihaz, uc_sinif, kriter=None, tta=True)
        _, _, te_p = _eval_mm(model, te_dl, cihaz, uc_sinif, kriter=None, tta=True)
        if uc_sinif:
            wk = oof_carpan_ara_bf1(y_va, va_p)
            te_p = te_p * wk[None, :]; te_p /= te_p.sum(axis=1, keepdims=True)
        oof_l.append((va_idx, va_p))
        te_l.append(te_p)
        kat_ozeti_yaz("E2E_GM_3chMIL_FiLM", gorev_adi, kat, en_iyi_ep, en_iyi_va_m, en_iyi_te_m, time.time() - t_kat, uc_sinif=uc_sinif)
        del x_tr, x_va, x_te; gc.collect(); torch.cuda.empty_cache()

    oof_tam = np.zeros((len(cv_df), 3) if uc_sinif else len(cv_df), dtype=np.float32)
    for idx_m, p_v in oof_l:
        oof_tam[idx_m] = p_v
    return oof_tam, np.mean(te_l, axis=0)


def _tablo_kat_calistir(
    ad: str, xcv: np.ndarray, y_cv: np.ndarray, xte: np.ndarray, y_te: np.ndarray,
    val_kat_arr: np.ndarray, uc_sinif: bool, tohum: int = 2026,
) -> dict:
    sinif_sayisi = 3 if uc_sinif else 2
    oof_p, te_p, _ = _kat_tablo_egit_degerlendir(xcv, y_cv, val_kat_arr, xte, y_te, sinif_sayisi=sinif_sayisi, tohum=tohum)
    if uc_sinif:
        oof_m = dengeli_metrik_hesapla(y_cv, oof_p)
        te_m = dengeli_metrik_hesapla(y_te, te_p)
        print(f"  [{ad}] OOF BF1={oof_m['bf1']:.4f} AUC={oof_m['auc']:.4f} | Test F1={te_m['f1']:.4f} BAcc={te_m['bacc']:.4f} AUC={te_m['auc']:.4f}", flush=True)
    else:
        es = val_esik_bul(y_cv, oof_p)
        oof_m = ikili_metrik_hesapla(y_cv, oof_p, es)
        te_m = ikili_metrik_hesapla(y_te, te_p, es)
        print(f"  [{ad}] OOF AUC={oof_m['auc']:.4f} BAcc={oof_m['bacc']:.4f} | Test AUC={te_m['auc']:.4f} F1={te_m['f1']:.4f}", flush=True)
    return {"oof_m": oof_m, "te_m": te_m, "oof_p": oof_p, "te_p": te_p}


def main() -> None:
    p = argparse.ArgumentParser(description="Deney 11 Bolum B: 1.5T+3.0T Multimodal & E2E FiLM")
    p.add_argument("--t1_714", default=str(VARSAYILAN_T1_714))
    p.add_argument("--gm_714", default=str(VARSAYILAN_GM_714))
    p.add_argument("--t1_3t", default=str(VARSAYILAN_T1_3T))
    p.add_argument("--gm_3t", default=str(VARSAYILAN_GM_3T))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--uzerine_yaz", action="store_true")
    p.add_argument("--tohum", type=int, default=2026)
    args = p.parse_args()

    t0 = time.time()
    cikti_kok = Path(args.cikti)
    if (cikti_kok / "SONUC_RAPORU_deney11_tam_veri.md").exists() and not args.uzerine_yaz:
        raise RuntimeError(f"Deney 11 Multimodal raporu zaten mevcut: {cikti_kok}")

    tohum_sabitle(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t1_714, gm_714 = Path(args.t1_714), Path(args.gm_714)
    t1_3t, gm_3t = Path(args.t1_3t), Path(args.gm_3t)

    ymr = np.load(cikti_kok / "kayitlar" / "deney11_yalniz_mr_tahminler.npz")
    klinik_df = pd.read_csv(t1_3t / "adnimerge_tam_klinik.csv", encoding="utf-8")
    klinik_df["Subject ID"] = klinik_df["Subject ID"].astype(str).str.strip()

    scn_df = pd.read_csv(t1_3t / "bolme_tam_scn_cad_5kat.csv", encoding="utf-8")
    scn_only = scn_df[scn_df["label"] == "sCN"].copy().reset_index(drop=True)
    mci_df = pd.read_csv(t1_3t / "bolme_tam_smci_pmci_5kat.csv", encoding="utf-8")
    uc_df = pd.read_csv(t1_3t / "bolme_tam_3sinif_5kat.csv", encoding="utf-8")

    cv_mci = pd.concat([mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_mci = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_mci_cv, y_mci_te = ymr["y_mci_cv"].astype(int), ymr["y_mci_te"].astype(int)

    cv_uc = pd.concat([uc_df[(uc_df["bolum"] == "cv") & (uc_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_uc = uc_df[uc_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_uc_cv, y_uc_te = ymr["y_uc_cv"].astype(int), ymr["y_uc_te"].astype(int)

    roi_mci_cv, roi_mci_te = _roi36_kat_ici_cikar(cv_mci, te_mci, scn_only, t1_714, gm_714, t1_3t, gm_3t)
    roi_uc_cv, roi_uc_te = _roi36_kat_ici_cikar(cv_uc, te_uc, None, t1_714, gm_714, t1_3t, gm_3t)

    def _dem_haz(df_in: pd.DataFrame) -> np.ndarray:
        age = pd.to_numeric(df_in["Age"], errors="coerce").fillna(75.0).to_numpy(dtype=np.float32)
        sex = np.array([1.0 if str(s).strip().upper().startswith("M") else 0.0 for s in df_in["Sex"]], dtype=np.float32)
        f3t = np.array([1.0 if "3" in str(f) else 0.0 for f in df_in["field"]], dtype=np.float32)
        return np.column_stack([age, sex, f3t])

    # ================= 1. sMCI vs pMCI MULTIMODAL ABLASYON =================
    print("\n=== [Multimodal 1/2] sMCI vs pMCI 4-Katmanli Ablasyon + E2E FiLM ===", flush=True)
    mr_mci_cv = np.column_stack([_guvenli_logit(ymr["vbm_mci_oof"]), _guvenli_logit(ymr["g3d_mci_oof"]), _guvenli_logit(ymr["mil_mci_oof"]), _guvenli_logit(ymr["m3t_mci_oof"]), roi_mci_cv])
    mr_mci_te = np.column_stack([_guvenli_logit(ymr["vbm_mci_te"]), _guvenli_logit(ymr["g3d_mci_te"]), _guvenli_logit(ymr["mil_mci_te"]), _guvenli_logit(ymr["m3t_mci_te"]), roi_mci_te])
    k_mci_cv = cv_mci[["Subject ID"]].merge(klinik_df[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left")[TUM_KLINIK_KOLONLAR].to_numpy(dtype=np.float32)
    k_mci_te = te_mci[["Subject ID"]].merge(klinik_df[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left")[TUM_KLINIK_KOLONLAR].to_numpy(dtype=np.float32)
    d_mci_cv, d_mci_te = _dem_haz(cv_mci), _dem_haz(te_mci)

    n1 = len(KATMAN1_KOLONLAR)
    n2 = n1 + len(KATMAN2_KOLONLAR)
    mci_katmanlar = {
        "K0_GM_Kovaryat_Yalniz_MR": (mr_mci_cv, mr_mci_te),
        "K1_GM_MR_Demo_APOE4": (np.hstack([mr_mci_cv, d_mci_cv, k_mci_cv[:, :n1]]), np.hstack([mr_mci_te, d_mci_te, k_mci_te[:, :n1]])),
        "K2_GM_MR_Demo_APOE4_NoroPsik": (np.hstack([mr_mci_cv, d_mci_cv, k_mci_cv[:, :n2]]), np.hstack([mr_mci_te, d_mci_te, k_mci_te[:, :n2]])),
        "K3_GM_Tam_Multimodal": (np.hstack([mr_mci_cv, d_mci_cv, k_mci_cv]), np.hstack([mr_mci_te, d_mci_te, k_mci_te])),
        "Yalniz_Klinik_K2": (np.hstack([d_mci_cv, k_mci_cv[:, :n2]]), np.hstack([d_mci_te, k_mci_te[:, :n2]])),
        "Yalniz_Klinik_K3": (np.hstack([d_mci_cv, k_mci_cv]), np.hstack([d_mci_te, k_mci_te])),
    }
    mci_tab_sonuc = {}
    for ad, (xcv, xte) in mci_katmanlar.items():
        mci_tab_sonuc[ad] = _tablo_kat_calistir(ad, xcv, y_mci_cv, xte, y_mci_te, cv_mci["val_kat"].to_numpy(), uc_sinif=False, tohum=args.tohum)

    e2e_mci_oof, e2e_mci_te = _e2e_mm_egit_tam(
        "sMCI_pMCI_K3", cv_mci, te_mci, y_mci_cv, y_mci_te, roi_mci_cv, roi_mci_te,
        klinik_df, TUM_KLINIK_KOLONLAR, t1_714, gm_714, t1_3t, gm_3t, cikti_kok, cihaz,
        uc_sinif=False, cn_ref_df=scn_only, ckpt_prefix="e2e_d11_sMCI_pMCI_K3", tohum=args.tohum,
    )
    sup_mci_oof = 0.45 * e2e_mci_oof + 0.55 * mci_tab_sonuc["K3_GM_Tam_Multimodal"]["oof_p"]
    sup_mci_te = 0.45 * e2e_mci_te + 0.55 * mci_tab_sonuc["K3_GM_Tam_Multimodal"]["te_p"]

    mci_rows = []
    for ad, d in mci_tab_sonuc.items():
        mci_rows.append({"Yontem": ad, "OOF_AUC": round(d["oof_m"]["auc"], 4), "OOF_BAcc": round(d["oof_m"]["bacc"], 4), "Test_AUC": round(d["te_m"]["auc"], 4), "Test_BAcc": round(d["te_m"]["bacc"], 4), "Test_F1": round(d["te_m"]["f1"], 4), "Test_Sens_pMCI": round(d["te_m"]["sens"], 4), "Test_Spec_sMCI": round(d["te_m"]["spec"], 4)})
    for ad, po, pt in [("E2E_GM_3chMIL_FiLM_K3", e2e_mci_oof, e2e_mci_te), ("Super_Birlesik_E2E_plus_Late_K3", sup_mci_oof, sup_mci_te)]:
        es = val_esik_bul(y_mci_cv, po)
        om, tm = ikili_metrik_hesapla(y_mci_cv, po, es), ikili_metrik_hesapla(y_mci_te, pt, es)
        mci_rows.append({"Yontem": ad, "OOF_AUC": round(om["auc"], 4), "OOF_BAcc": round(om["bacc"], 4), "Test_AUC": round(tm["auc"], 4), "Test_BAcc": round(tm["bacc"], 4), "Test_F1": round(tm["f1"], 4), "Test_Sens_pMCI": round(tm["sens"], 4), "Test_Spec_sMCI": round(tm["spec"], 4)})
    mci_tab_df = pd.DataFrame(mci_rows)
    mci_tab_df.to_csv(cikti_kok / "karsilastirma_tablosu_deney11_smci_pmci.csv", index=False)

    # ================= 2. 3-SINIFLI CN / MCI / AD MULTIMODAL =================
    print("\n=== [Multimodal 2/2] CN / MCI / AD 4-Katmanli Ablasyon + E2E FiLM ===", flush=True)
    mr_uc_cv = np.hstack([_guvenli_logit(ymr["vbm_uc_oof"]), _guvenli_logit(ymr["g3d_uc_oof"]), _guvenli_logit(ymr["mil_uc_oof"]), _guvenli_logit(ymr["m3t_uc_oof"]), roi_uc_cv])
    mr_uc_te = np.hstack([_guvenli_logit(ymr["vbm_uc_te"]), _guvenli_logit(ymr["g3d_uc_te"]), _guvenli_logit(ymr["mil_uc_te"]), _guvenli_logit(ymr["m3t_uc_te"]), roi_uc_te])
    k_uc_cv = cv_uc[["Subject ID"]].merge(klinik_df[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left")[TUM_KLINIK_KOLONLAR].to_numpy(dtype=np.float32)
    k_uc_te = te_uc[["Subject ID"]].merge(klinik_df[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left")[TUM_KLINIK_KOLONLAR].to_numpy(dtype=np.float32)
    d_uc_cv, d_uc_te = _dem_haz(cv_uc), _dem_haz(te_uc)

    uc_katmanlar = {
        "K0_GM_Kovaryat_Yalniz_MR": (mr_uc_cv, mr_uc_te),
        "K1_GM_MR_Demo_APOE4": (np.hstack([mr_uc_cv, d_uc_cv, k_uc_cv[:, :n1]]), np.hstack([mr_uc_te, d_uc_te, k_uc_te[:, :n1]])),
        "K2_GM_MR_Demo_APOE4_NoroPsik": (np.hstack([mr_uc_cv, d_uc_cv, k_uc_cv[:, :n2]]), np.hstack([mr_uc_te, d_uc_te, k_uc_te[:, :n2]])),
        "K3_GM_Tam_Multimodal": (np.hstack([mr_uc_cv, d_uc_cv, k_uc_cv]), np.hstack([mr_uc_te, d_uc_te, k_uc_te])),
        "Yalniz_Klinik_K2": (np.hstack([d_uc_cv, k_uc_cv[:, :n2]]), np.hstack([d_uc_te, k_uc_te[:, :n2]])),
        "Yalniz_Klinik_K3": (np.hstack([d_uc_cv, k_uc_cv]), np.hstack([d_uc_te, k_uc_te])),
    }
    uc_tab_sonuc = {}
    for ad, (xcv, xte) in uc_katmanlar.items():
        uc_tab_sonuc[ad] = _tablo_kat_calistir(ad, xcv, y_uc_cv, xte, y_uc_te, cv_uc["val_kat"].to_numpy(), uc_sinif=True, tohum=args.tohum)

    e2e_uc_oof, e2e_uc_te = _e2e_mm_egit_tam(
        "3Sinif_K2", cv_uc, te_uc, y_uc_cv, y_uc_te, roi_uc_cv, roi_uc_te,
        klinik_df, KATMAN1_KOLONLAR + KATMAN2_KOLONLAR, t1_714, gm_714, t1_3t, gm_3t, cikti_kok, cihaz,
        uc_sinif=True, cn_ref_df=None, ckpt_prefix="e2e_d11_3Sinif_K2", tohum=args.tohum,
    )
    sup_uc_oof = 0.35 * e2e_uc_oof + 0.65 * uc_tab_sonuc["K2_GM_MR_Demo_APOE4_NoroPsik"]["oof_p"]
    sup_uc_te = 0.35 * e2e_uc_te + 0.65 * uc_tab_sonuc["K2_GM_MR_Demo_APOE4_NoroPsik"]["te_p"]

    uc_rows = []
    for ad, d in uc_tab_sonuc.items():
        uc_rows.append({"Yontem": ad, "OOF_BF1": round(d["oof_m"]["bf1"], 4), "OOF_AUC": round(d["oof_m"]["auc"], 4), "Test_F1": round(d["te_m"]["f1"], 4), "Test_BAcc": round(d["te_m"]["bacc"], 4), "Test_AUC": round(d["te_m"]["auc"], 4)})
    for ad, po, pt in [("E2E_GM_3chMIL_FiLM_K2", e2e_uc_oof, e2e_uc_te), ("Super_Birlesik_K2_E2E_plus_Late", sup_uc_oof, sup_uc_te)]:
        om, tm = dengeli_metrik_hesapla(y_uc_cv, po), dengeli_metrik_hesapla(y_uc_te, pt)
        uc_rows.append({"Yontem": ad, "OOF_BF1": round(om["bf1"], 4), "OOF_AUC": round(om["auc"], 4), "Test_F1": round(tm["f1"], 4), "Test_BAcc": round(tm["bacc"], 4), "Test_AUC": round(tm["auc"], 4)})
    uc_tab_df = pd.DataFrame(uc_rows)
    uc_tab_df.to_csv(cikti_kok / "karsilastirma_tablosu_deney11_3sinif.csv", index=False)

    # ================= 3. 1.5T vs 3.0T ALT-GRUP KIRILIMI & OLCEKLEME =================
    f_uc = te_uc["field"].astype(str).apply(lambda s: "3.0T" if "3" in s else "1.5T").to_numpy()
    f_mci = te_mci["field"].astype(str).apply(lambda s: "3.0T" if "3" in s else "1.5T").to_numpy()
    kirilim_rows = []
    for grp, mask in [("Tum_Test", np.ones(len(te_uc), dtype=bool)), ("1.5T", f_uc == "1.5T"), ("3.0T", f_uc == "3.0T")]:
        m_mr = dengeli_metrik_hesapla(y_uc_te[mask], ymr["sup_uc_te"][mask])
        m_k2 = dengeli_metrik_hesapla(y_uc_te[mask], uc_tab_sonuc["K2_GM_MR_Demo_APOE4_NoroPsik"]["te_p"][mask])
        kirilim_rows.append({"Gorev": "CN_MCI_AD", "Alt_Grup": grp, "N": int(mask.sum()), "Yalniz_MR_F1": round(m_mr["f1"], 4), "Yalniz_MR_AUC": round(m_mr["auc"], 4), "K2_Multimodal_F1": round(m_k2["f1"], 4), "K2_Multimodal_AUC": round(m_k2["auc"], 4)})
    es_mr_m = val_esik_bul(y_mci_cv, ymr["sup_mci_oof"])
    es_k3_m = val_esik_bul(y_mci_cv, mci_tab_sonuc["K3_GM_Tam_Multimodal"]["oof_p"])
    for grp, mask in [("Tum_Test", np.ones(len(te_mci), dtype=bool)), ("1.5T", f_mci == "1.5T"), ("3.0T", f_mci == "3.0T")]:
        m_mr = ikili_metrik_hesapla(y_mci_te[mask], ymr["sup_mci_te"][mask], es_mr_m)
        m_k3 = ikili_metrik_hesapla(y_mci_te[mask], mci_tab_sonuc["K3_GM_Tam_Multimodal"]["te_p"][mask], es_k3_m)
        kirilim_rows.append({"Gorev": "sMCI_pMCI", "Alt_Grup": grp, "N": int(mask.sum()), "Yalniz_MR_F1": round(m_mr["f1"], 4), "Yalniz_MR_AUC": round(m_mr["auc"], 4), "K2_Multimodal_F1": round(m_k3["f1"], 4), "K2_Multimodal_AUC": round(m_k3["auc"], 4)})
    kirilim_df = pd.DataFrame(kirilim_rows)
    kirilim_df.to_csv(cikti_kok / "alan_gucu_kirilim_15t_vs_3t.csv", index=False)

    np.savez_compressed(
        cikti_kok / "kayitlar" / "deney11_multimodal_tahminler.npz",
        y_uc_te=y_uc_te, k2_uc_te=uc_tab_sonuc["K2_GM_MR_Demo_APOE4_NoroPsik"]["te_p"], e2e_uc_te=e2e_uc_te, sup_uc_te=sup_uc_te,
        y_mci_te=y_mci_te, k3_mci_te=mci_tab_sonuc["K3_GM_Tam_Multimodal"]["te_p"], e2e_mci_te=e2e_mci_te, sup_mci_te=sup_mci_te,
    )

    # Grafikler
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    cm = confusion_matrix(y_uc_te, np.argmax(uc_tab_sonuc["K2_GM_MR_Demo_APOE4_NoroPsik"]["te_p"], axis=1))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["CN", "MCI", "AD"], yticklabels=["CN", "MCI", "AD"], ax=ax)
    ax.set_title(f"Deney 11 (N={len(te_uc)} Test) — K2 Multimodal (F1={uc_tab_sonuc['K2_GM_MR_Demo_APOE4_NoroPsik']['te_m']['f1']:.4f})")
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek")
    plt.tight_layout(); plt.savefig(cikti_kok / "grafikler" / "deney11_3sinif_cm_k2.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    for ad, p_te in [("Yalniz-MR 4-Model Topluluk", ymr["sup_mci_te"]), ("K2 NoroPsik + GM MR", mci_tab_sonuc["K2_GM_MR_Demo_APOE4_NoroPsik"]["te_p"]), ("K3 Tam Multimodal", mci_tab_sonuc["K3_GM_Tam_Multimodal"]["te_p"]), ("E2E 3ch-MIL FiLM K3", e2e_mci_te), ("Super Birlesik", sup_mci_te)]:
        fpr, tpr, _ = roc_curve(y_mci_te, p_te)
        ax.plot(fpr, tpr, lw=1.8, label=f"{ad} (AUC={roc_auc_score(y_mci_te, p_te):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity (pMCI)")
    ax.set_title(f"Deney 11 (1.5T+3.0T, Test N={len(y_mci_te)}) sMCI vs pMCI ROC")
    ax.legend(loc="lower right", fontsize=8.5); plt.tight_layout(); plt.savefig(cikti_kok / "grafikler" / "deney11_smci_pmci_roc.png", dpi=150); plt.close(fig)

    ymr_uc_df = pd.read_csv(cikti_kok / "karsilastirma_tablosu_deney11_yalniz_mr_3sinif.csv")
    ymr_mci_df = pd.read_csv(cikti_kok / "karsilastirma_tablosu_deney11_yalniz_mr_smci_pmci.csv")

    # Olcekleme kiyas tablosu & grafigi: Deney 8/9 (N=714) vs Deney 11 (N=2216)
    olcek_rows = []
    try:
        d8_uc = pd.read_csv(KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6" / "karsilastirma_tablosu_deney8_3sinif.csv")
        d8_mci = pd.read_csv(KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6" / "karsilastirma_tablosu_deney8_smci_pmci.csv")
        d9_uc = pd.read_csv(KOK / "adni_egitim" / "cikti" / "deney9_gm_multimodal_v7" / "karsilastirma_tablosu_deney9_3sinif.csv")
        d9_mci = pd.read_csv(KOK / "adni_egitim" / "cikti" / "deney9_gm_multimodal_v7" / "karsilastirma_tablosu_deney9_smci_pmci.csv")

        def _al(df_in, ad, col):
            s = df_in[df_in["Yontem"] == ad][col]
            return float(s.iloc[0]) if len(s) > 0 else float("nan")

        olcek_rows = [
            {"Gorev_Model": "3-Sinif Yalniz-MR Topluluk (Test F1)", "Deney8_9_N714": _al(d8_uc, "GM_Kovaryat_3Model_Topluluk", "Test_F1"), "Deney11_Tam_N2216": _al(ymr_uc_df, "Yalniz_MR_4Model_Topluluk", "Test_F1")},
            {"Gorev_Model": "3-Sinif Yalniz-MR Topluluk (Test AUC)", "Deney8_9_N714": _al(d8_uc, "GM_Kovaryat_3Model_Topluluk", "Test_AUC"), "Deney11_Tam_N2216": _al(ymr_uc_df, "Yalniz_MR_4Model_Topluluk", "Test_AUC")},
            {"Gorev_Model": "3-Sinif K2 Multimodal (Test F1)", "Deney8_9_N714": _al(d9_uc, "K2_GM_MR_Demo_APOE4_NoroPsik", "Test_F1"), "Deney11_Tam_N2216": _al(uc_tab_df, "K2_GM_MR_Demo_APOE4_NoroPsik", "Test_F1")},
            {"Gorev_Model": "sMCI/pMCI Yalniz-MR Topluluk (OOF AUC)", "Deney8_9_N714": _al(d8_mci, "GM_Kovaryat_3Model_Topluluk", "OOF_AUC"), "Deney11_Tam_N2216": _al(ymr_mci_df, "Yalniz_MR_4Model_Topluluk", "OOF_AUC")},
            {"Gorev_Model": "sMCI/pMCI K3 Multimodal (OOF AUC)", "Deney8_9_N714": _al(d9_mci, "K3_GM_Tam_Multimodal", "OOF_AUC"), "Deney11_Tam_N2216": _al(mci_tab_df, "K3_GM_Tam_Multimodal", "OOF_AUC")},
            {"Gorev_Model": "sMCI/pMCI K3 Multimodal (Test AUC)", "Deney8_9_N714": _al(d9_mci, "K3_GM_Tam_Multimodal", "Test_AUC"), "Deney11_Tam_N2216": _al(mci_tab_df, "K3_GM_Tam_Multimodal", "Test_AUC")},
        ]
        olcek_df = pd.DataFrame(olcek_rows)
        olcek_df.to_csv(cikti_kok / "olcekleme_kiyas_tablosu.csv", index=False)

        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        x = np.arange(len(olcek_df))
        w = 0.35
        ax.bar(x - w / 2, olcek_df["Deney8_9_N714"], width=w, label="Deney 8/9 (1.5T, N=714)")
        ax.bar(x + w / 2, olcek_df["Deney11_Tam_N2216"], width=w, label=f"Deney 11 (1.5T+3.0T, N={len(uc_df)})")
        ax.set_xticks(x)
        ax.set_xticklabels(olcek_df["Gorev_Model"], rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0.45, 0.95)
        ax.set_ylabel("Skor")
        ax.set_title("Veri Olcekleme Etkisi: 1.5T (N=714) vs 1.5T+3.0T (Tam Veri)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(cikti_kok / "grafikler" / "deney11_olcekleme_kiyas.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"[UYARI] Olcekleme kiyas grafigi atlandi: {e}", flush=True)
        olcek_df = pd.DataFrame(olcek_rows)

    rapor = [
        "# Deney 11 — Genişletilmiş `1.5T + 3.0T` Birleşik Eğitim Raporu",
        "",
        f"- **Tarih / Commit:** `{datetime.now().isoformat(timespec='seconds')}` | `{_git_commit_al()}`",
        f"- **Küme:** `CN/MCI/AD` (`N={len(uc_df)}`: `{len(cv_uc)}` CV / `{len(te_uc)}` Test), `sMCI/pMCI` (`N={len(mci_df)}`: `{len(cv_mci)}` CV / `{len(te_mci)}` Test), `sCN/cAD` (`N={len(scn_df)}`).",
        "- **Kovaryat Artığı:** `Z = [1, Age, Sex, TIV, GE, Philips, is_3T]`.",
        "",
        "## 1. Yalnız-MR (`CN / MCI / AD`) + M3T Transformer Ablasyonu",
        "", ymr_uc_df.to_markdown(index=False), "",
        "## 2. Yalnız-MR (`sMCI` vs `pMCI`) + M3T Transformer Ablasyonu",
        "", ymr_mci_df.to_markdown(index=False), "",
        "## 3. `ADNIMERGE2` Multimodal (`CN / MCI / AD`)",
        "", uc_tab_df.to_markdown(index=False), "",
        "## 4. `ADNIMERGE2` Multimodal (`sMCI` vs `pMCI`)",
        "", mci_tab_df.to_markdown(index=False), "",
        "## 5. Alan Gücü Alt-Grup Kırılımı (`1.5T` vs `3.0T`)",
        "", kirilim_df.to_markdown(index=False), "",
        "## 6. Veri Ölçekleme Kıyaslaması (`N=714` vs Tam Veri)",
        "", olcek_df.to_markdown(index=False) if len(olcek_df) else "Kıyas üretilemedi.", "",
    ]
    (cikti_kok / "SONUC_RAPORU_deney11_tam_veri.md").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nDeney 11 tamamlandi ({time.time() - t0:.1f}s) -> {cikti_kok}", flush=True)


if __name__ == "__main__":
    main()
