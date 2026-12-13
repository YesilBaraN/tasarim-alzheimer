# -*- coding: utf-8 -*-
"""
egit_v8_gm_multimodal.py — Deney 9: Deney 8 (GM+Kovaryat Artik) + Deney 7 (ADNIMERGE2)
Nihai Multimodal Birlesimi:
  - Asama 1: Deney 8 hazir checkpoint'lerinden (GMResAtt3D, MIL-3ch) ve VBM-SVM'den
             sizintisiz Yalniz-MR OOF/Test olasiliklari + 36 kovaryat-arindirilmis ROI
  - Asama 2: sMCI/pMCI ve CN/MCI/AD icin 4-katmanli seffaf ablasyon (K0..K3 & Yalniz Klinik)
  - Asama 3: Uctan Uca 3-Kanalli [GM_res, CSF_res, T1] + ADNIMERGE2 FiLM CNN (DokuArtikMultimodalMIL)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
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
from sklearn.metrics import roc_auc_score, roc_curve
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
    agirlik_aktar,
    cikti_klasoru_dogrula,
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
from adni_egitim.deneyler.deney8_gm_kovaryat_v6.egit_v7_gm_kovaryat import (  # noqa: E402
    Doku3KanalVeriSeti,
    DokuArtikMILModeli,
    GM3BVeriSeti,
    GMResAtt3D,
    _kat_kovaryat_hazirla,
    _mil_fit_km,
    _tta_flip,
    bolum1_vbm_svm_calistir,
)
from adni_egitim.ortak.modeller_v4 import (  # noqa: E402
    ModelEMA,
    SiralamaDestekliKayip,
    V4_OMURGALAR,
    birlesik_olasilik,
)
from adni_egitim.ortak.ortak_log import (  # noqa: E402
    early_stop_yaz,
    epoch_satiri_yaz,
    kat_basligi_yaz,
    kat_ozeti_yaz,
)

VARSAYILAN_T1_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_mni_v4")
VARSAYILAN_GM_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_gm_v6")
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney9_gm_multimodal_v7"
DENEY5_KAYIT = KOK / "adni_egitim" / "cikti" / "deney5_714denek_mni_v4" / "kayitlar"
DENEY6_KAYIT = KOK / "adni_egitim" / "cikti" / "deney6_smci_pmci_mni_v4" / "kayitlar"
DENEY8_AGIRLIK = KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6" / "agirliklar"


def _tab_flip_roi36_ve_klinik(tab: np.ndarray) -> np.ndarray:
    """
    Ilk 36 indeks kovaryat-arindirilmis GM/CSF ROI'leridir; ilk 16 indekste
    4 sol/sag cifti simetrik takas edilir ([0:2]<->[2:4], [4:6]<->[6:8],
    [8:10]<->[10:12], [12:14]<->[14:16]). 16..35 ve klinik kolonlar (36+) sabit kalir.
    """
    out = tab.copy()
    for base in (0, 4, 8, 12):
        out[..., base : base + 2] = tab[..., base + 2 : base + 4]
        out[..., base + 2 : base + 4] = tab[..., base : base + 2]
    return out


class DokuArtikMultimodalMIL(DokuArtikMILModeli):
    """3-kanalli [GM_res, CSF_res, T1] MIL + 36 ROI_res & ADNIMERGE2 FiLM fuzyonu."""

    def __init__(self, tab_boyut: int, uc_sinif: bool = False, on_egitimli: bool = True):
        super().__init__(uc_sinif=uc_sinif, on_egitimli=on_egitimli)
        self.tab_boyut = int(tab_boyut)
        self.klinik_kodlayici = nn.Sequential(
            nn.Linear(self.tab_boyut, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.film_gb = nn.Linear(64, 384)
        self.fuzyon_ara = nn.Sequential(
            nn.Linear(192 + 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.30),
        )

    def parametre_gruplari(self, lr: float) -> list[dict]:
        govde_params = [p for p in self.govde.parameters() if p.requires_grad]
        kafa_params = (
            list(self.kesit_proj.parameters())
            + [self.konum_emb]
            + list(self.att_V.parameters())
            + list(self.att_U.parameters())
            + list(self.att_w.parameters())
            + list(self.klinik_kodlayici.parameters())
            + list(self.film_gb.parameters())
            + list(self.fuzyon_ara.parameters())
        )
        if self.uc_sinif:
            kafa_params += list(self.sinif_baslik.parameters()) + list(self.sira_baslik.parameters())
        else:
            kafa_params += list(self.ikili_baslik.parameters())
        gruplar = [{"params": kafa_params, "lr": lr}]
        if govde_params:
            gruplar.append({"params": govde_params, "lr": lr * 0.15})
        return gruplar

    def forward(self, x_in: torch.Tensor, x_tab: torch.Tensor):
        b = x_in.size(0)
        if x_in.ndim == 5 and x_in.shape[1] == 10:
            yigin = x_in.reshape(b * 10, 3, 160, 160).float()
            yigin = torch.clamp((yigin + 2.5) / 5.0, 0.0, 1.0)
            yigin = (yigin - self.img_mean) / self.img_std
        else:
            yigin = self._kesitler(x_in)
        f = self.kesit_proj(self.govde(yigin).view(b, 10, -1)) + self.konum_emb
        att = torch.softmax(self.att_w(self.att_V(f) * self.att_U(f)).squeeze(-1).float(), dim=1).to(f.dtype).unsqueeze(-1)
        h_img = torch.sum(att * f, dim=1)  # (B, 192)

        h_tab = self.klinik_kodlayici(x_tab)  # (B, 64)
        gamma, beta = self.film_gb(h_tab).chunk(2, dim=1)
        h_mod = h_img * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        oz = self.fuzyon_ara(torch.cat([h_mod, h_tab], dim=1))

        if self.uc_sinif:
            return self.sinif_baslik(oz), self.sira_baslik(oz)
        return self.ikili_baslik(oz).squeeze(-1)


class Doku3KanalMultimodalVeriSeti(Dataset):
    """Doku3KanalVeriSeti (10 kesit float16) + 36 ROI_res + ADNIMERGE2 klinik vektoru."""

    def __init__(
        self,
        vis_ds: Doku3KanalVeriSeti,
        tab_ham: np.ndarray,
        imputer: SimpleImputer,
        scaler: StandardScaler,
        egitim: bool = False,
        tohum: int = 2026,
    ):
        self.vis_ds = vis_ds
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
        return len(self.vis_ds)

    def etiketler(self) -> np.ndarray:
        return self.vis_ds.etiketler()

    def __getitem__(self, idx: int):
        x = self.vis_ds.kesitler[idx].float()
        t_ham = self.tab_ham[idx].copy()

        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.5:
                x = torch.flip(x, dims=[-1]).clone()
                x[[7, 8, 9]] = x[[9, 8, 7]]
                t_ham = _tab_flip_roi36_ve_klinik(t_ham)
            if rng.random() < 0.4:
                x = x + torch.randn_like(x) * 0.03

        t_olcek = self.scaler.transform(self.imputer.transform(t_ham[None, :]))[0].astype(np.float32)
        t_flip_olcek = self.scaler.transform(
            self.imputer.transform(_tab_flip_roi36_ve_klinik(t_ham)[None, :])
        )[0].astype(np.float32)

        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.75:
                t_olcek = t_olcek + rng.normal(0.0, 0.06, size=t_olcek.shape).astype(np.float32)

        return (
            x,
            torch.from_numpy(t_olcek),
            torch.from_numpy(t_flip_olcek),
            int(self.vis_ds.y[idx]),
        )


@torch.no_grad()
def _eval_mm(model: nn.Module, dl: DataLoader, cihaz: torch.device, uc_sinif: bool, kriter: nn.Module | None = None, tta: bool = True):
    model.eval()
    ys, ps, kayiplar = [], [], []
    for x, tab, tab_f, y in dl:
        x = x.to(cihaz, non_blocking=True)
        tab = tab.to(cihaz, non_blocking=True)
        y_dev = y.to(cihaz, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
            if uc_sinif:
                l3, lo = model(x, tab)
                if tta:
                    l3f, lof = model(_tta_flip(x), tab_f.to(cihaz, non_blocking=True))
                    l3, lo = 0.5 * (l3 + l3f), 0.5 * (lo + lof)
                if kriter is not None:
                    kayiplar.append(float(kriter(l3, lo, y_dev).item()) * x.size(0))
                p = birlesik_olasilik(l3, lo).cpu().numpy()
            else:
                lg = model(x, tab)
                if tta:
                    lg = 0.5 * (lg + model(_tta_flip(x), tab_f.to(cihaz, non_blocking=True)))
                if kriter is not None:
                    kayiplar.append(float(kriter(lg, y_dev).item()) * x.size(0))
                p = torch.sigmoid(lg.float()).cpu().numpy()
        ys.append(y.numpy())
        ps.append(p)
    y_true = np.concatenate(ys)
    y_prob = np.concatenate(ps)
    ort_loss = sum(kayiplar) / max(len(y_true), 1) if kayiplar else 0.0
    return ort_loss, y_true, y_prob


@torch.no_grad()
def _deney8_checkpoint_cikar(
    scn_df: pd.DataFrame, mci_df: pd.DataFrame, uc_df: pd.DataFrame,
    t1_cache: Path, gm_cache: Path, cihaz: torch.device,
) -> dict:
    """Deney 8 agirliklarindan yeniden egitim yapmadan TTA OOF/Test olasiliklarini ve ROI36_res'i cikarir."""
    print("\n=== ASAMA 1b: Deney 8 Checkpoint Inference (Yeniden Egitimsiz) ===", flush=True)
    scn_only_df = scn_df[scn_df["label"] == "sCN"].copy().reset_index(drop=True)
    cv_mci = pd.concat([mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_mci = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_mci_cv = cv_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
    y_mci_te = te_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()

    from adni_egitim.deneyler.deney8_gm_kovaryat_v6.egit_v7_gm_kovaryat import _eval_3d as _eval3d_v7

    # 1. sMCI vs pMCI
    gm3d_zs_cv, gm3d_zs_te, gm3d_tr_cv, gm3d_tr_te = [], [], [], []
    mil_zs_cv, mil_zs_te, mil_tr_cv, mil_tr_te = [], [], [], []
    roi_mci_cv_l, roi_mci_te_l = [], []

    for kat in range(5):
        tr_scn = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] != kat)].reset_index(drop=True)
        cn_k = tr_scn[tr_scn["label"] == "sCN"].reset_index(drop=True)
        _, o_mc_zs, o_mt_zs = _kat_kovaryat_hazirla(tr_scn, cv_mci, te_mci, cn_k, t1_cache, gm_cache)

        m3d = GMResAtt3D(uc_sinif=False).to(cihaz)
        m3d.load_state_dict(torch.load(DENEY8_AGIRLIK / f"gm3d_faz1_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        gm3d_zs_cv.append(_eval3d_v7(m3d, DataLoader(GM3BVeriSeti(o_mc_zs["vol"], y_mci_cv, False), batch_size=32), cihaz, False, None, True)[2])
        gm3d_zs_te.append(_eval3d_v7(m3d, DataLoader(GM3BVeriSeti(o_mt_zs["vol"], y_mci_te, False), batch_size=32), cihaz, False, None, True)[2])

        km_g, km_c, stats = _mil_fit_km(cn_k, t1_cache, gm_cache)
        mmil = DokuArtikMILModeli(uc_sinif=False, on_egitimli=False).to(cihaz)
        mmil.load_state_dict(torch.load(DENEY8_AGIRLIK / f"mil3ch_faz1_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        mil_zs_cv.append(_eval3d_v7(mmil, DataLoader(Doku3KanalVeriSeti(cv_mci, y_mci_cv, t1_cache, gm_cache, km_g, km_c, stats, False), batch_size=16), cihaz, False, None, True)[2])
        mil_zs_te.append(_eval3d_v7(mmil, DataLoader(Doku3KanalVeriSeti(te_mci, y_mci_te, t1_cache, gm_cache, km_g, km_c, stats, False), batch_size=16), cihaz, False, None, True)[2])

        tr_mci = cv_mci[cv_mci["val_kat"] != kat].reset_index(drop=True)
        va_mci = cv_mci[cv_mci["val_kat"] == kat].reset_index(drop=True)
        y_va_k = va_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
        _, o_va, o_te = _kat_kovaryat_hazirla(tr_mci, va_mci, te_mci, scn_only_df, t1_cache, gm_cache)
        roi_mci_cv_l.append(o_va["roi"])
        roi_mci_te_l.append(o_te["roi"])

        m3d_t = GMResAtt3D(uc_sinif=False).to(cihaz)
        m3d_t.load_state_dict(torch.load(DENEY8_AGIRLIK / f"gm3d_transfer_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        gm3d_tr_cv.append(_eval3d_v7(m3d_t, DataLoader(GM3BVeriSeti(o_va["vol"], y_va_k, False), batch_size=32), cihaz, False, None, True)[2])
        gm3d_tr_te.append(_eval3d_v7(m3d_t, DataLoader(GM3BVeriSeti(o_te["vol"], y_mci_te, False), batch_size=32), cihaz, False, None, True)[2])

        km_g2, km_c2, stats2 = _mil_fit_km(scn_only_df, t1_cache, gm_cache)
        mmil_t = DokuArtikMILModeli(uc_sinif=False, on_egitimli=False).to(cihaz)
        mmil_t.load_state_dict(torch.load(DENEY8_AGIRLIK / f"mil3ch_transfer_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        mil_tr_cv.append(_eval3d_v7(mmil_t, DataLoader(Doku3KanalVeriSeti(va_mci, y_va_k, t1_cache, gm_cache, km_g2, km_c2, stats2, False), batch_size=16), cihaz, False, None, True)[2])
        mil_tr_te.append(_eval3d_v7(mmil_t, DataLoader(Doku3KanalVeriSeti(te_mci, y_mci_te, t1_cache, gm_cache, km_g2, km_c2, stats2, False), batch_size=16), cihaz, False, None, True)[2])

    # 2. 3-Sinifli CN / MCI / AD
    cv_uc = pd.concat([uc_df[(uc_df["bolum"] == "cv") & (uc_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_uc = uc_df[uc_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_uc_te = te_uc["label"].map(ETIKET_3SINIF).to_numpy()
    gm3d_uc_cv, gm3d_uc_te, mil_uc_cv, mil_uc_te = [], [], [], []
    roi_uc_cv_l, roi_uc_te_l = [], []

    for kat in range(5):
        tr_u = cv_uc[cv_uc["val_kat"] != kat].reset_index(drop=True)
        va_u = cv_uc[cv_uc["val_kat"] == kat].reset_index(drop=True)
        y_va_u = va_u["label"].map(ETIKET_3SINIF).to_numpy()
        _, o_va_u, o_te_u = _kat_kovaryat_hazirla(tr_u, va_u, te_uc, None, t1_cache, gm_cache)
        roi_uc_cv_l.append(o_va_u["roi"])
        roi_uc_te_l.append(o_te_u["roi"])

        m3u = GMResAtt3D(uc_sinif=True).to(cihaz)
        m3u.load_state_dict(torch.load(DENEY8_AGIRLIK / f"gm3d_3sinif_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        gm3d_uc_cv.append(_eval3d_v7(m3u, DataLoader(GM3BVeriSeti(o_va_u["vol"], y_va_u, False), batch_size=32), cihaz, True, None, True)[2])
        gm3d_uc_te.append(_eval3d_v7(m3u, DataLoader(GM3BVeriSeti(o_te_u["vol"], y_uc_te, False), batch_size=32), cihaz, True, None, True)[2])

        cn_u = tr_u[tr_u["label"] == "CN"].reset_index(drop=True)
        km_gu, km_cu, statsu = _mil_fit_km(cn_u, t1_cache, gm_cache)
        mmilu = DokuArtikMILModeli(uc_sinif=True, on_egitimli=False).to(cihaz)
        mmilu.load_state_dict(torch.load(DENEY8_AGIRLIK / f"mil3ch_3sinif_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        mil_uc_cv.append(_eval3d_v7(mmilu, DataLoader(Doku3KanalVeriSeti(va_u, y_va_u, t1_cache, gm_cache, km_gu, km_cu, statsu, False), batch_size=16), cihaz, True, None, True)[2])
        mil_uc_te.append(_eval3d_v7(mmilu, DataLoader(Doku3KanalVeriSeti(te_uc, y_uc_te, t1_cache, gm_cache, km_gu, km_cu, statsu, False), batch_size=16), cihaz, True, None, True)[2])

    print("[OK] Deney 8 30 checkpoint inference tamamlandi.", flush=True)
    return {
        "mci": {
            "gm3d_zs_cv": np.mean(gm3d_zs_cv, axis=0), "gm3d_zs_te": np.mean(gm3d_zs_te, axis=0),
            "gm3d_tr_cv": np.concatenate(gm3d_tr_cv), "gm3d_tr_te": np.mean(gm3d_tr_te, axis=0),
            "mil_zs_cv": np.mean(mil_zs_cv, axis=0), "mil_zs_te": np.mean(mil_zs_te, axis=0),
            "mil_tr_cv": np.concatenate(mil_tr_cv), "mil_tr_te": np.mean(mil_tr_te, axis=0),
            "roi_cv": np.concatenate(roi_mci_cv_l, axis=0), "roi_te": np.mean(roi_mci_te_l, axis=0),
        },
        "uc": {
            "gm3d_cv": np.concatenate(gm3d_uc_cv, axis=0), "gm3d_te": np.mean(gm3d_uc_te, axis=0),
            "mil_cv": np.concatenate(mil_uc_cv, axis=0), "mil_te": np.mean(mil_uc_te, axis=0),
            "roi_cv": np.concatenate(roi_uc_cv_l, axis=0), "roi_te": np.mean(roi_uc_te_l, axis=0),
        },
    }


def _e2e_multimodal_egit(
    gorev_adi: str,
    cv_df: pd.DataFrame,
    te_df: pd.DataFrame,
    y_cv: np.ndarray,
    y_te: np.ndarray,
    roi_cv_res: np.ndarray,
    roi_te_res: np.ndarray,
    klinik_df: pd.DataFrame,
    klinik_kolonlar: list[str],
    t1_cache: Path,
    gm_cache: Path,
    cikti_kok: Path,
    cihaz: torch.device,
    uc_sinif: bool,
    cn_ref_df: pd.DataFrame | None,
    ckpt_prefix: str,
    epoch: int = 20,
    isinma: int = 4,
    sabir: int = 6,
    batch: int = 8,
    lr: float = 1.5e-4,
    tohum: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    k_cv = cv_df[["Subject ID"]].merge(klinik_df[["Subject ID"] + klinik_kolonlar], on="Subject ID", how="left")[klinik_kolonlar].to_numpy(dtype=np.float32)
    k_te = te_df[["Subject ID"]].merge(klinik_df[["Subject ID"] + klinik_kolonlar], on="Subject ID", how="left")[klinik_kolonlar].to_numpy(dtype=np.float32)

    tab_cv_tum = np.hstack([roi_cv_res, k_cv]).astype(np.float32)
    tab_te_tum = np.hstack([roi_te_res, k_te]).astype(np.float32)
    tab_boyut = tab_cv_tum.shape[1]

    oof_p_l, te_p_l = [], []
    for kat in range(5):
        tohum_sabitle(tohum + kat)
        tr_m = (cv_df["val_kat"] != kat).to_numpy()
        va_m = (cv_df["val_kat"] == kat).to_numpy()
        tr_sub = cv_df.loc[tr_m].reset_index(drop=True)
        va_sub = cv_df.loc[va_m].reset_index(drop=True)
        y_tr, y_va = y_cv[tr_m], y_cv[va_m]

        cn_k = cn_ref_df if cn_ref_df is not None else tr_sub[tr_sub["label"] == "CN"].reset_index(drop=True)
        km_g, km_c, stats = _mil_fit_km(cn_k, t1_cache, gm_cache)

        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        sc.fit(imp.fit_transform(tab_cv_tum[tr_m]))

        tr_vis = Doku3KanalVeriSeti(tr_sub, y_tr, t1_cache, gm_cache, km_g, km_c, stats, False, tohum + kat)
        va_vis = Doku3KanalVeriSeti(va_sub, y_va, t1_cache, gm_cache, km_g, km_c, stats, False, tohum + kat)
        te_vis = Doku3KanalVeriSeti(te_df, y_te, t1_cache, gm_cache, km_g, km_c, stats, False, tohum + kat)

        tr_ds = Doku3KanalMultimodalVeriSeti(tr_vis, tab_cv_tum[tr_m], imp, sc, True, tohum + kat)
        va_ds = Doku3KanalMultimodalVeriSeti(va_vis, tab_cv_tum[va_m], imp, sc, False, tohum + kat)
        te_ds = Doku3KanalMultimodalVeriSeti(te_vis, tab_te_tum, imp, sc, False, tohum + kat)

        smp = DengeliEpochOrnekleyici(y_tr, tohum=tohum + kat) if uc_sinif else DengeliIkiliOrnekleyici(y_tr, tohum=tohum + kat)
        tr_dl = DataLoader(tr_ds, batch_size=batch, sampler=smp, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=True)
        va_dl = DataLoader(va_ds, batch_size=batch * 2, shuffle=False, num_workers=0)
        te_dl = DataLoader(te_ds, batch_size=batch * 2, shuffle=False, num_workers=0)

        model = DokuArtikMultimodalMIL(tab_boyut=tab_boyut, uc_sinif=uc_sinif, on_egitimli=True).to(cihaz)
        src_ckpt = DENEY8_AGIRLIK / f"{ckpt_prefix}_kat{kat}.pth"
        if src_ckpt.exists():
            n_yuk = agirlik_aktar(model, torch.load(src_ckpt, map_location=cihaz, weights_only=False)["model"])
            if kat == 0:
                print(f"    [Transfer] {src_ckpt.name} -> {n_yuk} katman aktarildi (tab_boyut={tab_boyut})", flush=True)

        kriter = SiralamaDestekliKayip() if uc_sinif else IkiliYumusakKayip(eps=0.05)
        model.govde_ac("donuk" if isinma > 0 else "son_blok")
        opt = torch.optim.AdamW(model.parametre_gruplari(lr), weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch, 1))
        amp = _amp_scaler(cihaz)
        ema = None

        agirlik_yol = cikti_kok / "agirliklar" / f"e2e_d9_{gorev_adi}_kat{kat}.pth"
        en_iyi, en_iyi_ep, sayac = -1e9, 1, 0
        kat_basligi_yaz("DokuArtikMultimodalMIL", gorev_adi, kat, len(tr_ds), len(va_ds), len(te_ds))
        t_kat = time.time()

        for ep in range(1, epoch + 1):
            ep_bas = time.time()
            if isinma > 0 and ep == isinma + 1:
                model.govde_ac("son_blok")
                opt = torch.optim.AdamW(model.parametre_gruplari(lr * 0.7), weight_decay=2e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch - isinma, 1))
                ema = ModelEMA(model, decay=0.990)

            model.train()
            tr_top, tr_n = 0.0, 0
            tr_ys, tr_ps = [], []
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

            if uc_sinif:
                skor = va_m["bf1"] + 1e-3 * (va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"])
            else:
                skor = 0.6 * (va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"]) + 0.4 * va_m["bacc"]
            en_iyi_mi = skor > en_iyi
            if en_iyi_mi:
                en_iyi, en_iyi_ep, sayac = skor, ep, 0
                torch.save({"model": em.state_dict(), "epoch": ep}, agirlik_yol)
            elif ep >= max(7, isinma + 3):
                sayac += 1

            epoch_satiri_yaz(ep, epoch, tr_loss, tr_m, va_loss, va_m, te_loss=te_loss, te_m=te_m, en_iyi=en_iyi_mi, sure_sn=time.time() - ep_bas, uc_sinif=uc_sinif)
            if sayac >= sabir:
                early_stop_yaz(ep, sabir, en_iyi_ep, en_iyi)
                break

        model.load_state_dict(torch.load(agirlik_yol, map_location=cihaz, weights_only=False)["model"])
        _, vy_f, va_p = _eval_mm(model, va_dl, cihaz, uc_sinif, kriter=kriter, tta=True)
        _, ty_f, te_p = _eval_mm(model, te_dl, cihaz, uc_sinif, kriter=kriter, tta=True)
        va_m_f = dengeli_metrik_hesapla(vy_f, va_p) if uc_sinif else ikili_metrik_hesapla(vy_f, va_p)
        te_m_f = dengeli_metrik_hesapla(ty_f, te_p) if uc_sinif else ikili_metrik_hesapla(ty_f, te_p)
        if uc_sinif:
            w_k = oof_carpan_ara_bf1(vy_f, va_p)
            te_p = te_p * w_k[None, :]
            te_p /= te_p.sum(axis=1, keepdims=True)
        kat_ozeti_yaz("DokuArtikMultimodalMIL", gorev_adi, kat, en_iyi_ep, va_m_f, te_m_f, time.time() - t_kat, uc_sinif=uc_sinif)
        oof_p_l.append(va_p)
        te_p_l.append(te_p)

    return np.concatenate(oof_p_l, axis=0), np.mean(te_p_l, axis=0)


def deney_indeksine_ekle(cikti_kok: Path, en_iyi_mci: pd.Series, en_iyi_3s_k2: pd.Series) -> None:
    indeks_yol = KOK / "adni_egitim" / "cikti" / "DENEY_INDEKSI.md"
    klasor_adi = f"`{cikti_kok.name}/`"
    yeni_satir = (
        f"| {klasor_adi} | Nihai Birlesik (`Deney 8 GM+Kovaryat` + `Deney 7 ADNIMERGE2`) | "
        f"GM+CSF artik + 36 ROI + ADNIMERGE2 + E2E 3ch-MIL FiLM (`sMCI/pMCI`: CV ile secilen `{en_iyi_mci['Yontem']}` OOF AUC `{en_iyi_mci['OOF_AUC']:.4f}`, test AUC `{en_iyi_mci['Test_AUC']:.4f}`, "
        f"`3-sinif K2`: `{en_iyi_3s_k2['Yontem']}` F1 `{en_iyi_3s_k2['Test_F1']:.4f}`) | Tamamlandı |"
    )
    satirlar = indeks_yol.read_text(encoding="utf-8").splitlines()
    guncel = []
    bulundu = False
    for s in satirlar:
        if s.startswith(f"| {klasor_adi}"):
            guncel.append(yeni_satir)
            bulundu = True
        else:
            guncel.append(s)
    if not bulundu:
        son_tablo = max((i for i, s in enumerate(guncel) if s.startswith("| ")), default=len(guncel) - 1)
        guncel.insert(son_tablo + 1, yeni_satir)
    indeks_yol.write_text("\n".join(guncel) + "\n", encoding="utf-8")


def duman_testi() -> None:
    print("== Deney 9 Nihai Multimodal Duman Testi Basliyor ==", flush=True)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "kayitlar").mkdir()
        (td / "kayitlar" / "d.json").write_text("{}", encoding="utf-8")
        eng = False
        try:
            cikti_klasoru_dogrula(td, uzerine_yaz=False)
        except RuntimeError:
            eng = True
        assert eng, "Klasor ezme korumasi calismadi!"
    print("[OK] Izole klasor ezme korumasi dogrulandi", flush=True)

    t55 = np.arange(55, dtype=np.float32)
    t55_f = _tab_flip_roi36_ve_klinik(t55)
    assert np.allclose(t55[16:], t55_f[16:]) and np.allclose(t55_f[0:2], t55[2:4]), "ROI36+klinik flip hatasi!"
    print("[OK] 55-ozellikli L-R ROI takasi + klinik korunumu dogrulandi", flush=True)

    x_10 = torch.randn(2, 10, 3, 160, 160, device=cihaz)
    for uc, tb in [(False, 55), (True, 51)]:
        m_eski = DokuArtikMILModeli(uc_sinif=uc, on_egitimli=False).to(cihaz)
        m_yeni = DokuArtikMultimodalMIL(tab_boyut=tb, uc_sinif=uc, on_egitimli=False).to(cihaz)
        n_akt = agirlik_aktar(m_yeni, m_eski.state_dict())
        assert n_akt > 50, f"Kismi aktarim yetersiz: {n_akt}"
        m_yeni.govde_ac("son_blok")
        tab = torch.randn(2, tb, device=cihaz)
        y = torch.tensor([0, 1], device=cihaz)
        if uc:
            l3, lo = m_yeni(x_10, tab)
            loss = SiralamaDestekliKayip()(l3, lo, y)
        else:
            loss = IkiliYumusakKayip()(m_yeni(x_10, tab), y)
        loss.backward()
        print(f"[OK] DokuArtikMultimodalMIL (uc={uc}, tab={tb}): aktarim={n_akt}, loss={float(loss.item()):.3f}", flush=True)

    vram = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    print(f"[OK] Peak VRAM={vram:.1f} MB", flush=True)
    print("== DENEY 9 DUMAN TESTI BASARILI ==", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Deney 9: GM+Kovaryat + ADNIMERGE2 Nihai Multimodal")
    p.add_argument("--duman_testi", action="store_true")
    p.add_argument("--t1_cache", default=str(VARSAYILAN_T1_CACHE))
    p.add_argument("--gm_cache", default=str(VARSAYILAN_GM_CACHE))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--uzerine_yaz", action="store_true")
    p.add_argument("--epoch", type=int, default=20)
    p.add_argument("--isinma_epoch", type=int, default=4)
    p.add_argument("--sabir", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--tohum", type=int, default=2026)
    args = p.parse_args()

    if args.duman_testi:
        duman_testi()
        return

    cikti_kok = Path(args.cikti)
    cikti_klasoru_dogrula(cikti_kok, uzerine_yaz=args.uzerine_yaz)
    (cikti_kok / "grafikler").mkdir(parents=True, exist_ok=True)
    (cikti_kok / "kayitlar").mkdir(parents=True, exist_ok=True)
    (cikti_kok / "agirliklar").mkdir(parents=True, exist_ok=True)

    tohum_sabitle(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_ad = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    t1_cache, gm_cache = Path(args.t1_cache), Path(args.gm_cache)

    yapilandirma = {
        "tarih": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit_al(),
        "cihaz": str(cihaz),
        "gpu": gpu_ad,
        "argumanlar": vars(args),
    }
    (cikti_kok / "deney_yapilandirma.json").write_text(json.dumps(yapilandirma, ensure_ascii=False, indent=2), encoding="utf-8")

    scn_df = pd.read_csv(t1_cache / "bolme_scn_cad_5kat.csv", encoding="utf-8")
    mci_df = pd.read_csv(t1_cache / "bolme_smci_pmci_5kat.csv", encoding="utf-8")
    uc_df = pd.read_csv(t1_cache / "bolme_714_5kat.csv", encoding="utf-8")
    klinik_df = pd.read_csv(t1_cache / "adnimerge_klinik_714.csv", encoding="utf-8")
    klinik_df["Subject ID"] = klinik_df["Subject ID"].astype(str).str.strip()

    # Asama 1: VBM-SVM + Deney 8 checkpoint inference
    b1 = bolum1_vbm_svm_calistir(scn_df, mci_df, uc_df, t1_cache, gm_cache, tohum=args.tohum)
    d8 = _deney8_checkpoint_cikar(scn_df, mci_df, uc_df, t1_cache, gm_cache, cihaz)

    # Hizali tablolar & Deney 5 / Deney 6 Ham-T1 sinyalleri
    cv_mci = pd.concat([mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_mci = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    cv_orig_mci = mci_df[mci_df["bolum"] == "cv"].copy().reset_index(drop=True)
    kat_idx_mci = pd.concat([cv_orig_mci[cv_orig_mci["val_kat"] == k] for k in range(5)], axis=0).index.to_numpy()
    y_mci_cv = cv_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
    y_mci_te = te_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
    val_kat_mci = cv_mci["val_kat"].to_numpy()

    d6_cv, d6_te = [], []
    for om in V4_OMURGALAR:
        npz6 = np.load(DENEY6_KAYIT / f"{om}_deney6_tahminler.npz")
        assert np.array_equal(npz6["tr_oof_y"].astype(int), y_mci_cv)
        assert np.array_equal(npz6["test_y"].astype(int), y_mci_te)
        d6_cv.extend([_guvenli_logit(npz6["tr_oof_p"]), _guvenli_logit(npz6["zs_cv_p"][kat_idx_mci])])
        d6_te.extend([_guvenli_logit(npz6["tr_te_p"]), _guvenli_logit(npz6["zs_te_p"])])

    d8_mci_cv = np.column_stack([
        _guvenli_logit(b1["zs"]["oof_p"]), _guvenli_logit(b1["dir"]["oof_p"]),
        _guvenli_logit(d8["mci"]["gm3d_zs_cv"]), _guvenli_logit(d8["mci"]["gm3d_tr_cv"]),
        _guvenli_logit(d8["mci"]["mil_zs_cv"]), _guvenli_logit(d8["mci"]["mil_tr_cv"]),
    ])
    d8_mci_te = np.column_stack([
        _guvenli_logit(b1["zs"]["te_p"]), _guvenli_logit(b1["dir"]["te_p"]),
        _guvenli_logit(d8["mci"]["gm3d_zs_te"]), _guvenli_logit(d8["mci"]["gm3d_tr_te"]),
        _guvenli_logit(d8["mci"]["mil_zs_te"]), _guvenli_logit(d8["mci"]["mil_tr_te"]),
    ])
    mri_mci_cv = np.hstack([d8_mci_cv, np.column_stack(d6_cv), d8["mci"]["roi_cv"]])
    mri_mci_te = np.hstack([d8_mci_te, np.column_stack(d6_te), d8["mci"]["roi_te"]])

    k_mci_cv_df = cv_mci[["Subject ID"]].merge(klinik_df[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left")
    k_mci_te_df = te_mci[["Subject ID"]].merge(klinik_df[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left")

    mci_adlar = (
        ["vbm_zs", "vbm_dir", "gm3d_zs", "gm3d_tr", "mil3ch_zs", "mil3ch_tr"]
        + [f"{o}_{t}" for o in V4_OMURGALAR for t in ("tr", "zs")]
        + [f"roi36_res_{i}" for i in range(36)]
    )
    k1_cv, k1_te = k_mci_cv_df[KATMAN1_KOLONLAR].to_numpy(np.float64), k_mci_te_df[KATMAN1_KOLONLAR].to_numpy(np.float64)
    k2_cv = k_mci_cv_df[KATMAN1_KOLONLAR + KATMAN2_KOLONLAR].to_numpy(np.float64)
    k2_te = k_mci_te_df[KATMAN1_KOLONLAR + KATMAN2_KOLONLAR].to_numpy(np.float64)
    k3_cv, k3_te = k_mci_cv_df[TUM_KLINIK_KOLONLAR].to_numpy(np.float64), k_mci_te_df[TUM_KLINIK_KOLONLAR].to_numpy(np.float64)

    print("\n=== ASAMA 2a: sMCI vs pMCI 4-Katmanli Birlesik Multimodal Ablasyon ===", flush=True)
    mci_rows, mci_sakla = [], {}
    for ad, X_c, X_t, cols in [
        ("K0_GM_Kovaryat_Yalniz_MR", mri_mci_cv, mri_mci_te, mci_adlar),
        ("K1_GM_MR_Demo_APOE4", np.hstack([mri_mci_cv, k1_cv]), np.hstack([mri_mci_te, k1_te]), mci_adlar + KATMAN1_KOLONLAR),
        ("K2_GM_MR_Demo_APOE4_NoroPsik", np.hstack([mri_mci_cv, k2_cv]), np.hstack([mri_mci_te, k2_te]), mci_adlar + KATMAN1_KOLONLAR + KATMAN2_KOLONLAR),
        ("K3_GM_Tam_Multimodal", np.hstack([mri_mci_cv, k3_cv]), np.hstack([mri_mci_te, k3_te]), mci_adlar + TUM_KLINIK_KOLONLAR),
        ("Yalniz_Klinik_K2", k2_cv, k2_te, KATMAN1_KOLONLAR + KATMAN2_KOLONLAR),
        ("Yalniz_Klinik_K3", k3_cv, k3_te, TUM_KLINIK_KOLONLAR),
    ]:
        oof_p, te_p, imp_arr = _kat_tablo_egit_degerlendir(X_c, y_mci_cv, val_kat_mci, X_t, y_mci_te, 2, tohum=args.tohum)
        esik = val_esik_bul(y_mci_cv, oof_p)
        om, tm = ikili_metrik_hesapla(y_mci_cv, oof_p, esik), ikili_metrik_hesapla(y_mci_te, te_p, esik)
        mci_rows.append({"Yontem": ad, "OOF_AUC": round(om["auc"], 4), "OOF_BAcc": round(om["bacc"], 4), "Test_AUC": round(tm["auc"], 4), "Test_BAcc": round(tm["bacc"], 4), "Test_F1": round(tm["f1"], 4), "Test_Sens_pMCI": round(tm["sens"], 4), "Test_Spec_sMCI": round(tm["spec"], 4)})
        mci_sakla[ad] = {"oof_p": oof_p, "te_p": te_p, "te_m": tm, "imp": imp_arr, "cols": cols}
        print(f"  [sMCI/pMCI {ad}] OOF AUC={om['auc']:.4f} | Test AUC={tm['auc']:.4f} BAcc={tm['bacc']:.4f} F1={tm['f1']:.4f}", flush=True)

    # 3-Sinif Ablasyon
    cv_uc = pd.concat([uc_df[(uc_df["bolum"] == "cv") & (uc_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_uc = uc_df[uc_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_uc_cv, y_uc_te = cv_uc["label"].map(ETIKET_3SINIF).to_numpy(), te_uc["label"].map(ETIKET_3SINIF).to_numpy()
    val_kat_uc = cv_uc["val_kat"].to_numpy()

    d5_cv, d5_te = [], []
    for om in V4_OMURGALAR:
        npz5 = np.load(DENEY5_KAYIT / f"{om}_v4_tahminler.npz")
        assert np.array_equal(npz5["oof_y"].astype(int), y_uc_cv)
        assert np.array_equal(npz5["test_y"].astype(int), y_uc_te)
        d5_cv.append(_guvenli_logit(npz5["oof_prob"]))
        d5_te.append(_guvenli_logit(npz5["test_prob"]))

    mri_uc_cv = np.hstack([_guvenli_logit(b1["uc"]["oof_p"]), _guvenli_logit(d8["uc"]["gm3d_cv"]), _guvenli_logit(d8["uc"]["mil_cv"]), np.hstack(d5_cv), d8["uc"]["roi_cv"]])
    mri_uc_te = np.hstack([_guvenli_logit(b1["uc"]["te_p"]), _guvenli_logit(d8["uc"]["gm3d_te"]), _guvenli_logit(d8["uc"]["mil_te"]), np.hstack(d5_te), d8["uc"]["roi_te"]])

    k_uc_cv_df = cv_uc[["Subject ID"]].merge(klinik_df[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left")
    k_uc_te_df = te_uc[["Subject ID"]].merge(klinik_df[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left")
    u_k1_c, u_k1_t = k_uc_cv_df[KATMAN1_KOLONLAR].to_numpy(np.float64), k_uc_te_df[KATMAN1_KOLONLAR].to_numpy(np.float64)
    u_k2_c = k_uc_cv_df[KATMAN1_KOLONLAR + KATMAN2_KOLONLAR].to_numpy(np.float64)
    u_k2_t = k_uc_te_df[KATMAN1_KOLONLAR + KATMAN2_KOLONLAR].to_numpy(np.float64)
    u_k3_c, u_k3_t = k_uc_cv_df[TUM_KLINIK_KOLONLAR].to_numpy(np.float64), k_uc_te_df[TUM_KLINIK_KOLONLAR].to_numpy(np.float64)

    print("\n=== ASAMA 2b: CN / MCI / AD 4-Katmanli Birlesik Multimodal Ablasyon ===", flush=True)
    uc_rows, uc_sakla = [], {}
    for ad, X_c, X_t in [
        ("K0_GM_Kovaryat_Yalniz_MR", mri_uc_cv, mri_uc_te),
        ("K1_GM_MR_Demo_APOE4", np.hstack([mri_uc_cv, u_k1_c]), np.hstack([mri_uc_te, u_k1_t])),
        ("K2_GM_MR_Demo_APOE4_NoroPsik", np.hstack([mri_uc_cv, u_k2_c]), np.hstack([mri_uc_te, u_k2_t])),
        ("K3_GM_Tam_Multimodal", np.hstack([mri_uc_cv, u_k3_c]), np.hstack([mri_uc_te, u_k3_t])),
        ("Yalniz_Klinik_K2", u_k2_c, u_k2_t),
        ("Yalniz_Klinik_K3", u_k3_c, u_k3_t),
    ]:
        oof_p, te_p, _ = _kat_tablo_egit_degerlendir(X_c, y_uc_cv, val_kat_uc, X_t, y_uc_te, 3, tohum=args.tohum)
        om, tm = dengeli_metrik_hesapla(y_uc_cv, oof_p), dengeli_metrik_hesapla(y_uc_te, te_p)
        uc_rows.append({"Yontem": ad, "OOF_BF1": round(om["bf1"], 4), "OOF_AUC": round(om["auc"], 4), "Test_F1": round(tm["f1"], 4), "Test_BAcc": round(tm["bacc"], 4), "Test_AUC": round(tm["auc"], 4)})
        uc_sakla[ad] = {"oof_p": oof_p, "te_p": te_p, "te_m": tm}
        print(f"  [3-Sinif {ad}] OOF BF1={om['bf1']:.4f} AUC={om['auc']:.4f} | Test F1={tm['f1']:.4f} BAcc={tm['bacc']:.4f} AUC={tm['auc']:.4f}", flush=True)

    # Asama 3: End-to-End 3-Kanalli + ADNIMERGE2 FiLM CNN
    print("\n=== ASAMA 3: End-to-End 3-Kanalli [GM_res, CSF_res, T1] + ADNIMERGE2 FiLM ===", flush=True)
    scn_only_df = scn_df[scn_df["label"] == "sCN"].copy().reset_index(drop=True)

    e2e_mci_oof, e2e_mci_te = _e2e_multimodal_egit(
        "sMCI_pMCI_K3", cv_mci, te_mci, y_mci_cv, y_mci_te, d8["mci"]["roi_cv"], d8["mci"]["roi_te"],
        klinik_df, TUM_KLINIK_KOLONLAR, t1_cache, gm_cache, cikti_kok, cihaz, False, scn_only_df, "mil3ch_faz1",
        epoch=args.epoch, isinma=args.isinma_epoch, sabir=args.sabir, batch=args.batch, lr=args.lr, tohum=args.tohum + 700,
    )
    esik_e2e = val_esik_bul(y_mci_cv, e2e_mci_oof)
    om_e2e, tm_e2e = ikili_metrik_hesapla(y_mci_cv, e2e_mci_oof, esik_e2e), ikili_metrik_hesapla(y_mci_te, e2e_mci_te, esik_e2e)
    mci_rows.append({"Yontem": "E2E_GM_3chMIL_FiLM_K3", "OOF_AUC": round(om_e2e["auc"], 4), "OOF_BAcc": round(om_e2e["bacc"], 4), "Test_AUC": round(tm_e2e["auc"], 4), "Test_BAcc": round(tm_e2e["bacc"], 4), "Test_F1": round(tm_e2e["f1"], 4), "Test_Sens_pMCI": round(tm_e2e["sens"], 4), "Test_Spec_sMCI": round(tm_e2e["spec"], 4)})
    mci_sakla["E2E_GM_3chMIL_FiLM_K3"] = {"oof_p": e2e_mci_oof, "te_p": e2e_mci_te, "te_m": tm_e2e}

    sup_mci_oof = 0.45 * e2e_mci_oof + 0.55 * mci_sakla["K3_GM_Tam_Multimodal"]["oof_p"]
    sup_mci_te = 0.45 * e2e_mci_te + 0.55 * mci_sakla["K3_GM_Tam_Multimodal"]["te_p"]
    esik_sup = val_esik_bul(y_mci_cv, sup_mci_oof)
    om_sup, tm_sup = ikili_metrik_hesapla(y_mci_cv, sup_mci_oof, esik_sup), ikili_metrik_hesapla(y_mci_te, sup_mci_te, esik_sup)
    mci_rows.append({"Yontem": "Super_Birlesik_E2E_plus_Late_K3", "OOF_AUC": round(om_sup["auc"], 4), "OOF_BAcc": round(om_sup["bacc"], 4), "Test_AUC": round(tm_sup["auc"], 4), "Test_BAcc": round(tm_sup["bacc"], 4), "Test_F1": round(tm_sup["f1"], 4), "Test_Sens_pMCI": round(tm_sup["sens"], 4), "Test_Spec_sMCI": round(tm_sup["spec"], 4)})
    mci_sakla["Super_Birlesik_E2E_plus_Late_K3"] = {"oof_p": sup_mci_oof, "te_p": sup_mci_te, "te_m": tm_sup}

    # 3-Sinif K2 (tani-sizintisiz) E2E FiLM
    k2_kolonlar = KATMAN1_KOLONLAR + KATMAN2_KOLONLAR
    e2e_uc_oof, e2e_uc_te = _e2e_multimodal_egit(
        "3Sinif_K2", cv_uc, te_uc, y_uc_cv, y_uc_te, d8["uc"]["roi_cv"], d8["uc"]["roi_te"],
        klinik_df, k2_kolonlar, t1_cache, gm_cache, cikti_kok, cihaz, True, None, "mil3ch_3sinif",
        epoch=args.epoch, isinma=args.isinma_epoch, sabir=args.sabir, batch=args.batch, lr=args.lr, tohum=args.tohum + 800,
    )
    om_u_e2e, tm_u_e2e = dengeli_metrik_hesapla(y_uc_cv, e2e_uc_oof), dengeli_metrik_hesapla(y_uc_te, e2e_uc_te)
    uc_rows.append({"Yontem": "E2E_GM_3chMIL_FiLM_K2", "OOF_BF1": round(om_u_e2e["bf1"], 4), "OOF_AUC": round(om_u_e2e["auc"], 4), "Test_F1": round(tm_u_e2e["f1"], 4), "Test_BAcc": round(tm_u_e2e["bacc"], 4), "Test_AUC": round(tm_u_e2e["auc"], 4)})

    sup_uc_oof = 0.45 * e2e_uc_oof + 0.55 * uc_sakla["K2_GM_MR_Demo_APOE4_NoroPsik"]["oof_p"]
    sup_uc_te = 0.45 * e2e_uc_te + 0.55 * uc_sakla["K2_GM_MR_Demo_APOE4_NoroPsik"]["te_p"]
    om_u_sup, tm_u_sup = dengeli_metrik_hesapla(y_uc_cv, sup_uc_oof), dengeli_metrik_hesapla(y_uc_te, sup_uc_te)
    uc_rows.append({"Yontem": "Super_Birlesik_K2_E2E_plus_Late", "OOF_BF1": round(om_u_sup["bf1"], 4), "OOF_AUC": round(om_u_sup["auc"], 4), "Test_F1": round(tm_u_sup["f1"], 4), "Test_BAcc": round(tm_u_sup["bacc"], 4), "Test_AUC": round(tm_u_sup["auc"], 4)})

    # Grafikler
    k3_info = mci_sakla["K3_GM_Tam_Multimodal"]
    imp_df = pd.DataFrame({"ozellik": k3_info["cols"], "onem": k3_info["imp"]}).sort_values("onem", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    sns.barplot(data=imp_df, x="onem", y="ozellik", color="#2b6cb0", ax=ax)
    ax.set_title("Deney 9 (sMCI vs pMCI K3) — LightGBM Ilk 15 Ozellik Onemi")
    ax.set_xlabel("Ortalama Onem (5-Kat)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney9_ozellik_onemi_smci_pmci.png", dpi=135)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    for k in ["K0_GM_Kovaryat_Yalniz_MR", "K1_GM_MR_Demo_APOE4", "K2_GM_MR_Demo_APOE4_NoroPsik", "K3_GM_Tam_Multimodal", "E2E_GM_3chMIL_FiLM_K3", "Super_Birlesik_E2E_plus_Late_K3"]:
        fpr, tpr, _ = roc_curve(y_mci_te, mci_sakla[k]["te_p"])
        ax.plot(fpr, tpr, lw=1.8, label=f"{k} (AUC={roc_auc_score(y_mci_te, mci_sakla[k]['te_p']):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("1 - Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("Deney 9: sMCI vs pMCI Nihai Multimodal ROC (Test N=40)")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney9_smci_pmci_roc.png", dpi=135)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(np.array(tm_u_sup["cm"]), annot=True, fmt="d", cmap="Blues", xticklabels=["CN", "MCI", "AD"], yticklabels=["CN", "MCI", "AD"], ax=ax)
    ax.set_title(f"Deney 9 K2 Super Birlesik CM (F1={tm_u_sup['f1']:.3f}, AUC={tm_u_sup['auc']:.3f})")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney9_3sinif_cm_k2.png", dpi=135)
    plt.close(fig)

    mci_df_tab, uc_df_tab = pd.DataFrame(mci_rows), pd.DataFrame(uc_rows)
    mci_df_tab.to_csv(cikti_kok / "karsilastirma_tablosu_deney9_smci_pmci.csv", index=False, encoding="utf-8")
    uc_df_tab.to_csv(cikti_kok / "karsilastirma_tablosu_deney9_3sinif.csv", index=False, encoding="utf-8")
    (cikti_kok / "kayitlar" / "deney9_tum_sonuclar.json").write_text(
        json.dumps({"smci_pmci": mci_rows, "uc_sinif": uc_rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        cikti_kok / "kayitlar" / "deney9_tahminler.npz",
        mci_y_te=y_mci_te, mci_sup_te=sup_mci_te, mci_k3_te=mci_sakla["K3_GM_Tam_Multimodal"]["te_p"],
        uc_y_te=y_uc_te, uc_sup_k2_te=sup_uc_te,
    )

    def _md_tab(d: pd.DataFrame) -> list[str]:
        cols = list(d.columns)
        return ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"] + [
            "| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in d.iterrows()
        ]

    # PROTOKOL K2: baslik satiri test skoruna gore degil, capraz dogrulama (OOF) skoruna gore secilir.
    en_iyi_mci = mci_df_tab.sort_values(["OOF_AUC", "OOF_BAcc"], ascending=False).iloc[0]
    k2_adaylar = uc_df_tab[uc_df_tab["Yontem"].str.contains("K2") & (~uc_df_tab["Yontem"].str.startswith("Yalniz"))]
    en_iyi_3s_k2 = k2_adaylar.sort_values(["OOF_BF1", "OOF_AUC"], ascending=False).iloc[0]

    md = [
        "# Deney 9 — `Deney 8 (GM+Kovaryat)` + `Deney 7 (ADNIMERGE2)` Nihai Multimodal Raporu",
        "",
        f"- **Tarih / Commit:** `{yapilandirma['tarih']}` | `{yapilandirma['git_commit']}` | `{gpu_ad}`",
        "- **Bilesenler:** Bayesyen GM+CSF artigi + 36 ROI_res + Ham-T1 sinyalleri + `ADNIMERGE2` (`ADSL.rda`) + E2E 3-Kanalli FiLM CNN.",
        "",
        "## 1. `sMCI` vs `pMCI` (242 CV / 40 Kilitli Test)",
        "",
        *_md_tab(mci_df_tab),
        "",
        "## 2. `CN / MCI / AD` 3-Sınıflı (624 CV / 90 Kilitli Test)",
        "",
        *_md_tab(uc_df_tab),
    ]
    rapor_yol = cikti_kok / "SONUC_RAPORU_deney9_gm_multimodal.md"
    rapor_yol.write_text("\n".join(md) + "\n", encoding="utf-8")
    deney_indeksine_ekle(cikti_kok, en_iyi_mci, en_iyi_3s_k2)
    print(f"\n[TAMAMLANDI] Deney 9 Rapor -> {rapor_yol}", flush=True)


if __name__ == "__main__":
    main()
