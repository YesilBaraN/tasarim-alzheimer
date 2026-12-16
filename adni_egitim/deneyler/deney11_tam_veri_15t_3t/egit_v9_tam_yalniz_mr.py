# -*- coding: utf-8 -*-
"""
egit_v9_tam_yalniz_mr.py — Deney 11 (Bolum A):
Genisletilmis 1.5T + 3.0T (N>=2162) birlesik veriyle Yalniz-MR egitimi:
  - KovaryatArtikModeliV2: Z = [1, Age, Sex, TIV, GE, Philips, is_3T]
  - Modeller:
      1) VBM_GM_Artik_SVM (PCA + Linear SVM + LogReg + 36 ROI LGBM)
      2) GMResAtt3D (3B ResNet + SE + Uzamsal Dikkat)
      3) MIL_3Kanal_ResNet50 (10 hipokampal/triplanar kesit, [GM_res, CSF_res, T1])
      4) MIL_3Kanal_Transformer (Ablasyon: 2-katmanli Kesitler-Arasi Transformer / M3T mantigi)
      5) Yalniz_MR_4Model_Topluluk
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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

from adni_egitim.ortak.bolme_ve_veri import _uc_boyut_cutout, _uc_boyut_otele  # noqa: E402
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
from adni_egitim.deneyler.deney8_gm_kovaryat_v6.egit_v7_gm_kovaryat import (  # noqa: E402
    DokuArtikMILModeli,
    GM3BVeriSeti,
    GMResAtt3D,
    _eval_3d,
    _hacimden_10_kesit,
    _uretici_kod,
)
from adni_egitim.deneyler.deney10_3t_dis_test.dis_test_3t import (  # noqa: E402
    _dosya_yollari_bul,
    _vol_ds_kanal_10kesit,
    hafif_yukle,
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


class KovaryatArtikModeliV2:
    """
    1.5T + 3.0T birlesik veri icin CN kovaryat artigi:
    Z = [1, (Age-75)/10, Sex_M, (TIV-mu)/sd, is_GE, is_Philips, is_3T]
    """

    def __init__(self, lam: float = 2.0):
        self.lam = float(lam)
        self.tiv_mean = 0.38
        self.tiv_std = 0.03
        self.B: np.ndarray | None = None

    def tasarim_matrisi(self, df: pd.DataFrame, tiv_arr: np.ndarray, fit_tiv: bool = False) -> np.ndarray:
        if fit_tiv:
            self.tiv_mean = float(np.mean(tiv_arr))
            self.tiv_std = max(float(np.std(tiv_arr)), 1e-4)
        age = (pd.to_numeric(df["Age"], errors="coerce").fillna(75.0).to_numpy(dtype=np.float64) - 75.0) / 10.0
        sex = np.array([1.0 if str(s).strip().upper().startswith("M") else 0.0 for s in df["Sex"]], dtype=np.float64)
        tiv = (tiv_arr.astype(np.float64) - self.tiv_mean) / self.tiv_std
        ge = np.array([_uretici_kod(v)[0] for v in df["vendor"]], dtype=np.float64)
        ph = np.array([_uretici_kod(v)[1] for v in df["vendor"]], dtype=np.float64)
        is_3t = np.array([1.0 if "3" in str(f) else 0.0 for f in df["field"]], dtype=np.float64)
        return np.column_stack([np.ones(len(df)), age, sex, tiv, ge, ph, is_3t])

    def fit(self, Y_cn: np.ndarray, df_cn: pd.DataFrame, tiv_cn: np.ndarray) -> None:
        Z = self.tasarim_matrisi(df_cn, tiv_cn, fit_tiv=True)
        reg = np.eye(Z.shape[1], dtype=np.float64) * self.lam
        reg[0, 0] = 0.0
        self.B = np.linalg.solve(Z.T @ Z + reg, Z.T @ Y_cn.astype(np.float64))

    def transform(self, Y: np.ndarray, df: pd.DataFrame, tiv_arr: np.ndarray, chunk: int = 256) -> np.ndarray:
        assert self.B is not None
        Z = self.tasarim_matrisi(df, tiv_arr, fit_tiv=False).astype(np.float32)
        B = self.B.astype(np.float32)
        out = np.empty(Y.shape, dtype=np.float32)
        for bas in range(0, len(Y), chunk):
            bit = min(bas + chunk, len(Y))
            out[bas:bit] = Y[bas:bit].astype(np.float32) - Z[bas:bit] @ B
        return out


class DokuArtikMILTransformer(DokuArtikMILModeli):
    """Ablasyon: DokuArtikMILModeli + 2-katmanli Kesitler-Arasi Transformer (M3T mantigi)."""

    def __init__(self, uc_sinif: bool = False, on_egitimli: bool = True):
        super().__init__(uc_sinif=uc_sinif, on_egitimli=on_egitimli)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=192,
            nhead=4,
            dim_feedforward=384,
            dropout=0.20,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.kesit_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)

    def forward(self, x_in: torch.Tensor):
        b = x_in.size(0)
        if x_in.ndim == 5 and x_in.shape[1] == 10:
            yigin = x_in.reshape(b * 10, 3, 160, 160).float()
            yigin = torch.clamp((yigin + 2.5) / 5.0, 0.0, 1.0)
            yigin = (yigin - self.img_mean) / self.img_std
        else:
            yigin = self._kesitler(x_in)
        f = self.kesit_proj(self.govde(yigin).view(b, 10, -1)) + self.konum_emb
        f = self.kesit_transformer(f)
        att = torch.softmax(self.att_w(self.att_V(f) * self.att_U(f)).squeeze(-1).float(), dim=1).to(f.dtype).unsqueeze(-1)
        oz = self.kafa(torch.sum(att * f, dim=1))
        if self.uc_sinif:
            return self.sinif_baslik(oz), self.sira_baslik(oz)
        return self.ikili_baslik(oz).squeeze(-1)


def _topla(df_in: pd.DataFrame, t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path):
    vols = np.stack([hafif_yukle(str(s), t1_714, gm_714, t1_3t, gm_3t)["vol_ds"].astype(np.float32) for s in df_in["Subject ID"]], axis=0)
    rois = np.stack([hafif_yukle(str(s), t1_714, gm_714, t1_3t, gm_3t)["roi36"] for s in df_in["Subject ID"]], axis=0)
    tivs = np.array([hafif_yukle(str(s), t1_714, gm_714, t1_3t, gm_3t)["tiv_proxy"] for s in df_in["Subject ID"]], dtype=np.float32)
    return vols, rois, tivs


def _kat_kovaryat_hazirla_v2(
    tr_df: pd.DataFrame, va_df: pd.DataFrame, te_df: pd.DataFrame,
    cn_ref_df: pd.DataFrame | None,
    t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path,
):
    tr_v, tr_r, tr_t = _topla(tr_df, t1_714, gm_714, t1_3t, gm_3t)
    va_v, va_r, va_t = _topla(va_df, t1_714, gm_714, t1_3t, gm_3t)
    te_v, te_r, te_t = _topla(te_df, t1_714, gm_714, t1_3t, gm_3t) if len(te_df) > 0 else (None, None, None)

    if cn_ref_df is not None:
        cn_v, cn_r, cn_t = _topla(cn_ref_df, t1_714, gm_714, t1_3t, gm_3t)
        cn_fit = cn_ref_df
    else:
        cn_m = tr_df["label"].isin(["CN", "sCN"]).to_numpy()
        cn_v, cn_r, cn_t = tr_v[cn_m], tr_r[cn_m], tr_t[cn_m]
        cn_fit = tr_df.loc[cn_m].reset_index(drop=True)

    km_vol = KovaryatArtikModeliV2(lam=2.0)
    km_vol.fit(cn_v.reshape(len(cn_v), -1), cn_fit, cn_t)
    km_roi = KovaryatArtikModeliV2(lam=2.0)
    km_roi.fit(cn_r, cn_fit, cn_t)

    tr_vr = km_vol.transform(tr_v.reshape(len(tr_df), -1), tr_df, tr_t).reshape(tr_v.shape)
    va_vr = km_vol.transform(va_v.reshape(len(va_df), -1), va_df, va_t).reshape(va_v.shape)
    km = tr_vr.mean(axis=(0, 2, 3, 4), keepdims=True)
    ks = np.maximum(tr_vr.std(axis=(0, 2, 3, 4), keepdims=True), 1e-4)

    out_tr = {"vol": (tr_vr - km) / ks, "roi": km_roi.transform(tr_r, tr_df, tr_t), "raw_vol": tr_vr}
    out_va = {"vol": (va_vr - km) / ks, "roi": km_roi.transform(va_r, va_df, va_t), "raw_vol": va_vr}
    out_te = {}
    if te_v is not None:
        te_vr = km_vol.transform(te_v.reshape(len(te_df), -1), te_df, te_t).reshape(te_v.shape)
        out_te = {"vol": (te_vr - km) / ks, "roi": km_roi.transform(te_r, te_df, te_t), "raw_vol": te_vr}
    return out_tr, out_va, out_te


class HafifMILVeriSeti(Dataset):
    """(N, 10, 3, 160, 160) float16 tensordan RAM-dostu veri seti."""

    def __init__(self, x10: torch.Tensor, y: np.ndarray, egitim: bool = False, tohum: int = 2026):
        self.x10 = x10
        self.y = y.astype(np.int64)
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
        x = self.x10[idx].clone()
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.5:
                x = torch.flip(x, dims=[-1])
                x[[7, 8, 9]] = x[[9, 8, 7]]
            if rng.random() < 0.4:
                x = x + torch.randn_like(x) * 0.03
        return x, int(self.y[idx])


def _mil_fit_km_v2(cn_df: pd.DataFrame, t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path):
    vols, _, tivs = _topla(cn_df, t1_714, gm_714, t1_3t, gm_3t)
    km_g = KovaryatArtikModeliV2(lam=2.0); km_g.fit(vols[:, 0].reshape(len(cn_df), -1), cn_df, tivs)
    km_c = KovaryatArtikModeliV2(lam=2.0); km_c.fit(vols[:, 1].reshape(len(cn_df), -1), cn_df, tivs)
    gr = km_g.transform(vols[:, 0].reshape(len(cn_df), -1), cn_df, tivs)
    cr = km_c.transform(vols[:, 1].reshape(len(cn_df), -1), cn_df, tivs)
    return km_g, km_c, (float(gr.mean()), max(float(gr.std()), 1e-4), float(cr.mean()), max(float(cr.std()), 1e-4))


_T1_10KESIT_CACHE: dict[str, torch.Tensor] = {}


def _t1_10kesit_getir(sid: str, t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path) -> torch.Tensor:
    t = _T1_10KESIT_CACHE.get(sid)
    if t is not None:
        return t
    t1_yol, _ = _dosya_yollari_bul(sid, t1_714, gm_714, t1_3t, gm_3t)
    t1 = torch.from_numpy(np.load(t1_yol).astype(np.float32))[None, None]
    _, _, d, h, w = t1.shape
    sl = []
    for r in [0.38, 0.45, 0.52, 0.59]:
        y = round(r * (h - 1))
        sl.append(torch.nn.functional.interpolate(t1[:, :, 14:78, y, 12:84], size=(160, 160), mode="bilinear", align_corners=False))
    for r in [0.32, 0.45, 0.58]:
        z = round(r * (d - 1))
        sl.append(torch.nn.functional.interpolate(t1[:, :, z, :, :], size=(160, 160), mode="bilinear", align_corners=False))
    for r in [0.32, 0.50, 0.68]:
        xi = round(r * (w - 1))
        sl.append(torch.nn.functional.interpolate(t1[:, :, :, :, xi], size=(160, 160), mode="bilinear", align_corners=False))
    t = torch.cat(sl, dim=1)[0].to(torch.float16)  # (10, 160, 160) ~512 KB/denek
    _T1_10KESIT_CACHE[sid] = t
    return t


def _mil_10kesit_topla(
    df_in: pd.DataFrame,
    km_g: KovaryatArtikModeliV2, km_c: KovaryatArtikModeliV2,
    stats: tuple[float, float, float, float],
    t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path,
) -> torch.Tensor:
    vols, _, tivs = _topla(df_in, t1_714, gm_714, t1_3t, gm_3t)
    g_m, g_s, c_m, c_s = stats
    g_res = km_g.transform(vols[:, 0].reshape(len(df_in), -1), df_in, tivs).reshape(len(df_in), 48, 56, 48)
    c_res = km_c.transform(vols[:, 1].reshape(len(df_in), -1), df_in, tivs).reshape(len(df_in), 48, 56, 48)
    g10 = _vol_ds_kanal_10kesit((g_res - g_m) / g_s)
    c10 = _vol_ds_kanal_10kesit((c_res - c_m) / c_s)
    t1_10 = torch.stack([_t1_10kesit_getir(str(s), t1_714, gm_714, t1_3t, gm_3t) for s in df_in["Subject ID"]], dim=0)
    return torch.stack([g10, c10, t1_10], dim=2)  # (N, 10, 3, 160, 160) float16


def _egit_3d_kat(
    tr_v: np.ndarray, tr_y: np.ndarray, va_v: np.ndarray, va_y: np.ndarray,
    te_v: np.ndarray | None, te_y: np.ndarray | None,
    uc_sinif: bool, cihaz: torch.device, ckpt_yol: Path,
    epoch: int = 24, sabir: int = 7, batch: int = 16, lr: float = 5e-4,
    tohum: int = 2026, baslangic_ckpt: Path | None = None,
    faz_adi: str = "GM3D", kat_no: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    tr_ds = GM3BVeriSeti(tr_v, tr_y, egitim=True, tohum=tohum)
    va_ds = GM3BVeriSeti(va_v, va_y, egitim=False, tohum=tohum)
    smp = DengeliEpochOrnekleyici(tr_y, tohum=tohum) if uc_sinif else DengeliIkiliOrnekleyici(tr_y, tohum=tohum)
    tr_dl = DataLoader(tr_ds, batch_size=batch, sampler=smp, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=batch * 2, shuffle=False, num_workers=0)
    te_dl = DataLoader(GM3BVeriSeti(te_v, te_y, egitim=False), batch_size=batch * 2, shuffle=False) if te_v is not None else None

    model = GMResAtt3D(uc_sinif=uc_sinif).to(cihaz)
    ok_flag = ckpt_yol.with_suffix(".ok")
    if ckpt_yol.exists() and ok_flag.exists():
        model.load_state_dict(torch.load(ckpt_yol, map_location=cihaz, weights_only=False)["model"])
        _, _, va_p = _eval_3d(model, va_dl, cihaz, uc_sinif, kriter=None, tta=True)
        te_p = _eval_3d(model, te_dl, cihaz, uc_sinif, kriter=None, tta=True)[2] if te_dl is not None else None
        print(f"  [RESUME] {faz_adi} kat {kat_no} mevcut -> TTA degerlendirildi.", flush=True)
        return va_p, te_p

    if baslangic_ckpt is not None and baslangic_ckpt.exists():
        agirlik_aktar(model, torch.load(baslangic_ckpt, map_location=cihaz, weights_only=False)["model"])

    kriter = SiralamaDestekliKayip() if uc_sinif else IkiliYumusakKayip(eps=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch, 1))
    amp = _amp_scaler(cihaz)
    ema = ModelEMA(model, decay=0.990)

    en_iyi, en_iyi_ep, sayac = -1e9, 1, 0
    en_iyi_va_m, en_iyi_te_m = {}, None
    ckpt_yol.parent.mkdir(parents=True, exist_ok=True)
    kat_basligi_yaz("GMResAtt3D", faz_adi, kat_no, len(tr_ds), len(va_ds), len(te_v) if te_v is not None else 0)
    t_kat = time.time()

    for ep in range(1, epoch + 1):
        ep_bas = time.time()
        model.train()
        tr_top, tr_n, tr_ys, tr_ps = 0.0, 0, [], []
        for x, y in tr_dl:
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                out = model(x)
                loss = kriter(out[0], out[1], y) if uc_sinif else kriter(out, y)
            amp.scale(loss).backward()
            amp.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp.step(opt)
            amp.update()
            ema.guncelle(model)
            tr_top += float(loss.item()) * x.size(0)
            tr_n += x.size(0)
            tr_ys.append(y.detach().cpu().numpy())
            tr_ps.append(birlesik_olasilik(out[0].detach(), out[1].detach()).cpu().numpy() if uc_sinif else torch.sigmoid(out.detach().float()).cpu().numpy())
        sched.step()

        tr_loss = tr_top / max(tr_n, 1)
        tr_m = dengeli_metrik_hesapla(np.concatenate(tr_ys), np.concatenate(tr_ps)) if uc_sinif else ikili_metrik_hesapla(np.concatenate(tr_ys), np.concatenate(tr_ps))
        va_loss, vy, vp = _eval_3d(ema.ema, va_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
        va_m = dengeli_metrik_hesapla(vy, vp) if uc_sinif else ikili_metrik_hesapla(vy, vp)
        te_loss, te_m = None, None
        if te_dl is not None:
            te_loss, ty, tp = _eval_3d(ema.ema, te_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
            te_m = dengeli_metrik_hesapla(ty, tp) if uc_sinif else ikili_metrik_hesapla(ty, tp)

        skor = (va_m["bf1"] + 1e-3 * (va_m["auc"] if np.isfinite(va_m["auc"]) else 0.0)) if uc_sinif else ((va_m["auc"] if np.isfinite(va_m["auc"]) else 0.5) + 0.05 * va_m["bacc"])
        en_iyi_mi = skor > en_iyi
        if en_iyi_mi:
            en_iyi, en_iyi_ep, sayac = skor, ep, 0
            en_iyi_va_m, en_iyi_te_m = va_m, te_m
            torch.save({"model": ema.ema.state_dict(), "epoch": ep, "skor": float(skor)}, ckpt_yol)
        else:
            sayac += 1

        epoch_satiri_yaz(ep, epoch, tr_loss, tr_m, va_loss, va_m, te_loss, te_m, time.time() - ep_bas, en_iyi_mi, uc_sinif)
        if sayac >= sabir:
            early_stop_yaz(ep, sabir, en_iyi_ep, en_iyi)
            break

    model.load_state_dict(torch.load(ckpt_yol, map_location=cihaz, weights_only=False)["model"])
    ok_flag.write_text("ok", encoding="utf-8")
    _, _, va_p = _eval_3d(model, va_dl, cihaz, uc_sinif, kriter=None, tta=True)
    te_p = _eval_3d(model, te_dl, cihaz, uc_sinif, kriter=None, tta=True)[2] if te_dl is not None else None
    kat_ozeti_yaz("GMResAtt3D", faz_adi, kat_no, en_iyi_ep, en_iyi_va_m, en_iyi_te_m, time.time() - t_kat, uc_sinif=uc_sinif)
    return va_p, te_p


def _egit_mil_kat_v2(
    model_cls, model_adi: str,
    x_tr: torch.Tensor, tr_y: np.ndarray,
    x_va: torch.Tensor, va_y: np.ndarray,
    x_te: torch.Tensor | None, te_y: np.ndarray | None,
    uc_sinif: bool, cihaz: torch.device, ckpt_yol: Path,
    epoch: int = 20, isinma: int = 3, sabir: int = 6, batch: int = 12, lr: float = 1.5e-4,
    tohum: int = 2026, baslangic_ckpt: Path | None = None,
    faz_adi: str = "MIL3ch", kat_no: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    tr_ds = HafifMILVeriSeti(x_tr, tr_y, egitim=True, tohum=tohum)
    va_ds = HafifMILVeriSeti(x_va, va_y, egitim=False, tohum=tohum)
    smp = DengeliEpochOrnekleyici(tr_y, tohum=tohum) if uc_sinif else DengeliIkiliOrnekleyici(tr_y, tohum=tohum)
    tr_dl = DataLoader(tr_ds, batch_size=batch, sampler=smp, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=batch * 2, shuffle=False, num_workers=0)
    te_dl = DataLoader(HafifMILVeriSeti(x_te, te_y, egitim=False), batch_size=batch * 2, shuffle=False) if x_te is not None else None

    model = model_cls(uc_sinif=uc_sinif, on_egitimli=True).to(cihaz)
    ok_flag = ckpt_yol.with_suffix(".ok")
    if ckpt_yol.exists() and ok_flag.exists():
        model.load_state_dict(torch.load(ckpt_yol, map_location=cihaz, weights_only=False)["model"])
        _, _, va_p = _eval_3d(model, va_dl, cihaz, uc_sinif, kriter=None, tta=True)
        te_p = _eval_3d(model, te_dl, cihaz, uc_sinif, kriter=None, tta=True)[2] if te_dl is not None else None
        print(f"  [RESUME] {model_adi} {faz_adi} kat {kat_no} mevcut -> TTA degerlendirildi.", flush=True)
        return va_p, te_p

    if baslangic_ckpt is not None and baslangic_ckpt.exists():
        agirlik_aktar(model, torch.load(baslangic_ckpt, map_location=cihaz, weights_only=False)["model"])

    kriter = SiralamaDestekliKayip() if uc_sinif else IkiliYumusakKayip(eps=0.05)
    model.govde_ac("donuk" if isinma > 0 else "son_blok")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch, 1))
    amp = _amp_scaler(cihaz)
    ema = None

    en_iyi, en_iyi_ep, sayac = -1e9, 1, 0
    en_iyi_va_m, en_iyi_te_m = {}, None
    ckpt_yol.parent.mkdir(parents=True, exist_ok=True)
    kat_basligi_yaz(model_adi, faz_adi, kat_no, len(tr_ds), len(va_ds), len(x_te) if x_te is not None else 0)
    t_kat = time.time()

    for ep in range(1, epoch + 1):
        ep_bas = time.time()
        if isinma > 0 and ep == isinma + 1:
            model.govde_ac("son_blok")
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr * 0.5, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch - isinma, 1))
            ema = ModelEMA(model, decay=0.990)

        model.train()
        tr_top, tr_n, tr_ys, tr_ps = 0.0, 0, [], []
        for x, y in tr_dl:
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                out = model(x)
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
        va_loss, vy, vp = _eval_3d(em, va_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
        va_m = dengeli_metrik_hesapla(vy, vp) if uc_sinif else ikili_metrik_hesapla(vy, vp)
        te_loss, te_m = None, None
        if te_dl is not None:
            te_loss, ty, tp = _eval_3d(em, te_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
            te_m = dengeli_metrik_hesapla(ty, tp) if uc_sinif else ikili_metrik_hesapla(ty, tp)

        skor = (va_m["bf1"] + 1e-3 * (va_m["auc"] if np.isfinite(va_m["auc"]) else 0.0)) if uc_sinif else ((va_m["auc"] if np.isfinite(va_m["auc"]) else 0.5) + 0.05 * va_m["bacc"])
        en_iyi_mi = skor > en_iyi
        if en_iyi_mi:
            en_iyi, en_iyi_ep, sayac = skor, ep, 0
            en_iyi_va_m, en_iyi_te_m = va_m, te_m
            torch.save({"model": em.state_dict(), "epoch": ep, "skor": float(skor)}, ckpt_yol)
        else:
            sayac += 1

        epoch_satiri_yaz(ep, epoch, tr_loss, tr_m, va_loss, va_m, te_loss, te_m, time.time() - ep_bas, en_iyi_mi, uc_sinif)
        if sayac >= sabir:
            early_stop_yaz(ep, sabir, en_iyi_ep, en_iyi)
            break

    model.load_state_dict(torch.load(ckpt_yol, map_location=cihaz, weights_only=False)["model"])
    ok_flag.write_text("ok", encoding="utf-8")
    _, _, va_p = _eval_3d(model, va_dl, cihaz, uc_sinif, kriter=None, tta=True)
    te_p = _eval_3d(model, te_dl, cihaz, uc_sinif, kriter=None, tta=True)[2] if te_dl is not None else None
    kat_ozeti_yaz(model_adi, faz_adi, kat_no, en_iyi_ep, en_iyi_va_m, en_iyi_te_m, time.time() - t_kat, uc_sinif=uc_sinif)
    return va_p, te_p


def main() -> None:
    p = argparse.ArgumentParser(description="Deney 11 Bolum A: 1.5T+3.0T Yalniz-MR Egitimi")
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
    if (cikti_kok / "kayitlar" / "deney11_yalniz_mr_tahminler.npz").exists() and not args.uzerine_yaz:
        raise RuntimeError(f"Deney 11 Yalniz-MR ciktilari zaten mevcut: {cikti_kok}")
    (cikti_kok / "grafikler").mkdir(parents=True, exist_ok=True)
    (cikti_kok / "kayitlar").mkdir(parents=True, exist_ok=True)
    (cikti_kok / "agirliklar").mkdir(parents=True, exist_ok=True)

    tohum_sabitle(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cihaz.type == "cuda":
        _ = torch.zeros(1, device=cihaz)
    t1_714, gm_714 = Path(args.t1_714), Path(args.gm_714)
    t1_3t, gm_3t = Path(args.t1_3t), Path(args.gm_3t)

    scn_df = pd.read_csv(t1_3t / "bolme_tam_scn_cad_5kat.csv", encoding="utf-8")
    mci_df = pd.read_csv(t1_3t / "bolme_tam_smci_pmci_5kat.csv", encoding="utf-8")
    uc_df = pd.read_csv(t1_3t / "bolme_tam_3sinif_5kat.csv", encoding="utf-8")

    scn_only = scn_df[scn_df["label"] == "sCN"].copy().reset_index(drop=True)
    cv_mci = pd.concat([mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_mci = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_mci_cv = cv_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
    y_mci_te = te_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()

    cv_uc = pd.concat([uc_df[(uc_df["bolum"] == "cv") & (uc_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_uc = uc_df[uc_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_uc_cv = cv_uc["label"].map(ETIKET_3SINIF).to_numpy()
    y_uc_te = te_uc["label"].map(ETIKET_3SINIF).to_numpy()

    # ================= 1. VBM-SVM + 36 ROI =================
    vbm_ara_yol = cikti_kok / "kayitlar" / "deney11_vbm_ara.npz"
    if vbm_ara_yol.exists():
        va = np.load(vbm_ara_yol, allow_pickle=True)
        vbm_scn_m = json.loads(str(va["vbm_scn_m"]))
        vbm_zs_oof, vbm_zs_te = va["vbm_zs_oof"], va["vbm_zs_te"]
        vbm_har_oof, vbm_har_te = va["vbm_har_oof"], va["vbm_har_te"]
        vbm_uc_oof, vbm_uc_te = va["vbm_uc_oof"], va["vbm_uc_te"]
        print("\n=== [1/4] VBM_GM_Artik_SVM (onbellekten yuklendi) ===", flush=True)
    else:
        print("\n=== [1/4] VBM_GM_Artik_SVM (1.5T+3.0T, is_3T kovaryat) ===", flush=True)
        # 1a. sCN/cAD & ZeroShot sMCI/pMCI
        f1_y, f1_p, zs_cv_l, zs_te_l = [], [], [], []
        for kat in range(5):
            tr_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] != kat)].reset_index(drop=True)
            va_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] == kat)].reset_index(drop=True)
            y_tr = tr_df["label"].map({"sCN": 0, "cAD": 1}).to_numpy()
            y_va = va_df["label"].map({"sCN": 0, "cAD": 1}).to_numpy()
            o_tr, o_va, _ = _kat_kovaryat_hazirla_v2(tr_df, va_df, pd.DataFrame(), None, t1_714, gm_714, t1_3t, gm_3t)
            _, o_mc, o_mt = _kat_kovaryat_hazirla_v2(tr_df, cv_mci, te_mci, tr_df[tr_df["label"] == "sCN"].reset_index(drop=True), t1_714, gm_714, t1_3t, gm_3t)
            mv = (np.abs(o_tr["raw_vol"]).mean(axis=0) > 0.012).ravel()
            pca = PCA(n_components=min(150, len(tr_df) - 1), random_state=args.tohum + kat)
            sc_v = StandardScaler()
            Z_tr = sc_v.fit_transform(pca.fit_transform(o_tr["vol"].reshape(len(tr_df), -1)[:, mv]))
            Z_va = sc_v.transform(pca.transform(o_va["vol"].reshape(len(va_df), -1)[:, mv]))
            Z_mc = sc_v.transform(pca.transform(o_mc["vol"].reshape(len(cv_mci), -1)[:, mv]))
            Z_mt = sc_v.transform(pca.transform(o_mt["vol"].reshape(len(te_mci), -1)[:, mv]))
            sc_r = StandardScaler()
            R_tr, R_va, R_mc, R_mt = sc_r.fit_transform(o_tr["roi"]), sc_r.transform(o_va["roi"]), sc_r.transform(o_mc["roi"]), sc_r.transform(o_mt["roi"])
            svm = SVC(kernel="linear", C=0.04, probability=True, class_weight="balanced", random_state=args.tohum + kat).fit(Z_tr, y_tr)
            lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=args.tohum + kat).fit(R_tr, y_tr)
            f1_y.append(y_va); f1_p.append(0.6 * svm.predict_proba(Z_va)[:, 1] + 0.4 * lr.predict_proba(R_va)[:, 1])
            zs_cv_l.append(0.6 * svm.predict_proba(Z_mc)[:, 1] + 0.4 * lr.predict_proba(R_mc)[:, 1])
            zs_te_l.append(0.6 * svm.predict_proba(Z_mt)[:, 1] + 0.4 * lr.predict_proba(R_mt)[:, 1])

        vbm_scn_m = ikili_metrik_hesapla(np.concatenate(f1_y), np.concatenate(f1_p), val_esik_bul(np.concatenate(f1_y), np.concatenate(f1_p)))
        vbm_zs_oof, vbm_zs_te = np.mean(zs_cv_l, axis=0), np.mean(zs_te_l, axis=0)

        # 1b. Direct sMCI/pMCI
        dir_oof_l, dir_te_l = [], []
        for kat in range(5):
            tr_df = cv_mci[cv_mci["val_kat"] != kat].reset_index(drop=True)
            va_df = cv_mci[cv_mci["val_kat"] == kat].reset_index(drop=True)
            y_tr, y_va = tr_df["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy(), va_df["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
            o_tr, o_va, o_te = _kat_kovaryat_hazirla_v2(tr_df, va_df, te_mci, scn_only, t1_714, gm_714, t1_3t, gm_3t)
            mv = (np.abs(o_tr["raw_vol"]).mean(axis=0) > 0.012).ravel()
            pca = PCA(n_components=min(120, len(tr_df) - 1), random_state=args.tohum + kat)
            sc_v = StandardScaler()
            Z_tr = sc_v.fit_transform(pca.fit_transform(o_tr["vol"].reshape(len(tr_df), -1)[:, mv]))
            Z_va = sc_v.transform(pca.transform(o_va["vol"].reshape(len(va_df), -1)[:, mv]))
            Z_te = sc_v.transform(pca.transform(o_te["vol"].reshape(len(te_mci), -1)[:, mv]))
            sc_r = StandardScaler()
            R_tr, R_va, R_te = sc_r.fit_transform(o_tr["roi"]), sc_r.transform(o_va["roi"]), sc_r.transform(o_te["roi"])
            svm = SVC(kernel="linear", C=0.03, probability=True, class_weight="balanced", random_state=args.tohum + kat).fit(Z_tr, y_tr)
            lr = LogisticRegression(C=0.15, class_weight="balanced", max_iter=1000, random_state=args.tohum + kat).fit(R_tr, y_tr)
            dir_oof_l.append(0.55 * svm.predict_proba(Z_va)[:, 1] + 0.45 * lr.predict_proba(R_va)[:, 1])
            dir_te_l.append(0.55 * svm.predict_proba(Z_te)[:, 1] + 0.45 * lr.predict_proba(R_te)[:, 1])

        vbm_har_oof = 0.5 * np.concatenate(dir_oof_l) + 0.5 * vbm_zs_oof
        vbm_har_te = 0.5 * np.mean(dir_te_l, axis=0) + 0.5 * vbm_zs_te

        # 1c. 3-Sinif
        vbm_uc_oof_l, vbm_uc_te_l = [], []
        for kat in range(5):
            tr_df = cv_uc[cv_uc["val_kat"] != kat].reset_index(drop=True)
            va_df = cv_uc[cv_uc["val_kat"] == kat].reset_index(drop=True)
            y_tr, y_va = tr_df["label"].map(ETIKET_3SINIF).to_numpy(), va_df["label"].map(ETIKET_3SINIF).to_numpy()
            o_tr, o_va, o_te = _kat_kovaryat_hazirla_v2(tr_df, va_df, te_uc, None, t1_714, gm_714, t1_3t, gm_3t)
            mv = (np.abs(o_tr["raw_vol"]).mean(axis=0) > 0.012).ravel()
            pca = PCA(n_components=min(150, len(tr_df) - 1), random_state=args.tohum + kat)
            sc_v = StandardScaler()
            Z_tr = sc_v.fit_transform(pca.fit_transform(o_tr["vol"].reshape(len(tr_df), -1)[:, mv]))
            Z_va = sc_v.transform(pca.transform(o_va["vol"].reshape(len(va_df), -1)[:, mv]))
            Z_te = sc_v.transform(pca.transform(o_te["vol"].reshape(len(te_uc), -1)[:, mv]))
            sc_r = StandardScaler()
            R_tr, R_va, R_te = sc_r.fit_transform(o_tr["roi"]), sc_r.transform(o_va["roi"]), sc_r.transform(o_te["roi"])
            X_tr_a, X_va_a, X_te_a = np.hstack([Z_tr, R_tr]), np.hstack([Z_va, R_va]), np.hstack([Z_te, R_te])
            svm = SVC(kernel="linear", C=0.03, probability=True, class_weight="balanced", random_state=args.tohum + kat).fit(Z_tr, y_tr)
            lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500, random_state=args.tohum + kat).fit(X_tr_a, y_tr)
            lgb_m = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.03, num_leaves=10, max_depth=3, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, class_weight="balanced", random_state=args.tohum + kat, verbose=-1)
            lgb_m.fit(R_tr, y_tr, eval_set=[(R_va, y_va)], callbacks=[lgb.early_stopping(25, verbose=False)])
            p_va = 0.4 * svm.predict_proba(Z_va) + 0.35 * lr.predict_proba(X_va_a) + 0.25 * lgb_m.predict_proba(R_va)
            p_te = 0.4 * svm.predict_proba(Z_te) + 0.35 * lr.predict_proba(X_te_a) + 0.25 * lgb_m.predict_proba(R_te)
            w_k = oof_carpan_ara_bf1(y_va, p_va)
            p_te = (p_te * w_k[None, :]); p_te /= p_te.sum(axis=1, keepdims=True)
            vbm_uc_oof_l.append(p_va); vbm_uc_te_l.append(p_te)
        vbm_uc_oof, vbm_uc_te = np.concatenate(vbm_uc_oof_l, axis=0), np.mean(vbm_uc_te_l, axis=0)
        np.savez_compressed(vbm_ara_yol, vbm_scn_m=json.dumps({k: v for k, v in vbm_scn_m.items() if isinstance(v, (int, float, np.floating, np.integer))}), vbm_zs_oof=vbm_zs_oof, vbm_zs_te=vbm_zs_te, vbm_har_oof=vbm_har_oof, vbm_har_te=vbm_har_te, vbm_uc_oof=vbm_uc_oof, vbm_uc_te=vbm_uc_te)
    print(f"  [VBM-SVM 3-Sinif] Test F1={dengeli_metrik_hesapla(y_uc_te, vbm_uc_te)['f1']:.4f} AUC={dengeli_metrik_hesapla(y_uc_te, vbm_uc_te)['auc']:.4f}", flush=True)

    # ================= 2. GMResAtt3D =================
    print("\n=== [2/4] GMResAtt3D (1.5T+3.0T) ===", flush=True)
    f1_ckpts = []
    g3d_scn_y, g3d_scn_p = [], []
    for kat in range(5):
        tohum_sabitle(args.tohum + kat)
        tr_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] != kat)].reset_index(drop=True)
        va_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] == kat)].reset_index(drop=True)
        y_tr, y_va = tr_df["label"].map({"sCN": 0, "cAD": 1}).to_numpy(), va_df["label"].map({"sCN": 0, "cAD": 1}).to_numpy()
        o_tr, o_va, _ = _kat_kovaryat_hazirla_v2(tr_df, va_df, pd.DataFrame(), None, t1_714, gm_714, t1_3t, gm_3t)
        ck = cikti_kok / "agirliklar" / f"gm3d_faz1_kat{kat}.pth"
        va_p, _ = _egit_3d_kat(o_tr["vol"], y_tr, o_va["vol"], y_va, None, None, False, cihaz, ck, epoch=24, sabir=7, lr=5e-4, tohum=args.tohum + kat, faz_adi="sCN_cAD", kat_no=kat)
        f1_ckpts.append(ck); g3d_scn_y.append(y_va); g3d_scn_p.append(va_p)
        del o_tr, o_va; gc.collect(); torch.cuda.empty_cache()
    g3d_scn_m = ikili_metrik_hesapla(np.concatenate(g3d_scn_y), np.concatenate(g3d_scn_p), val_esik_bul(np.concatenate(g3d_scn_y), np.concatenate(g3d_scn_p)))

    g3d_mci_oof_l, g3d_mci_te_l = [], []
    for kat in range(5):
        tohum_sabitle(args.tohum + 100 + kat)
        tr_df = cv_mci[cv_mci["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_mci[cv_mci["val_kat"] == kat].reset_index(drop=True)
        y_tr, y_va = tr_df["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy(), va_df["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
        o_tr, o_va, o_te = _kat_kovaryat_hazirla_v2(tr_df, va_df, te_mci, scn_only, t1_714, gm_714, t1_3t, gm_3t)
        ck = cikti_kok / "agirliklar" / f"gm3d_transfer_kat{kat}.pth"
        va_p, te_p = _egit_3d_kat(o_tr["vol"], y_tr, o_va["vol"], y_va, o_te["vol"], y_mci_te, False, cihaz, ck, epoch=24, sabir=7, lr=2e-4, tohum=args.tohum + 100 + kat, baslangic_ckpt=f1_ckpts[kat], faz_adi="sMCI_pMCI_Transfer", kat_no=kat)
        g3d_mci_oof_l.append(va_p); g3d_mci_te_l.append(te_p)
        del o_tr, o_va, o_te; gc.collect(); torch.cuda.empty_cache()
    g3d_mci_oof, g3d_mci_te = np.concatenate(g3d_mci_oof_l), np.mean(g3d_mci_te_l, axis=0)

    g3d_uc_oof_l, g3d_uc_te_l = [], []
    for kat in range(5):
        tohum_sabitle(args.tohum + 200 + kat)
        tr_df = cv_uc[cv_uc["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_uc[cv_uc["val_kat"] == kat].reset_index(drop=True)
        y_tr, y_va = tr_df["label"].map(ETIKET_3SINIF).to_numpy(), va_df["label"].map(ETIKET_3SINIF).to_numpy()
        o_tr, o_va, o_te = _kat_kovaryat_hazirla_v2(tr_df, va_df, te_uc, None, t1_714, gm_714, t1_3t, gm_3t)
        ck = cikti_kok / "agirliklar" / f"gm3d_3sinif_kat{kat}.pth"
        va_p, te_p = _egit_3d_kat(o_tr["vol"], y_tr, o_va["vol"], y_va, o_te["vol"], y_uc_te, True, cihaz, ck, epoch=24, sabir=7, lr=4e-4, tohum=args.tohum + 200 + kat, faz_adi="3Sinif", kat_no=kat)
        w_k = oof_carpan_ara_bf1(y_va, va_p)
        te_p_k = te_p * w_k[None, :]; te_p_k /= te_p_k.sum(axis=1, keepdims=True)
        g3d_uc_oof_l.append(va_p); g3d_uc_te_l.append(te_p_k)
        del o_tr, o_va, o_te; gc.collect(); torch.cuda.empty_cache()
    g3d_uc_oof, g3d_uc_te = np.concatenate(g3d_uc_oof_l, axis=0), np.mean(g3d_uc_te_l, axis=0)

    # ================= 3. & 4. MIL-3ch-ResNet50 & MIL-3ch-Transformer =================
    def _calistir_mil_ailesi(model_cls, model_adi: str, onek: str):
        print(f"\n=== {model_adi} (1.5T+3.0T) ===", flush=True)
        # sCN/cAD
        ck_f1_l, scn_y_l, scn_p_l = [], [], []
        for kat in range(5):
            tohum_sabitle(args.tohum + kat)
            tr_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] != kat)].reset_index(drop=True)
            va_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] == kat)].reset_index(drop=True)
            y_tr, y_va = tr_df["label"].map({"sCN": 0, "cAD": 1}).to_numpy(), va_df["label"].map({"sCN": 0, "cAD": 1}).to_numpy()
            kmg, kmc, st = _mil_fit_km_v2(tr_df[tr_df["label"] == "sCN"].reset_index(drop=True), t1_714, gm_714, t1_3t, gm_3t)
            x_tr = _mil_10kesit_topla(tr_df, kmg, kmc, st, t1_714, gm_714, t1_3t, gm_3t)
            x_va = _mil_10kesit_topla(va_df, kmg, kmc, st, t1_714, gm_714, t1_3t, gm_3t)
            ck = cikti_kok / "agirliklar" / f"{onek}_faz1_kat{kat}.pth"
            va_p, _ = _egit_mil_kat_v2(model_cls, model_adi, x_tr, y_tr, x_va, y_va, None, None, False, cihaz, ck, epoch=20, isinma=3, sabir=6, batch=12, lr=1.5e-4, tohum=args.tohum + kat, faz_adi="sCN_cAD", kat_no=kat)
            ck_f1_l.append(ck); scn_y_l.append(y_va); scn_p_l.append(va_p)
            del x_tr, x_va; gc.collect(); torch.cuda.empty_cache()
        scn_m = ikili_metrik_hesapla(np.concatenate(scn_y_l), np.concatenate(scn_p_l), val_esik_bul(np.concatenate(scn_y_l), np.concatenate(scn_p_l)))

        # sMCI/pMCI Transfer
        kmg_s, kmc_s, st_s = _mil_fit_km_v2(scn_only, t1_714, gm_714, t1_3t, gm_3t)
        x_mci_te = _mil_10kesit_topla(te_mci, kmg_s, kmc_s, st_s, t1_714, gm_714, t1_3t, gm_3t)
        mci_oof_l, mci_te_l = [], []
        for kat in range(5):
            tohum_sabitle(args.tohum + 100 + kat)
            tr_df = cv_mci[cv_mci["val_kat"] != kat].reset_index(drop=True)
            va_df = cv_mci[cv_mci["val_kat"] == kat].reset_index(drop=True)
            y_tr, y_va = tr_df["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy(), va_df["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
            x_tr = _mil_10kesit_topla(tr_df, kmg_s, kmc_s, st_s, t1_714, gm_714, t1_3t, gm_3t)
            x_va = _mil_10kesit_topla(va_df, kmg_s, kmc_s, st_s, t1_714, gm_714, t1_3t, gm_3t)
            ck = cikti_kok / "agirliklar" / f"{onek}_transfer_kat{kat}.pth"
            va_p, te_p = _egit_mil_kat_v2(model_cls, model_adi, x_tr, y_tr, x_va, y_va, x_mci_te, y_mci_te, False, cihaz, ck, epoch=20, isinma=3, sabir=6, batch=12, lr=1.2e-4, tohum=args.tohum + 100 + kat, baslangic_ckpt=ck_f1_l[kat], faz_adi="sMCI_pMCI_Transfer", kat_no=kat)
            mci_oof_l.append(va_p); mci_te_l.append(te_p)
            del x_tr, x_va; gc.collect(); torch.cuda.empty_cache()
        del x_mci_te; gc.collect()
        mci_oof, mci_te = np.concatenate(mci_oof_l), np.mean(mci_te_l, axis=0)

        # 3-Sinif
        uc_oof_l, uc_te_l = [], []
        for kat in range(5):
            tohum_sabitle(args.tohum + 200 + kat)
            tr_df = cv_uc[cv_uc["val_kat"] != kat].reset_index(drop=True)
            va_df = cv_uc[cv_uc["val_kat"] == kat].reset_index(drop=True)
            y_tr, y_va = tr_df["label"].map(ETIKET_3SINIF).to_numpy(), va_df["label"].map(ETIKET_3SINIF).to_numpy()
            kmg_u, kmc_u, st_u = _mil_fit_km_v2(tr_df[tr_df["label"] == "CN"].reset_index(drop=True), t1_714, gm_714, t1_3t, gm_3t)
            x_tr = _mil_10kesit_topla(tr_df, kmg_u, kmc_u, st_u, t1_714, gm_714, t1_3t, gm_3t)
            x_va = _mil_10kesit_topla(va_df, kmg_u, kmc_u, st_u, t1_714, gm_714, t1_3t, gm_3t)
            x_te = _mil_10kesit_topla(te_uc, kmg_u, kmc_u, st_u, t1_714, gm_714, t1_3t, gm_3t)
            ck = cikti_kok / "agirliklar" / f"{onek}_3sinif_kat{kat}.pth"
            va_p, te_p = _egit_mil_kat_v2(model_cls, model_adi, x_tr, y_tr, x_va, y_va, x_te, y_uc_te, True, cihaz, ck, epoch=20, isinma=3, sabir=6, batch=12, lr=1.5e-4, tohum=args.tohum + 200 + kat, faz_adi="3Sinif", kat_no=kat)
            w_k = oof_carpan_ara_bf1(y_va, va_p)
            te_p_k = te_p * w_k[None, :]; te_p_k /= te_p_k.sum(axis=1, keepdims=True)
            uc_oof_l.append(va_p); uc_te_l.append(te_p_k)
            del x_tr, x_va, x_te; gc.collect(); torch.cuda.empty_cache()

        uc_oof, uc_te = np.concatenate(uc_oof_l, axis=0), np.mean(uc_te_l, axis=0)
        return scn_m, mci_oof, mci_te, uc_oof, uc_te

    mil_scn_m, mil_mci_oof, mil_mci_te, mil_uc_oof, mil_uc_te = _calistir_mil_ailesi(DokuArtikMILModeli, "MIL_3ch_ResNet50", "mil3ch")
    m3t_scn_m, m3t_mci_oof, m3t_mci_te, m3t_uc_oof, m3t_uc_te = _calistir_mil_ailesi(DokuArtikMILTransformer, "MIL_3ch_Transformer", "mil3ch_m3t")

    # ================= 5. SUPER TOPLULUK & KAYIT =================
    sup_mci_oof = 0.25 * vbm_har_oof + 0.20 * g3d_mci_oof + 0.25 * mil_mci_oof + 0.30 * m3t_mci_oof
    sup_mci_te = 0.25 * vbm_har_te + 0.20 * g3d_mci_te + 0.25 * mil_mci_te + 0.30 * m3t_mci_te
    sup_uc_oof = 0.25 * vbm_uc_oof + 0.20 * g3d_uc_oof + 0.25 * mil_uc_oof + 0.30 * m3t_uc_oof
    sup_uc_te = 0.25 * vbm_uc_te + 0.20 * g3d_uc_te + 0.25 * mil_uc_te + 0.30 * m3t_uc_te

    np.savez_compressed(
        cikti_kok / "kayitlar" / "deney11_yalniz_mr_tahminler.npz",
        y_mci_cv=y_mci_cv, y_mci_te=y_mci_te,
        vbm_mci_oof=vbm_har_oof, vbm_mci_te=vbm_har_te,
        g3d_mci_oof=g3d_mci_oof, g3d_mci_te=g3d_mci_te,
        mil_mci_oof=mil_mci_oof, mil_mci_te=mil_mci_te,
        m3t_mci_oof=m3t_mci_oof, m3t_mci_te=m3t_mci_te,
        sup_mci_oof=sup_mci_oof, sup_mci_te=sup_mci_te,
        y_uc_cv=y_uc_cv, y_uc_te=y_uc_te,
        vbm_uc_oof=vbm_uc_oof, vbm_uc_te=vbm_uc_te,
        g3d_uc_oof=g3d_uc_oof, g3d_uc_te=g3d_uc_te,
        mil_uc_oof=mil_uc_oof, mil_uc_te=mil_uc_te,
        m3t_uc_oof=m3t_uc_oof, m3t_uc_te=m3t_uc_te,
        sup_uc_oof=sup_uc_oof, sup_uc_te=sup_uc_te,
    )

    scn_tab = pd.DataFrame([
        {"Yontem": "VBM_GM_Artik_SVM", "OOF_AUC": round(vbm_scn_m["auc"], 4), "OOF_BAcc": round(vbm_scn_m["bacc"], 4), "OOF_F1": round(vbm_scn_m["f1"], 4)},
        {"Yontem": "GMResAtt3D_CNN", "OOF_AUC": round(g3d_scn_m["auc"], 4), "OOF_BAcc": round(g3d_scn_m["bacc"], 4), "OOF_F1": round(g3d_scn_m["f1"], 4)},
        {"Yontem": "MIL_3Kanal_ResNet50", "OOF_AUC": round(mil_scn_m["auc"], 4), "OOF_BAcc": round(mil_scn_m["bacc"], 4), "OOF_F1": round(mil_scn_m["f1"], 4)},
        {"Yontem": "MIL_3Kanal_Transformer", "OOF_AUC": round(m3t_scn_m["auc"], 4), "OOF_BAcc": round(m3t_scn_m["bacc"], 4), "OOF_F1": round(m3t_scn_m["f1"], 4)},
    ])
    scn_tab.to_csv(cikti_kok / "karsilastirma_tablosu_deney11_scn_cad.csv", index=False)

    mci_rows = []
    for ad, po, pt in [
        ("VBM_GM_Artik_SVM_ZeroShot", vbm_zs_oof, vbm_zs_te),
        ("VBM_GM_Artik_SVM_Harman", vbm_har_oof, vbm_har_te),
        ("GMResAtt3D_Transfer", g3d_mci_oof, g3d_mci_te),
        ("MIL_3Kanal_ResNet50_Transfer", mil_mci_oof, mil_mci_te),
        ("MIL_3Kanal_Transformer_Transfer", m3t_mci_oof, m3t_mci_te),
        ("Yalniz_MR_4Model_Topluluk", sup_mci_oof, sup_mci_te),
    ]:
        es = val_esik_bul(y_mci_cv, po)
        om, tm = ikili_metrik_hesapla(y_mci_cv, po, es), ikili_metrik_hesapla(y_mci_te, pt, es)
        mci_rows.append({
            "Yontem": ad, "OOF_AUC": round(om["auc"], 4), "OOF_BAcc": round(om["bacc"], 4),
            "Test_AUC": round(tm["auc"], 4), "Test_BAcc": round(tm["bacc"], 4), "Test_F1": round(tm["f1"], 4),
            "Test_Sens_pMCI": round(tm["sens"], 4), "Test_Spec_sMCI": round(tm["spec"], 4),
        })
    pd.DataFrame(mci_rows).to_csv(cikti_kok / "karsilastirma_tablosu_deney11_yalniz_mr_smci_pmci.csv", index=False)

    uc_rows = []
    for ad, po, pt in [
        ("VBM_GM_Artik_SVM", vbm_uc_oof, vbm_uc_te),
        ("GMResAtt3D_CNN", g3d_uc_oof, g3d_uc_te),
        ("MIL_3Kanal_ResNet50", mil_uc_oof, mil_uc_te),
        ("MIL_3Kanal_Transformer", m3t_uc_oof, m3t_uc_te),
        ("Yalniz_MR_4Model_Topluluk", sup_uc_oof, sup_uc_te),
    ]:
        om, tm = dengeli_metrik_hesapla(y_uc_cv, po), dengeli_metrik_hesapla(y_uc_te, pt)
        uc_rows.append({
            "Yontem": ad, "OOF_BF1": round(om["bf1"], 4), "OOF_AUC": round(om["auc"], 4),
            "Test_F1": round(tm["f1"], 4), "Test_BAcc": round(tm["bacc"], 4), "Test_AUC": round(tm["auc"], 4),
        })
    pd.DataFrame(uc_rows).to_csv(cikti_kok / "karsilastirma_tablosu_deney11_yalniz_mr_3sinif.csv", index=False)
    print(f"\nDeney 11 Bolum A (Yalniz-MR) tamamlandi ({time.time() - t0:.1f}s) -> {cikti_kok}", flush=True)


if __name__ == "__main__":
    main()
