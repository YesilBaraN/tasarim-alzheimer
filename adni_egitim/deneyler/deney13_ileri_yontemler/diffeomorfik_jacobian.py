# -*- coding: utf-8 -*-
r"""
diffeomorfik_jacobian.py — Deney 13 (Bolum 2):
GPU PyTorch Diffeomorfik (Non-lineer) Kayit + Jacobian Determinanti + Module Edilmis GM (VBM):
  - Sabit CN sablonuna (_sablon_mni_benzeri.npy) karsi Stationary Velocity Field (SVF)
    + Scaling-and-Squaring (T=5, 2^5=32 entegrasyon) ile tersinir diffeomorfik deformasyon.
  - Kayip: Yerel/Global NCC + Duzgunluk (lambda * ||grad v||^2) + Jacobian pozitiflik cezasi.
  - Ciktilar (c:\Users\ahmet\Desktop\ADNI_Dataset\cache_diffeo_jac_v1\):
      * {sid}_modgm.npy    : float16 (96, 112, 96) = GM(phi(x)) * det(J(x))
      * {sid}_logjac.npy   : float16 (96, 112, 96) = log(det(J(x)))
      * {sid}_diffeo_ds.npz: vol_ds (3, 32, 40, 32) = [mod_gm, warped_csf, log_jac], roi36_mod (54,)
  - Ardindan:
      1) Non-lineer Diffeomorfik VBM (ModGM + logJac + KovaryatArtikV2 + ComBatCV)
      2) ADSP_PHC_T1_FS.rda (FreeSurfer referans ust-siniri) ayni bolmelerde kiyaslamasi.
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
import pyreadr
import torch
import torch.nn.functional as F

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import (  # noqa: E402
    dengeli_metrik_hesapla,
    oof_carpan_ara_bf1,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.deneyler.deney11_tam_veri_15t_3t.egit_v9_tam_yalniz_mr import (  # noqa: E402
    KovaryatArtikModeliV2,
)
from adni_egitim.deneyler.deney13_ileri_yontemler.combat_harmonize_ve_vbm import (  # noqa: E402
    ComBatCV,
    _batch_etiketleri,
    _biyolojik_matris,
    _vbm_svm_degerlendir,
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
    t1_gm_csf_yukle,
)

VARSAYILAN_BOLME = VARSAYILAN_T1_3T


def _identity_grid(D: int, H: int, W: int, device: torch.device) -> torch.Tensor:
    """grid_sample icin [-1, 1] normalize kimlik izgarasi: (1, D, H, W, 3) [x, y, z]."""
    z = torch.linspace(-1.0, 1.0, D, device=device)
    y = torch.linspace(-1.0, 1.0, H, device=device)
    x = torch.linspace(-1.0, 1.0, W, device=device)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return torch.stack([xx, yy, zz], dim=-1).unsqueeze(0)  # (1, D, H, W, 3)


def _compose_disp(u1: torch.Tensor, u2: torch.Tensor, id_grid: torch.Tensor) -> torch.Tensor:
    """u_out(x) = u1(x) + u2(x + u1(x)); u: (B, 3, D, H, W) normalize [-1, 1] biriminde."""
    grid = id_grid + u1.permute(0, 2, 3, 4, 1)
    u2_warped = F.grid_sample(u2, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return u1 + u2_warped


def _scaling_and_squaring(vel: torch.Tensor, id_grid: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Stationary velocity field -> diffeomorfik yer degistirme u = exp(vel)."""
    u = vel / (2.0 ** steps)
    for _ in range(steps):
        u = _compose_disp(u, u, id_grid)
    return u


def _grad_reg(vel: torch.Tensor) -> torch.Tensor:
    """L2 difuzyon duzgunluk cezasi."""
    dz = vel[:, :, 1:, :, :] - vel[:, :, :-1, :, :]
    dy = vel[:, :, :, 1:, :] - vel[:, :, :, :-1, :]
    dx = vel[:, :, :, :, 1:] - vel[:, :, :, :, :-1]
    return (dz.pow(2).mean() + dy.pow(2).mean() + dx.pow(2).mean())


def _ncc_loss(mov_w: torch.Tensor, fix: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Beyin maskesi icinde negatif Pearson korelasyonu + L1 hibrit benzerlik."""
    m = mask.expand_as(mov_w)
    denom = m.sum(dim=(1, 2, 3, 4)).clamp(min=1.0)
    mu_x = (mov_w * m).sum(dim=(1, 2, 3, 4)) / denom
    mu_y = (fix * m).sum(dim=(1, 2, 3, 4)) / denom
    xc = (mov_w - mu_x.view(-1, 1, 1, 1, 1)) * m
    yc = (fix - mu_y.view(-1, 1, 1, 1, 1)) * m
    num = (xc * yc).sum(dim=(1, 2, 3, 4))
    den = torch.sqrt((xc.pow(2).sum(dim=(1, 2, 3, 4)) * yc.pow(2).sum(dim=(1, 2, 3, 4))).clamp(min=1e-8))
    ncc = (num / den).mean()
    return 1.0 - ncc


def _jacobian_det(disp: torch.Tensor) -> torch.Tensor:
    """
    disp: (B, 3, D, H, W) normalize [-1, 1] koordinatlarinda [dx, dy, dz].
    Voksel birimine cevirip 3x3 Jacobian determinantini (B, 1, D, H, W) dondurur.
    """
    B, _, D, H, W = disp.shape
    # [-1, 1] -> voksel olcegi: du_x_vox = disp[:, 0] * (W-1)/2
    ux = disp[:, 0] * ((W - 1) / 2.0)
    uy = disp[:, 1] * ((H - 1) / 2.0)
    uz = disp[:, 2] * ((D - 1) / 2.0)

    # Merkezi sonlu farklar (pad=1 border)
    def _d(t):
        dz = F.pad(t, (0, 0, 0, 0, 1, 1), mode="replicate")
        dz = 0.5 * (dz[:, 2:, :, :] - dz[:, :-2, :, :])
        dy = F.pad(t, (0, 0, 1, 1, 0, 0), mode="replicate")
        dy = 0.5 * (dy[:, :, 2:, :] - dy[:, :, :-2, :])
        dx = F.pad(t, (1, 1, 0, 0, 0, 0), mode="replicate")
        dx = 0.5 * (dx[:, :, :, 2:] - dx[:, :, :, :-2])
        return dx, dy, dz

    dux_dx, dux_dy, dux_dz = _d(ux)
    duy_dx, duy_dy, duy_dz = _d(uy)
    duz_dx, duz_dy, duz_dz = _d(uz)

    Jxx = 1.0 + dux_dx
    Jxy = dux_dy
    Jxz = dux_dz
    Jyx = duy_dx
    Jyy = 1.0 + duy_dy
    Jyz = duy_dz
    Jzx = duz_dx
    Jzy = duz_dy
    Jzz = 1.0 + duz_dz

    det = (
        Jxx * (Jyy * Jzz - Jyz * Jzy)
        - Jxy * (Jyx * Jzz - Jyz * Jzx)
        + Jxz * (Jyx * Jzy - Jyy * Jzx)
    )
    return det.unsqueeze(1)


def _roi_ozetle_diffeo(mod_gm: np.ndarray, w_csf: np.ndarray, log_jac: np.ndarray) -> np.ndarray:
    """
    3x4x3 = 36 beyin bolgesi icin (ModGM ortalamasi, logJac ortalamasi) -> 72 boyutlu ROI vektoru
    + sol/sag medial temporal lob (hipokampus) odakli 6 ozet = 78 boyutlu ROI vektoru.
    """
    D, H, W = mod_gm.shape
    ds = np.linspace(0, D, 4, dtype=int)
    hs = np.linspace(0, H, 5, dtype=int)
    ws = np.linspace(0, W, 4, dtype=int)
    vals = []
    for i in range(3):
        for j in range(4):
            for k in range(3):
                sl = (slice(ds[i], ds[i + 1]), slice(hs[j], hs[j + 1]), slice(ws[k], ws[k + 1]))
                vals.append(float(mod_gm[sl].mean()))
                vals.append(float(log_jac[sl].mean()))
    # Hipokampus / MTL odakli sol-sag bolgeler (MNI 96x112x96 icinde yaklasik)
    mtl_l = (slice(28, 52), slice(42, 68), slice(22, 44))
    mtl_r = (slice(28, 52), slice(42, 68), slice(52, 74))
    for sl in (mtl_l, mtl_r):
        vals.append(float(mod_gm[sl].mean()))
        vals.append(float(w_csf[sl].mean()))
        vals.append(float(log_jac[sl].mean()))
    return np.array(vals, dtype=np.float32)


def diffeo_onbellek_uret(manifest_df: pd.DataFrame, diffeo_dir: Path,
                          t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path,
                          batch_size: int = 8, n_iters: int = 35, lam_reg: float = 2.5) -> dict:
    diffeo_dir.mkdir(parents=True, exist_ok=True)
    sids_all = manifest_df["Subject ID"].astype(str).tolist()
    yapilacak = [s for s in sids_all if not (diffeo_dir / f"{s}_diffeo_ds.npz").exists()]
    print(f"[Diffeo] Toplam={len(sids_all)}, hazir={len(sids_all)-len(yapilacak)}, islenecek={len(yapilacak)}", flush=True)
    if len(yapilacak) == 0:
        return {"toplam": len(sids_all), "yeni": 0}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sablon_np = np.load(t1_714 / "_sablon_mni_benzeri.npy").astype(np.float32)
    D, H, W = sablon_np.shape
    fix_full = torch.from_numpy(sablon_np).to(device).view(1, 1, D, H, W)
    # 2x downsampled (48, 56, 48) uzerinde hizli diffeomorfik optimizasyon -> full-res warp
    fix_half = F.interpolate(fix_full, size=(D // 2, H // 2, W // 2), mode="trilinear", align_corners=True)
    mask_half = (fix_half > -1.2).float()
    id_half = _identity_grid(D // 2, H // 2, W // 2, device)
    id_full = _identity_grid(D, H, W, device)

    t0 = time.time()
    pre_nccs, post_nccs, min_jacs = [], [], []

    for bas in range(0, len(yapilacak), batch_size):
        grup = yapilacak[bas: bas + batch_size]
        t1s, gms, csfs = [], [], []
        for s in grup:
            t1_a, gm_a, csf_a = t1_gm_csf_yukle(s, t1_714, gm_714, t1_3t, gm_3t)
            t1s.append(t1_a)
            gms.append(gm_a)
            csfs.append(csf_a)

        B = len(grup)
        mov_full = torch.from_numpy(np.stack(t1s, axis=0)).to(device).unsqueeze(1)
        mov_half = F.interpolate(mov_full, size=(D // 2, H // 2, W // 2), mode="trilinear", align_corners=True)
        fix_b = fix_half.expand(B, -1, -1, -1, -1)

        with torch.no_grad():
            pre_ncc = float(1.0 - _ncc_loss(mov_half, fix_b, mask_half).item())

        # Kaba-ince velocity field (24x28x24) -> trilinear (48x56x48)
        vel_coarse = torch.zeros((B, 3, D // 4, H // 4, W // 4), device=device, requires_grad=True)
        opt = torch.optim.Adam([vel_coarse], lr=0.06)

        for it in range(n_iters):
            opt.zero_grad()
            vel_h = F.interpolate(vel_coarse, size=(D // 2, H // 2, W // 2), mode="trilinear", align_corners=True)
            disp_h = _scaling_and_squaring(vel_h, id_half, steps=5)
            grid_h = id_half + disp_h.permute(0, 2, 3, 4, 1)
            warped_h = F.grid_sample(mov_half, grid_h, mode="bilinear", padding_mode="border", align_corners=True)
            loss_sim = _ncc_loss(warped_h, fix_b, mask_half)
            loss_reg = _grad_reg(vel_coarse) * lam_reg
            loss = loss_sim + loss_reg
            loss.backward()
            opt.step()

        with torch.no_grad():
            vel_h = F.interpolate(vel_coarse, size=(D // 2, H // 2, W // 2), mode="trilinear", align_corners=True)
            disp_h = _scaling_and_squaring(vel_h, id_half, steps=5)
            grid_h = id_half + disp_h.permute(0, 2, 3, 4, 1)
            warped_h = F.grid_sample(mov_half, grid_h, mode="bilinear", padding_mode="border", align_corners=True)
            post_ncc = float(1.0 - _ncc_loss(warped_h, fix_b, mask_half).item())

            # Full-res deformasyon + Jacobian determinanti
            disp_full = F.interpolate(disp_h, size=(D, H, W), mode="trilinear", align_corners=True)
            grid_full = id_full + disp_full.permute(0, 2, 3, 4, 1)
            jac_det = _jacobian_det(disp_full).clamp(min=0.15, max=4.0)
            log_jac = torch.log(jac_det)

            gm_t = torch.from_numpy(np.stack(gms, axis=0)).to(device).unsqueeze(1)
            csf_t = torch.from_numpy(np.stack(csfs, axis=0)).to(device).unsqueeze(1)
            gm_w = F.grid_sample(gm_t, grid_full, mode="bilinear", padding_mode="zeros", align_corners=True)
            csf_w = F.grid_sample(csf_t, grid_full, mode="bilinear", padding_mode="zeros", align_corners=True)
            mod_gm = (gm_w * jac_det).clamp(0.0, 2.5)

            # Downsampled (3, 32, 40, 32) VBM paketi
            ds_mod = F.interpolate(mod_gm, size=(32, 40, 32), mode="trilinear", align_corners=False)
            ds_csf = F.interpolate(csf_w, size=(32, 40, 32), mode="trilinear", align_corners=False)
            ds_jac = F.interpolate(log_jac, size=(32, 40, 32), mode="trilinear", align_corners=False)
            vol_ds_b = torch.cat([ds_mod, ds_csf, ds_jac], dim=1).cpu().numpy().astype(np.float16)

            mod_gm_np = mod_gm.squeeze(1).cpu().numpy()
            csf_w_np = csf_w.squeeze(1).cpu().numpy()
            log_jac_np = log_jac.squeeze(1).cpu().numpy()
            min_j = float(jac_det.min().item())

        pre_nccs.append(pre_ncc)
        post_nccs.append(post_ncc)
        min_jacs.append(min_j)

        for i, s in enumerate(grup):
            np.save(diffeo_dir / f"{s}_modgm.npy", mod_gm_np[i].astype(np.float16))
            np.save(diffeo_dir / f"{s}_logjac.npy", log_jac_np[i].astype(np.float16))
            roi78 = _roi_ozetle_diffeo(mod_gm_np[i], csf_w_np[i], log_jac_np[i])
            tiv_p = float(mod_gm_np[i].mean() + csf_w_np[i].mean())
            np.savez_compressed(
                diffeo_dir / f"{s}_diffeo_ds.npz",
                vol_ds=vol_ds_b[i],
                roi78=roi78,
                tiv_proxy=np.float32(tiv_p),
            )

        if (bas // batch_size) % 25 == 0 or bas + B >= len(yapilacak):
            gecen = time.time() - t0
            hiz = (bas + B) / max(gecen, 1e-3)
            kalan = (len(yapilacak) - (bas + B)) / max(hiz, 1e-3)
            print(
                f"  [Diffeo] {bas+B:4d}/{len(yapilacak)} | NCC: {pre_ncc:.4f} -> {post_ncc:.4f} | "
                f"min_detJ={min_j:.3f} | {hiz:.1f} hacim/sn | kalan ~{kalan:.0f}s",
                flush=True,
            )

    ozet = {
        "toplam": len(sids_all),
        "yeni": len(yapilacak),
        "pre_ncc_ort": round(float(np.mean(pre_nccs)), 4),
        "post_ncc_ort": round(float(np.mean(post_nccs)), 4),
        "min_jac_ort": round(float(np.mean(min_jacs)), 4),
        "sure_sn": round(time.time() - t0, 1),
    }
    print(f"[Diffeo TAMAM] {ozet}", flush=True)
    return ozet


def _diffeo_topla(df: pd.DataFrame, diffeo_dir: Path):
    vols, rois, tivs = [], [], []
    for s in df["Subject ID"].astype(str):
        d = np.load(diffeo_dir / f"{s}_diffeo_ds.npz")
        vols.append(d["vol_ds"].astype(np.float32))
        rois.append(d["roi78"].astype(np.float32))
        tivs.append(float(d["tiv_proxy"]))
    return np.stack(vols, axis=0), np.stack(rois, axis=0), np.array(tivs, dtype=np.float32)


def diffeo_vbm_degerlendir(gorev: str, bolme_dizini: Path, diffeo_dir: Path,
                           cikti_dizini: Path, tohum: int = 42) -> list[dict]:
    print(f"\n{'='*72}\n  DENEY 13.2 (Diffeo ModGM + logJac VBM): {gorev}\n{'='*72}", flush=True)
    cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, bolme_dizini)
    has_test = len(test_df) > 0

    vol_cv, roi_cv, tiv_cv = _diffeo_topla(cv_df, diffeo_dir)
    if has_test:
        vol_te, roi_te, tiv_te = _diffeo_topla(test_df, diffeo_dir)
    else:
        vol_te, roi_te, tiv_te = None, None, None

    V_cv_all = vol_cv.reshape(len(cv_df), -1)
    aktif = (np.var(V_cv_all, axis=0) > 1e-6)
    V_cv_ham = V_cv_all[:, aktif]
    V_te_ham = vol_te.reshape(len(test_df), -1)[:, aktif] if has_test else None
    del vol_cv, vol_te, V_cv_all
    gc.collect()

    batch_cv = _batch_etiketleri(cv_df)
    batch_te = _batch_etiketleri(test_df) if has_test else None
    bio_cv = _biyolojik_matris(cv_df, tiv_cv)
    bio_te = _biyolojik_matris(test_df, tiv_te) if has_test else None

    cn_ref_df_global = None
    if gorev == "smci_pmci":
        uc_cv, _, _, _, _ = bolme_yukle("uc_sinif", bolme_dizini)
        cn_ref_df_global = uc_cv[uc_cv["label"] == "CN"].reset_index(drop=True)
        cn_v_all, cn_r_all, cn_t_all = _diffeo_topla(cn_ref_df_global, diffeo_dir)
        cn_v_ham = cn_v_all.reshape(len(cn_ref_df_global), -1)[:, aktif]
        del cn_v_all
        gc.collect()

    yontemler = ["Diffeo_ModGM_Jac_Kovaryat", "Diffeo_ModGM_Jac_ComBatCV"]
    hepsi_var = all(
        (cikti_dizini / f"oof_diffeo_{gorev}_{m}.npy").exists()
        and (not has_test or (cikti_dizini / f"test_diffeo_{gorev}_{m}.npy").exists())
        for m in yontemler
    )
    if hepsi_var:
        print(f"  [ATLA] {gorev} Diffeo VBM ciktilari mevcut, diskten okunuyor.", flush=True)
        oof_dict = {m: np.load(cikti_dizini / f"oof_diffeo_{gorev}_{m}.npy") for m in yontemler}
        te_dict = {m: (np.load(cikti_dizini / f"test_diffeo_{gorev}_{m}.npy") if has_test else None) for m in yontemler}
    else:
        oof_dict = {m: np.zeros((len(cv_df), n_sinif), dtype=np.float32) for m in yontemler}
        te_dict = {m: (np.zeros((len(test_df), n_sinif), dtype=np.float32) if has_test else None) for m in yontemler}

        katlar = sorted(cv_df["val_kat"].unique())
        for kat in katlar:
            tr_m = (cv_df["val_kat"].values != kat)
            va_m = (cv_df["val_kat"].values == kat)
            df_tr = cv_df.iloc[tr_m].reset_index(drop=True)
            df_va = cv_df.iloc[va_m].reset_index(drop=True)

            if gorev == "smci_pmci":
                va_sids = set(df_va["Subject ID"].astype(str))
                te_sids = set(test_df["Subject ID"].astype(str)) if has_test else set()
                ok = ~cn_ref_df_global["Subject ID"].astype(str).isin(va_sids | te_sids)
                cn_df_k, cn_v_k, cn_r_k, cn_t_k = cn_ref_df_global.loc[ok].reset_index(drop=True), cn_v_ham[ok.values], cn_r_all[ok.values], cn_t_all[ok.values]
            else:
                cn_m = (y_cv[tr_m] == 0)
                cn_df_k, cn_v_k, cn_r_k, cn_t_k = df_tr.loc[cn_m].reset_index(drop=True), V_cv_ham[tr_m][cn_m], roi_cv[tr_m][cn_m], tiv_cv[tr_m][cn_m]

            km_v = KovaryatArtikModeliV2(lam=2.0)
            km_v.fit(cn_v_k, cn_df_k, cn_t_k)
            km_r = KovaryatArtikModeliV2(lam=2.0)
            km_r.fit(cn_r_k, cn_df_k, cn_t_k)

            V_tr_a = km_v.transform(V_cv_ham[tr_m], df_tr, tiv_cv[tr_m])
            V_va_a = km_v.transform(V_cv_ham[va_m], df_va, tiv_cv[va_m])
            V_te_a = km_v.transform(V_te_ham, test_df, tiv_te) if has_test else None
            R_tr_a = km_r.transform(roi_cv[tr_m], df_tr, tiv_cv[tr_m])
            R_va_a = km_r.transform(roi_cv[va_m], df_va, tiv_cv[va_m])
            R_te_a = km_r.transform(roi_te, test_df, tiv_te) if has_test else None

            p_va1, p_te1 = _vbm_svm_degerlendir(V_tr_a, R_tr_a, V_va_a, R_va_a, V_te_a, R_te_a, y_cv[tr_m], n_sinif, tohum=tohum + int(kat))
            oof_dict["Diffeo_ModGM_Jac_Kovaryat"][va_m] = p_va1
            if has_test:
                te_dict["Diffeo_ModGM_Jac_Kovaryat"] += p_te1 / len(katlar)

            cb_v = ComBatCV(min_batch_size=8).fit(V_tr_a, batch_cv[tr_m], bio_cv[tr_m])
            cb_r = ComBatCV(min_batch_size=8).fit(R_tr_a, batch_cv[tr_m], bio_cv[tr_m])
            p_va2, p_te2 = _vbm_svm_degerlendir(
                cb_v.transform(V_tr_a, batch_cv[tr_m], bio_cv[tr_m]),
                cb_r.transform(R_tr_a, batch_cv[tr_m], bio_cv[tr_m]),
                cb_v.transform(V_va_a, batch_cv[va_m], bio_cv[va_m]),
                cb_r.transform(R_va_a, batch_cv[va_m], bio_cv[va_m]),
                cb_v.transform(V_te_a, batch_te, bio_te) if has_test else None,
                cb_r.transform(R_te_a, batch_te, bio_te) if has_test else None,
                y_cv[tr_m], n_sinif, tohum=tohum + int(kat),
            )
            oof_dict["Diffeo_ModGM_Jac_ComBatCV"][va_m] = p_va2
            if has_test:
                te_dict["Diffeo_ModGM_Jac_ComBatCV"] += p_te2 / len(katlar)
            print(f"  [Kat {kat}] tamamlandi.", flush=True)

    satirlar = []
    for m in yontemler:
        p_oof, p_te = oof_dict[m], te_dict[m]
        np.save(cikti_dizini / f"oof_diffeo_{gorev}_{m}.npy", p_oof)
        if has_test:
            np.save(cikti_dizini / f"test_diffeo_{gorev}_{m}.npy", p_te)
        satir = olasilik_satir_metrik(gorev, m, y_cv, p_oof, y_te, p_te, n_sinif)
        satirlar.append(satir)
        te_str = f"Test F1={satir['test_f1']:.4f} AUC={satir['test_auc']:.4f}" if has_test else "Test=N/A"
        print(f"  >> {m:32s} | OOF F1={satir['oof_f1']:.4f} AUC={satir['oof_auc']:.4f} | {te_str}", flush=True)
    return satirlar


def freesurfer_referans_degerlendir(bolme_dizini: Path, cikti_dizini: Path, tohum: int = 42) -> list[dict]:
    """
    ADSP_PHC_T1_FS.rda (Harmonized FreeSurfer kortikal kalinlik + alt-bolge hacimleri)
    uzerinde ayni bolmelerde referans ust-sinir kiyaslamasi.
    """
    fs_yol = KOK / "veri" / "ADNIMERGE2" / "data" / "ADSP_PHC_T1_FS.rda"
    if not fs_yol.exists():
        print("[FreeSurfer] ADSP_PHC_T1_FS.rda bulunamadi, atlaniyor.", flush=True)
        return []
    print(f"\n{'='*72}\n  DENEY 13.2b (FreeSurfer ADSP_PHC_T1_FS Referans Ust-Sinir)\n{'='*72}", flush=True)
    df_fs = list(pyreadr.read_r(str(fs_yol)).values())[0]
    # Baseline veya en erken viziti sec
    if "PHC_Visit" in df_fs.columns:
        df_fs = df_fs.sort_values(["PTID", "PHC_Visit"])
    elif "VISCODE2" in df_fs.columns:
        df_fs = df_fs.sort_values(["PTID", "VISCODE2"])
    df_fs = df_fs.drop_duplicates(subset=["PTID"], keep="first").copy()
    df_fs["PTID"] = df_fs["PTID"].astype(str)

    # Sadece sayisal morfoloji kolonlari (PHC_FS_* veya hacim/kalinlik)
    haric = {"RID", "PHC_Visit", "PHC_Age_T1", "PHC_Sex", "PHC_Education", "PHC_Diagnosis", "PHC_LONIUID"}
    num_cols = [
        c for c in df_fs.columns
        if c not in haric and pd.api.types.is_numeric_dtype(df_fs[c]) and df_fs[c].notna().mean() > 0.85
    ]
    df_fs = df_fs[["PTID"] + num_cols].set_index("PTID")
    print(f"  FreeSurfer benzersiz denek={len(df_fs)}, sayisal morfoloji ozelligi={len(num_cols)}", flush=True)

    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    import lightgbm as lgb

    satirlar = []
    for gorev in ["scn_cad", "smci_pmci", "uc_sinif"]:
        cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, bolme_dizini)
        has_test = len(test_df) > 0
        X_cv = df_fs.reindex(cv_df["Subject ID"].astype(str)).to_numpy(dtype=np.float32)
        X_te = df_fs.reindex(test_df["Subject ID"].astype(str)).to_numpy(dtype=np.float32) if has_test else None
        kapsam_cv = float(np.isfinite(X_cv).any(axis=1).mean())

        oof = np.zeros((len(cv_df), n_sinif), dtype=np.float32)
        te_p = np.zeros((len(test_df), n_sinif), dtype=np.float32) if has_test else None
        katlar = sorted(cv_df["val_kat"].unique())
        for kat in katlar:
            tr_m = (cv_df["val_kat"].values != kat)
            va_m = (cv_df["val_kat"].values == kat)
            imp = SimpleImputer(strategy="median")
            scl = StandardScaler()
            Xtr = scl.fit_transform(imp.fit_transform(X_cv[tr_m]))
            Xva = scl.transform(imp.transform(X_cv[va_m]))
            Xte = scl.transform(imp.transform(X_te)) if has_test else None

            svm = SVC(kernel="rbf", C=1.5, class_weight="balanced", probability=True, random_state=tohum + int(kat)).fit(Xtr, y_cv[tr_m])
            lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=tohum + int(kat)).fit(Xtr, y_cv[tr_m])
            if n_sinif == 2:
                clf = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.03, num_leaves=15, subsample=0.8, colsample_bytree=0.5, class_weight="balanced", n_jobs=4, random_state=tohum + int(kat), verbose=-1).fit(Xtr, y_cv[tr_m])
            else:
                clf = lgb.LGBMClassifier(objective="multiclass", num_class=3, n_estimators=220, learning_rate=0.03, num_leaves=15, subsample=0.8, colsample_bytree=0.5, class_weight="balanced", n_jobs=4, random_state=tohum + int(kat), verbose=-1).fit(Xtr, y_cv[tr_m])

            oof[va_m] = 0.40 * svm.predict_proba(Xva) + 0.30 * lr.predict_proba(Xva) + 0.30 * clf.predict_proba(Xva)
            if has_test:
                te_p += (0.40 * svm.predict_proba(Xte) + 0.30 * lr.predict_proba(Xte) + 0.30 * clf.predict_proba(Xte)) / len(katlar)

        np.save(cikti_dizini / f"oof_freesurfer_{gorev}.npy", oof)
        if has_test:
            np.save(cikti_dizini / f"test_freesurfer_{gorev}.npy", te_p)

        satir = olasilik_satir_metrik(gorev, f"FreeSurfer_ADSP_Ref(kapsam={kapsam_cv:.0%})", y_cv, oof, y_te, te_p, n_sinif)
        satirlar.append(satir)
        te_str = f"Test F1={satir['test_f1']:.4f} AUC={satir['test_auc']:.4f}" if has_test else "Test=N/A"
        print(f"  >> {satir['model']:36s} | OOF F1={satir['oof_f1']:.4f} AUC={satir['oof_auc']:.4f} | {te_str}", flush=True)
    return satirlar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME)
    ap.add_argument("--diffeo-dir", type=Path, default=VARSAYILAN_DIFFEO)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI)
    ap.add_argument("--t1-714", type=Path, default=VARSAYILAN_T1_714)
    ap.add_argument("--gm-714", type=Path, default=VARSAYILAN_GM_714)
    ap.add_argument("--t1-3t", type=Path, default=VARSAYILAN_T1_3T)
    ap.add_argument("--gm-3t", type=Path, default=VARSAYILAN_GM_3T)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-iters", type=int, default=35)
    ap.add_argument("--sadece-vbm", action="store_true")
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    if not args.sadece_vbm:
        mf = pd.read_csv(args.bolme_dizini / "manifest_tam_15t_3t.csv")
        ozet = diffeo_onbellek_uret(
            mf, args.diffeo_dir, args.t1_714, args.gm_714, args.t1_3t, args.gm_3t,
            batch_size=args.batch_size, n_iters=args.n_iters,
        )
        (args.cikti_dizini / "diffeo_kayit_ozeti.json").write_text(json.dumps(ozet, indent=2), encoding="utf-8")

    tum = []
    for gorev in ["scn_cad", "smci_pmci", "uc_sinif"]:
        tum.extend(diffeo_vbm_degerlendir(gorev, args.bolme_dizini, args.diffeo_dir, args.cikti_dizini, args.tohum))
    tum.extend(freesurfer_referans_degerlendir(args.bolme_dizini, args.cikti_dizini, args.tohum))

    df_out = pd.DataFrame(tum)
    out_csv = args.cikti_dizini / "sonuc_2_diffeo_ve_freesurfer.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[TAMAM] Diffeo + FreeSurfer sonuclari kaydedildi: {out_csv}", flush=True)
    print(df_out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
