# -*- coding: utf-8 -*-
"""
xai_nicel_dogrula.py — Deney 12:
Deney 11 kilitli test kumesi (N=300) uzerinde:
  - GMResAtt3D (5-kat): 3B Grad-CAM (b4) + 3B Input x Gradient (LRP yaklasimi)
  - MIL_3ch_ResNet50 (5-kat): 2.5D layer4 Grad-CAM (MIL dikkat agirlikli)
  - E2E_GM_3chMIL_FiLM_K2 (5-kat): Multimodal layer4 Grad-CAM
  - Nicel dogrulama: Hipokampal/Entorhinal XAI aktivasyonunun Hipp GM Atrofisi,
    ADASTT13, MMSCORE ve CDRSB ile Pearson r, Spearman rho, p-degeri ve 1000-bootstrap %95 GA
  - 300 DPI DUA-uyumlu (kimliksiz) vaka, korelasyon ve grup ortalama panelleri
"""
from __future__ import annotations

import argparse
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
from scipy import stats
import torch
import torch.nn.functional as F
from tqdm import tqdm

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import (  # noqa: E402
    ETIKET_HARITASI as ETIKET_3SINIF,
    tohum_sabitle,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import _git_commit_al  # noqa: E402
from adni_egitim.deneyler.deney7_adnimerge_multimodal_v5.adnimerge_hazirla import (  # noqa: E402
    KATMAN1_KOLONLAR,
    KATMAN2_KOLONLAR,
)
from adni_egitim.deneyler.deney8_gm_kovaryat_v6.egit_v7_gm_kovaryat import (  # noqa: E402
    DokuArtikMILModeli,
    GMResAtt3D,
)
from adni_egitim.deneyler.deney9_gm_multimodal_v7.egit_v8_gm_multimodal import DokuArtikMultimodalMIL  # noqa: E402
from adni_egitim.deneyler.deney10_3t_dis_test.dis_test_3t import _dosya_yollari_bul  # noqa: E402
from adni_egitim.deneyler.deney11_tam_veri_15t_3t.egit_v9_tam_yalniz_mr import (  # noqa: E402
    DokuArtikMILTransformer,
    KovaryatArtikModeliV2,
    _kat_kovaryat_hazirla_v2,
    _mil_10kesit_topla,
    _mil_fit_km_v2,
    _topla,
)
from adni_egitim.deneyler.deney11_tam_veri_15t_3t.egit_v9_tam_multimodal import _roi36_kat_ici_cikar  # noqa: E402
from adni_egitim.ortak.modeller_v4 import birlesik_olasilik  # noqa: E402

ADNI_ROOT = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset")
VARSAYILAN_T1_714 = ADNI_ROOT / "cache_714_mni_v4"
VARSAYILAN_GM_714 = ADNI_ROOT / "cache_714_gm_v6"
VARSAYILAN_T1_3T = ADNI_ROOT / "cache_3t_mni_v4"
VARSAYILAN_GM_3T = ADNI_ROOT / "cache_3t_gm_v6"
VARSAYILAN_D11_CIKTI = KOK / "adni_egitim" / "cikti" / "deney11_tam_veri_15t_3t"
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney12_xai_nicel_dogrulama"


def _mtl_maske_96() -> np.ndarray:
    """_roi_36_cikar koordinatlarindan Sol/Sag Hipokampus + Entorhinal MTL maskesi (96, 112, 96)."""
    m = np.zeros((96, 112, 96), dtype=bool)
    m[24:48, 40:70, 52:76] = True  # Sol Hipokampus
    m[24:48, 40:70, 20:44] = True  # Sag Hipokampus
    m[16:38, 46:74, 54:74] = True  # Sol Entorhinal
    m[16:38, 46:74, 22:42] = True  # Sag Entorhinal
    return m


def _bootstrap_pearson(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 2026) -> tuple[float, float, float, float, float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    r, p = stats.pearsonr(xv, yv)
    rho, p_sp = stats.spearmanr(xv, yv)
    rng = np.random.default_rng(seed)
    rs = []
    n = len(xv)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(xv[idx]) > 1e-8 and np.std(yv[idx]) > 1e-8:
            rs.append(stats.pearsonr(xv[idx], yv[idx])[0])
    lo, hi = np.percentile(rs, [2.5, 97.5]) if rs else (r, r)
    return float(r), float(p), float(rho), float(p_sp), float(lo), float(hi)


def _gradcam_3d_ve_ixg(model: GMResAtt3D, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """
    x: (1, 2, 48, 56, 48) -> AD sinifi (index 2) skoru icin
    (96, 112, 96) 3B Grad-CAM ve 3B |Input x Grad| dondurur.
    """
    model.eval()
    feats = []
    grads = []

    def _f_hook(_m, _i, out):
        feats.append(out)

    def _b_hook(_m, _gi, go):
        grads.append(go[0])

    hf = model.b4.register_forward_hook(_f_hook)
    hb = model.b4.register_full_backward_hook(_b_hook)
    x_in = x.clone().detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    l3, lo = model(x_in)
    probs = birlesik_olasilik(l3, lo)
    # AD olasiligi/logiti icin hedef: l3[:, 2] + lo[:, 1]
    hedef = (l3[:, 2] + lo[:, 1]).sum()
    hedef.backward()
    hf.remove()
    hb.remove()

    f = feats[0].detach()   # (1, 128, 6, 7, 6)
    g = grads[0].detach()   # (1, 128, 6, 7, 6)
    w = g.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((w * f).sum(dim=1, keepdim=True))
    cam_up = F.interpolate(cam, size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].cpu().numpy()
    if cam_up.max() > 1e-8:
        cam_up /= cam_up.max()

    ixg = (x_in.detach() * x_in.grad.detach()).abs().mean(dim=1, keepdim=True)  # (1, 1, 48, 56, 48)
    ixg_up = F.interpolate(ixg, size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].cpu().numpy()
    if ixg_up.max() > 1e-8:
        ixg_up /= ixg_up.max()
    return cam_up.astype(np.float32), ixg_up.astype(np.float32)


def _gradcam_mil(model: torch.nn.Module, x10: torch.Tensor, tab: torch.Tensor | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    x10: (1, 10, 3, 160, 160) -> ilk 4 hipokampal koronal kesitin (160, 160)
    dikkat-agirlikli Grad-CAM haritalarini (10, 160, 160) ve kesit dikkatlerini (10,) dondurur.
    """
    model.eval()
    feats = []
    grads = []
    atts = []

    hf = model.govde.layer4.register_forward_hook(lambda _m, _i, out: feats.append(out))
    hb = model.govde.layer4.register_full_backward_hook(lambda _m, _gi, go: grads.append(go[0]))
    ha = model.att_w.register_forward_hook(lambda _m, _i, out: atts.append(torch.softmax(out.squeeze(-1).float(), dim=1).detach()))

    model.zero_grad(set_to_none=True)
    if tab is not None:
        l3, lo = model(x10, tab)
    else:
        l3, lo = model(x10)
    (l3[:, 2] + lo[:, 1]).sum().backward()
    hf.remove(); hb.remove(); ha.remove()

    f = feats[0].detach()   # (10, 2048, 5, 5)
    g = grads[0].detach()   # (10, 2048, 5, 5)
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * f).sum(dim=1, keepdim=True))  # (10, 1, 5, 5)
    cam_up = F.interpolate(cam, size=(160, 160), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    mx = cam_up.max()
    if mx > 1e-8:
        cam_up /= mx
    att_w = atts[0][0].cpu().numpy() if atts else np.full(10, 0.1, dtype=np.float32)
    return cam_up.astype(np.float32), att_w.astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description="Deney 12: XAI Nicel Dogrulama ve Gorsel Paneller")
    p.add_argument("--t1_714", default=str(VARSAYILAN_T1_714))
    p.add_argument("--gm_714", default=str(VARSAYILAN_GM_714))
    p.add_argument("--t1_3t", default=str(VARSAYILAN_T1_3T))
    p.add_argument("--gm_3t", default=str(VARSAYILAN_GM_3T))
    p.add_argument("--d11_cikti", default=str(VARSAYILAN_D11_CIKTI))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--tohum", type=int, default=2026)
    args = p.parse_args()

    t0 = time.time()
    tohum_sabitle(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t1_714, gm_714 = Path(args.t1_714), Path(args.gm_714)
    t1_3t, gm_3t = Path(args.t1_3t), Path(args.gm_3t)
    d11_ag = Path(args.d11_cikti) / "agirliklar"
    cikti_kok = Path(args.cikti)
    (cikti_kok / "grafikler").mkdir(parents=True, exist_ok=True)

    uc_df = pd.read_csv(t1_3t / "bolme_tam_3sinif_5kat.csv", encoding="utf-8")
    cv_uc = pd.concat([uc_df[(uc_df["bolum"] == "cv") & (uc_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_uc = uc_df[uc_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_uc_te = te_uc["label"].map(ETIKET_3SINIF).to_numpy()
    n_te = len(te_uc)

    klinik_df = pd.read_csv(t1_3t / "adnimerge_tam_klinik.csv", encoding="utf-8")
    klinik_df["Subject ID"] = klinik_df["Subject ID"].astype(str).str.strip()
    te_kl = te_uc[["Subject ID", "label"]].merge(
        klinik_df[["Subject ID", "ADASTT13", "MMSCORE", "CDRSB"]], on="Subject ID", how="left"
    )
    long_mci_map = {}
    smci_csv = t1_3t / "etiket_tam_smci_pmci.csv"
    if smci_csv.exists():
        lm_df = pd.read_csv(smci_csv, encoding="utf-8")
        long_mci_map = dict(zip(lm_df["Subject ID"].astype(str).str.strip(), lm_df["label"].astype(str).str.strip()))

    # En iyi 2.5D MIL omurgasini sec (MIL_3Kanal_Transformer vs MIL_3Kanal_ResNet50)
    ymr_tab_yol = Path(args.d11_cikti) / "karsilastirma_tablosu_deney11_yalniz_mr_3sinif.csv"
    secilen_mil_cls = DokuArtikMILModeli
    secilen_mil_onek = "mil3ch"
    secilen_mil_ad = "MIL_3Kanal_ResNet50"
    if ymr_tab_yol.exists():
        ymr_t = pd.read_csv(ymr_tab_yol)
        r_res = ymr_t[ymr_t["Yontem"] == "MIL_3Kanal_ResNet50"]["Test_F1"]
        r_m3t = ymr_t[ymr_t["Yontem"] == "MIL_3Kanal_Transformer"]["Test_F1"]
        if len(r_m3t) > 0 and len(r_res) > 0 and float(r_m3t.iloc[0]) > float(r_res.iloc[0]):
            secilen_mil_cls = DokuArtikMILTransformer
            secilen_mil_onek = "mil3ch_m3t"
            secilen_mil_ad = "MIL_3Kanal_Transformer"

    # 3B ve MIL XAI icin kat-0..4 modellerini yukle ve kilitli test uzerinde ortalama harita cikar
    # Kovaryat hazirligi (kat 0 CV referansindan standart test girdisi)
    tr0 = cv_uc[cv_uc["val_kat"] != 0].reset_index(drop=True)
    va0 = cv_uc[cv_uc["val_kat"] == 0].reset_index(drop=True)
    _, _, o_te_3d = _kat_kovaryat_hazirla_v2(tr0, va0, te_uc, None, t1_714, gm_714, t1_3t, gm_3t)
    x_te_3d = torch.from_numpy(o_te_3d["vol"].astype(np.float32))

    cn0 = tr0[tr0["label"] == "CN"].reset_index(drop=True)
    kmg0, kmc0, st0 = _mil_fit_km_v2(cn0, t1_714, gm_714, t1_3t, gm_3t)
    x_te_mil = _mil_10kesit_topla(te_uc, kmg0, kmc0, st0, t1_714, gm_714, t1_3t, gm_3t)

    # E2E K2 tabular vektoru
    roi_cv, roi_te = _roi36_kat_ici_cikar(cv_uc, te_uc, None, t1_714, gm_714, t1_3t, gm_3t)
    k2_cols = KATMAN1_KOLONLAR + KATMAN2_KOLONLAR
    k_te_m = te_uc[["Subject ID"]].merge(klinik_df[["Subject ID"] + k2_cols], on="Subject ID", how="left")[k2_cols].to_numpy(dtype=np.float32)
    tab_te_raw = np.hstack([roi_te, k_te_m]).astype(np.float32)

    m3d_list = []
    for k in range(5):
        m = GMResAtt3D(uc_sinif=True).to(cihaz)
        m.load_state_dict(torch.load(d11_ag / f"gm3d_3sinif_kat{k}.pth", map_location=cihaz, weights_only=False)["model"])
        m3d_list.append(m)

    mil_list = []
    for k in range(5):
        m = secilen_mil_cls(uc_sinif=True, on_egitimli=False).to(cihaz)
        m.load_state_dict(torch.load(d11_ag / f"{secilen_mil_onek}_3sinif_kat{k}.pth", map_location=cihaz, weights_only=False)["model"])
        mil_list.append(m)

    e2e_list = []
    for k in range(5):
        ck = torch.load(d11_ag / f"e2e_d11_3Sinif_K2_kat{k}.pth", map_location=cihaz, weights_only=False)
        m = DokuArtikMultimodalMIL(tab_boyut=int(ck["tab_boyut"]), uc_sinif=True, on_egitimli=False).to(cihaz)
        m.load_state_dict(ck["model"])
        e2e_list.append((m, ck["imp"], ck["sc"]))

    mtl_mask = _mtl_maske_96()
    # Hipokampal ROI ortalama GM atrofi (-mean(GM_res)) -> pozitif = daha fazla atrofi
    hipp_gm_atrofi = -roi_te[:, [0, 2, 4, 6]].mean(axis=1)

    hipp_3d_cam = np.zeros(n_te, dtype=np.float32)
    hipp_3d_ixg = np.zeros(n_te, dtype=np.float32)
    mtl_enrich_cam = np.zeros(n_te, dtype=np.float32)
    mtl_enrich_ixg = np.zeros(n_te, dtype=np.float32)
    hipp_mil_cam = np.zeros(n_te, dtype=np.float32)
    hipp_e2e_cam = np.zeros(n_te, dtype=np.float32)

    cn_cam_sum = np.zeros((96, 112, 96), dtype=np.float64)
    ad_cam_sum = np.zeros((96, 112, 96), dtype=np.float64)
    cn_ixg_sum = np.zeros((96, 112, 96), dtype=np.float64)
    ad_ixg_sum = np.zeros((96, 112, 96), dtype=np.float64)
    n_cn_t, n_ad_t = 0, 0

    ornek_kayit = {}  # CN, MCI, AD temsili vakalar icin

    print(f"=== DENEY 12: XAI Nicel Dogrulama (Kilitli Test N={n_te}) ===", flush=True)
    for i in tqdm(range(n_te), desc="XAI-Test", ncols=90):
        sid = str(te_uc.loc[i, "Subject ID"])
        lbl = str(te_uc.loc[i, "label"])
        t1_yol, gm_yol = _dosya_yollari_bul(sid, t1_714, gm_714, t1_3t, gm_3t)
        t1_vol = np.load(t1_yol).astype(np.float32)
        beyin_m = np.abs(t1_vol) > 1e-4

        x3 = x_te_3d[i : i + 1].to(cihaz)
        cam_3d_avg = np.zeros((96, 112, 96), dtype=np.float32)
        ixg_3d_avg = np.zeros((96, 112, 96), dtype=np.float32)
        for m in m3d_list:
            c3, x3g = _gradcam_3d_ve_ixg(m, x3)
            cam_3d_avg += c3 / 5.0
            ixg_3d_avg += x3g / 5.0

        hipp_3d_cam[i] = float(cam_3d_avg[mtl_mask].mean())
        hipp_3d_ixg[i] = float(ixg_3d_avg[mtl_mask].mean())
        mtl_enrich_cam[i] = float(cam_3d_avg[mtl_mask].mean() / max(cam_3d_avg[beyin_m].mean(), 1e-6))
        mtl_enrich_ixg[i] = float(ixg_3d_avg[mtl_mask].mean() / max(ixg_3d_avg[beyin_m].mean(), 1e-6))

        if lbl == "CN":
            cn_cam_sum += cam_3d_avg; cn_ixg_sum += ixg_3d_avg; n_cn_t += 1
        elif lbl == "AD":
            ad_cam_sum += cam_3d_avg; ad_ixg_sum += ixg_3d_avg; n_ad_t += 1

        xm = x_te_mil[i : i + 1].float().to(cihaz)
        mil_cam_avg = np.zeros((10, 160, 160), dtype=np.float32)
        for m in mil_list:
            cmil, _ = _gradcam_mil(m, xm, None)
            mil_cam_avg += cmil / 5.0
        # Hipokampal koronal 4 kesit (indeks 0..3), merkezi MTL penceresi [45:115, 35:125]
        hipp_mil_cam[i] = float(mil_cam_avg[:4, 45:115, 35:125].mean())

        e2e_cam_avg = np.zeros((10, 160, 160), dtype=np.float32)
        for m, imp, sc in e2e_list:
            tab_t = torch.from_numpy(sc.transform(imp.transform(tab_te_raw[i : i + 1])).astype(np.float32)).to(cihaz)
            ce2e, _ = _gradcam_mil(m, xm, tab_t)
            e2e_cam_avg += ce2e / 5.0
        hipp_e2e_cam[i] = float(e2e_cam_avg[:4, 45:115, 35:125].mean())

        vaka_lbl = long_mci_map.get(sid, lbl) if lbl == "MCI" else lbl
        if vaka_lbl in ("CN", "sMCI", "pMCI", "AD") and vaka_lbl not in ornek_kayit:
            gm_f = np.load(gm_yol)["gm"].astype(np.float32)
            ornek_kayit[vaka_lbl] = (t1_vol, gm_f, cam_3d_avg, ixg_3d_avg, mil_cam_avg[1])

    # Korelasyon tablosu
    skorlar_x = {
        "Hipp_XAI_3D_GradCAM": hipp_3d_cam,
        "Hipp_XAI_3D_InputXGrad": hipp_3d_ixg,
        "Hipp_XAI_MIL_GradCAM": hipp_mil_cam,
        "Hipp_XAI_E2E_GradCAM": hipp_e2e_cam,
    }
    klinik_y = {
        "Hipp_GM_Atrofi": hipp_gm_atrofi,
        "ADASTT13": te_kl["ADASTT13"].to_numpy(dtype=np.float64),
        "MMSCORE": te_kl["MMSCORE"].to_numpy(dtype=np.float64),
        "CDRSB": te_kl["CDRSB"].to_numpy(dtype=np.float64),
    }

    kor_rows = []
    for x_ad, xv in skorlar_x.items():
        for y_ad, yv in klinik_y.items():
            r, p_val, rho, p_sp, lo, hi = _bootstrap_pearson(xv, yv, n_boot=1000, seed=args.tohum)
            kor_rows.append({
                "XAI_Metrik": x_ad,
                "Klinik_Biyolojik_Hedef": y_ad,
                "N": int(np.sum(np.isfinite(xv) & np.isfinite(yv))),
                "Pearson_r": round(r, 4),
                "GA95_Alt": round(lo, 4),
                "GA95_Ust": round(hi, 4),
                "Pearson_p": float(f"{p_val:.3e}"),
                "Spearman_rho": round(rho, 4),
                "Spearman_p": float(f"{p_sp:.3e}"),
            })
    kor_df = pd.DataFrame(kor_rows)
    kor_df.to_csv(cikti_kok / "xai_korelasyon_tablosu.csv", index=False)

    # MTL Zenginlesme Orani (>1.0 testi)
    _, p_wil_cam = stats.wilcoxon(mtl_enrich_cam - 1.0, alternative="greater")
    _, p_wil_ixg = stats.wilcoxon(mtl_enrich_ixg - 1.0, alternative="greater")
    ozet_xai = {
        "sure_sn": round(time.time() - t0, 1),
        "test_N": int(n_te),
        "mtl_zenginlesme_3d_gradcam_ort": round(float(mtl_enrich_cam.mean()), 4),
        "mtl_zenginlesme_3d_gradcam_wilcoxon_p": float(f"{p_wil_cam:.3e}"),
        "mtl_zenginlesme_3d_ixg_ort": round(float(mtl_enrich_ixg.mean()), 4),
        "mtl_zenginlesme_3d_ixg_wilcoxon_p": float(f"{p_wil_ixg:.3e}"),
    }
    (cikti_kok / "xai_ozet.json").write_text(json.dumps(ozet_xai, indent=2, ensure_ascii=False), encoding="utf-8")

    # Grafik 1: Temsili Vakalar Paneli (CN, sMCI, pMCI, AD) - 300 DPI
    mevcut_vakalar = [v for v in ("CN", "sMCI", "pMCI", "AD") if v in ornek_kayit]
    fig, axes = plt.subplots(len(mevcut_vakalar), 4, figsize=(13.5, 3.3 * len(mevcut_vakalar)))
    if len(mevcut_vakalar) == 1:
        axes = axes[None, :]
    y_hip = 52
    for ri, lbl in enumerate(mevcut_vakalar):
        t1_v, gm_v, c3, ix3, mil_s = ornek_kayit[lbl]
        axes[ri, 0].imshow(np.rot90(t1_v[:, y_hip, :]), cmap="gray", vmin=-2.0, vmax=2.0)
        axes[ri, 0].set_title(f"{lbl} — T1 MNI Coronal", fontsize=9.5)
        axes[ri, 1].imshow(np.rot90(t1_v[:, y_hip, :]), cmap="gray", vmin=-2.0, vmax=2.0)
        axes[ri, 1].imshow(np.rot90(c3[:, y_hip, :]), cmap="jet", alpha=0.45, vmin=0.1, vmax=1.0)
        axes[ri, 1].set_title(f"{lbl} — 3B Grad-CAM", fontsize=9.5)
        axes[ri, 2].imshow(np.rot90(t1_v[:, y_hip, :]), cmap="gray", vmin=-2.0, vmax=2.0)
        axes[ri, 2].imshow(np.rot90(ix3[:, y_hip, :]), cmap="hot", alpha=0.48, vmin=0.05, vmax=0.85)
        axes[ri, 2].set_title(f"{lbl} — 3B Input x Grad", fontsize=9.5)
        axes[ri, 3].imshow(np.rot90(mil_s), cmap="inferno", vmin=0.0, vmax=1.0)
        axes[ri, 3].set_title(f"{lbl} — {secilen_mil_ad} CAM", fontsize=9.5)
        for ci in range(4):
            axes[ri, ci].axis("off")
    plt.suptitle("Deney 12 — Kilitli Test Vakalarinda XAI Odak Haritalari (Hipokampal Kesit)", fontsize=12)
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "xai_vaka_paneli_cn_smci_pmci_ad.png", dpi=300)
    plt.close(fig)

    # Grafik 2: 2x2 Korelasyon Sacilim Paneli (300 DPI)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
    ciftler = [
        ("Hipp_XAI_3D_GradCAM", hipp_3d_cam, "Hipp_GM_Atrofi", hipp_gm_atrofi, "Hipokampal GM Atrofi (-GM_res)"),
        ("Hipp_XAI_3D_GradCAM", hipp_3d_cam, "ADASTT13", klinik_y["ADASTT13"], "ADAS-Cog 13"),
        ("Hipp_XAI_3D_InputXGrad", hipp_3d_ixg, "MMSCORE", klinik_y["MMSCORE"], "MMSE Skoru"),
        ("Hipp_XAI_MIL_GradCAM", hipp_mil_cam, "CDRSB", klinik_y["CDRSB"], "CDR-SB Skoru"),
    ]
    renk_map = {"CN": "#2ca02c", "MCI": "#ff7f0e", "AD": "#d62728"}
    for ax, (x_ad, xv, y_ad, yv, y_lbl) in zip(axes.ravel(), ciftler):
        m_ok = np.isfinite(xv) & np.isfinite(yv)
        for lbl in ("CN", "MCI", "AD"):
            lm = m_ok & (te_uc["label"].to_numpy() == lbl)
            ax.scatter(xv[lm], yv[lm], s=18, alpha=0.65, color=renk_map[lbl], label=lbl)
        # Regresyon dogrusu
        slope, intercept = np.polyfit(xv[m_ok], yv[m_ok], 1)
        xs = np.linspace(xv[m_ok].min(), xv[m_ok].max(), 100)
        ax.plot(xs, slope * xs + intercept, "k--", lw=1.5)
        r, pv, rho, _, _, _ = _bootstrap_pearson(xv, yv, n_boot=500, seed=args.tohum)
        ax.set_xlabel(x_ad, fontsize=9)
        ax.set_ylabel(y_lbl, fontsize=9)
        ax.set_title(f"r = {r:.3f} (p = {pv:.2e}) | rho = {rho:.3f}", fontsize=10)
        ax.legend(fontsize=8)
    plt.suptitle(f"Deney 12 — Hipokampal XAI Aktivasyonu vs Atrofi & Bilissel Skorlar (Test N={n_te})", fontsize=12)
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "xai_korelasyon_paneli.png", dpi=300)
    plt.close(fig)

    # Grafik 3: Grup Ortalama XAI Haritasi (AD vs CN) - 300 DPI
    ad_cam_mean = ad_cam_sum / max(n_ad_t, 1)
    cn_cam_mean = cn_cam_sum / max(n_cn_t, 1)
    fark_cam = ad_cam_mean - cn_cam_mean
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3))
    for ax, im, baslik, cm in [
        (axes[0], np.rot90(cn_cam_mean[:, y_hip, :]), f"CN Ortalama 3B Grad-CAM (N={n_cn_t})", "magma"),
        (axes[1], np.rot90(ad_cam_mean[:, y_hip, :]), f"AD Ortalama 3B Grad-CAM (N={n_ad_t})", "magma"),
        (axes[2], np.rot90(fark_cam[:, y_hip, :]), "AD - CN Odak Farki (MTL Konturlu)", "coolwarm"),
    ]:
        h_im = ax.imshow(im, cmap=cm)
        ax.contour(np.rot90(mtl_mask[:, y_hip, :].astype(float)), levels=[0.5], colors="lime", linewidths=0.9)
        ax.set_title(baslik, fontsize=9.5); ax.axis("off")
        plt.colorbar(h_im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "xai_grup_ortalama_harita.png", dpi=300)
    plt.close(fig)

    rapor = [
        "# Deney 12 — XAI Nicel Doğrulama ve Klinik Korelasyon Raporu",
        "",
        f"- **Tarih / Commit:** `{datetime.now().isoformat(timespec='seconds')}` | `{_git_commit_al()}`",
        f"- **Değerlendirme Kümesi:** Deney 11 Kilitli 3-Sınıf Test (`N={n_te}`).",
        f"- **MTL Zenginleşme Oranı (Hipokampus+Entorhinal / Tüm Beyin):** 3B Grad-CAM = **`{ozet_xai['mtl_zenginlesme_3d_gradcam_ort']}`** (`p = {ozet_xai['mtl_zenginlesme_3d_gradcam_wilcoxon_p']}`), 3B Input×Grad = **`{ozet_xai['mtl_zenginlesme_3d_ixg_ort']}`** (`p = {ozet_xai['mtl_zenginlesme_3d_ixg_wilcoxon_p']}`).",
        "",
        "## Hipokampal XAI vs Biyolojik Atrofi ve Bilişsel Test Korelasyonları",
        "",
        kor_df.to_markdown(index=False),
        "",
    ]
    (cikti_kok / "SONUC_RAPORU_deney12_xai.md").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nDeney 12 tamamlandi ({time.time() - t0:.1f}s) -> {cikti_kok}", flush=True)


if __name__ == "__main__":
    main()
