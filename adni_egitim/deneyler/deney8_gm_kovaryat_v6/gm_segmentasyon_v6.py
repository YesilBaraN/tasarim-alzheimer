# -*- coding: utf-8 -*-
"""
gm_segmentasyon_v6.py — Sadece CV CN deneklerinden uzamsal doku onculu (TPM)
cikarir ve tum 714 ADNI MNI v4 hacmi icin GPU Bayesyen GMM + 3B MRF
(Potts komsuluk duzgunlestirmeli) doku segmentasyonu (P_CSF, P_GM, P_WM) uretir.

ADNI DUA kurali geregi cikti .npz dosyalari depo disindaki VARSAYILAN_GM_CACHE
dizinine yazilir; depo icine yalnizca kimliksiz QC gorselleri ve ozet JSON yazilir.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F
from tqdm import tqdm

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
VARSAYILAN_T1_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_mni_v4")
VARSAYILAN_GM_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_gm_v6")
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6"


def _gmm_1d_probs(vol_np: np.ndarray, n_iter: int = 12) -> np.ndarray:
    """
    Beyin ici (|v| > 1e-4) voksellerde 3-bilesenli 1B GMM (CSF, GM, WM)
    ile ilk doku olasiliklarini (3, Z, Y, X) hesaplar.
    """
    mask = np.abs(vol_np) > 1e-4
    v = vol_np[mask].astype(np.float64)
    mu = np.array([-1.15, -0.05, 0.90], dtype=np.float64)
    var = np.array([0.45 ** 2, 0.35 ** 2, 0.45 ** 2], dtype=np.float64)
    pi = np.array([0.22, 0.43, 0.35], dtype=np.float64)

    for _ in range(n_iter):
        # E-adimi: (N, 3)
        diff2 = (v[:, None] - mu[None, :]) ** 2
        log_p = np.log(pi[None, :] + 1e-12) - 0.5 * (np.log(2.0 * np.pi * var[None, :]) + diff2 / var[None, :])
        log_p -= np.max(log_p, axis=1, keepdims=True)
        resp = np.exp(log_p)
        resp /= np.sum(resp, axis=1, keepdims=True)

        # M-adimi
        nk = np.maximum(np.sum(resp, axis=0), 1e-6)
        pi = nk / len(v)
        mu_yeni = np.sum(resp * v[:, None], axis=0) / nk
        # Siralama korunumu: mu_CSF < mu_GM < mu_WM
        sira = np.argsort(mu_yeni)
        mu = mu_yeni[sira]
        resp = resp[:, sira]
        pi = pi[sira]
        nk = nk[sira]
        var = np.maximum(np.sum(resp * (v[:, None] - mu[None, :]) ** 2, axis=0) / nk, 0.04)

    out = np.zeros((3,) + vol_np.shape, dtype=np.float32)
    for k in range(3):
        out[k][mask] = resp[:, k].astype(np.float32)
    return out


def tpm_olustur_cv_cn(
    bolme_df: pd.DataFrame,
    t1_cache: Path,
    tpm_yol: Path,
) -> np.ndarray:
    """Yalniz CV icindeki CN deneklerinden (Test'e 0 temas) uzamsal TPM uretir."""
    cn_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["label"] == "CN")].copy()
    print(f"[Aşam 1a] Yalniz CV CN deneklerinden (N={len(cn_df)}) TPM olusturuluyor...", flush=True)
    toplam = np.zeros((3, 96, 112, 96), dtype=np.float64)
    for sid in tqdm(cn_df["Subject ID"].astype(str), desc="TPM-CN", ncols=90):
        vol = np.load(t1_cache / f"{sid}.npy").astype(np.float32)
        toplam += _gmm_1d_probs(vol, n_iter=12)

    tpm = toplam / max(len(cn_df), 1)
    for k in range(3):
        tpm[k] = gaussian_filter(tpm[k], sigma=1.8)
    tpm = np.clip(tpm, 0.02, None)
    tpm = (tpm / np.sum(tpm, axis=0, keepdims=True)).astype(np.float32)

    tpm_yol.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tpm_yol, tpm=tpm)
    print(f"[OK] TPM kaydedildi -> {tpm_yol}", flush=True)
    return tpm


def _komsu_cevir(cihaz: torch.device) -> torch.Tensor:
    """6-komsuluklu 3B MRF cekirdegi (3 grup icin depthwise conv3d)."""
    k = torch.zeros((3, 1, 3, 3, 3), dtype=torch.float32, device=cihaz)
    for c in range(3):
        k[c, 0, 1, 1, 0] = 1.0 / 6.0
        k[c, 0, 1, 1, 2] = 1.0 / 6.0
        k[c, 0, 1, 0, 1] = 1.0 / 6.0
        k[c, 0, 1, 2, 1] = 1.0 / 6.0
        k[c, 0, 0, 1, 1] = 1.0 / 6.0
        k[c, 0, 2, 1, 1] = 1.0 / 6.0
    return k


def _gaussian_cekirdek_3d(sigma: float, cihaz: torch.device) -> torch.Tensor:
    yaricap = int(np.ceil(2.5 * sigma))
    x = torch.arange(-yaricap, yaricap + 1, dtype=torch.float32, device=cihaz)
    g1 = torch.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g1 = g1 / g1.sum()
    g3 = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]
    g3 = g3 / g3.sum()
    return g3.unsqueeze(0).unsqueeze(0)  # (1, 1, K, K, K)


@torch.no_grad()
def gpu_bayesyen_gmm_mrf(
    vol_np: np.ndarray,
    log_tpm_t: torch.Tensor,
    mrf_cekirdek: torch.Tensor,
    smooth_cekirdek: torch.Tensor,
    cihaz: torch.device,
    n_iter: int = 10,
    tpm_agirlik: float = 0.85,
    beta_mrf: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    GPU uzerinde Bayesyen TPM + GMM-MRF segmentasyonu ve VBM yumusatma.
    Dondurur: (gm_smooth, csf_smooth, p_gm_raw, p_csf_raw, tiv_proxy)
    """
    vol_t = torch.from_numpy(vol_np.astype(np.float32)).to(cihaz)
    mask = vol_t.abs() > 1e-4
    mask_f = mask.float()
    tiv_proxy = float(mask_f.mean().item())

    # Baslangic olasiligi TPM'den
    probs = torch.softmax(log_tpm_t, dim=0) * mask_f.unsqueeze(0)  # (3, Z, Y, X)
    mu = torch.tensor([-1.15, -0.05, 0.90], dtype=torch.float32, device=cihaz)
    var = torch.tensor([0.20, 0.14, 0.20], dtype=torch.float32, device=cihaz)

    # Ilk M-adimi icin maske ici vokseller
    v_m = vol_t[mask]  # (N,)

    for _ in range(n_iter):
        # MRF komsu ortalamasi
        komsu = F.conv3d(probs.unsqueeze(0), mrf_cekirdek, padding=1, groups=3).squeeze(0)  # (3, Z, Y, X)

        # E-adimi (tum hacimde ama maske disi sifirlanacak)
        diff2 = (vol_t.unsqueeze(0) - mu.view(3, 1, 1, 1)) ** 2
        log_gauss = -0.5 * (torch.log(2.0 * np.pi * var.view(3, 1, 1, 1)) + diff2 / var.view(3, 1, 1, 1))
        log_post = log_gauss + tpm_agirlik * log_tpm_t + beta_mrf * komsu
        probs = torch.softmax(log_post, dim=0) * mask_f.unsqueeze(0)

        # M-adimi (maske icinde guncelle)
        r_m = probs[:, mask]  # (3, N)
        nk = torch.clamp(r_m.sum(dim=1), min=1.0)
        mu_yeni = (r_m * v_m.unsqueeze(0)).sum(dim=1) / nk
        sira = torch.argsort(mu_yeni)
        mu = mu_yeni[sira]
        r_m = r_m[sira]
        nk = nk[sira]
        probs = probs[sira]
        var = torch.clamp((r_m * (v_m.unsqueeze(0) - mu.view(3, 1)) ** 2).sum(dim=1) / nk, min=0.04)

    p_csf_raw = probs[0]
    p_gm_raw = probs[1]

    pad = smooth_cekirdek.shape[-1] // 2
    gm_smooth = F.conv3d(p_gm_raw.unsqueeze(0).unsqueeze(0), smooth_cekirdek, padding=pad).squeeze() * mask_f
    csf_smooth = F.conv3d(p_csf_raw.unsqueeze(0).unsqueeze(0), smooth_cekirdek, padding=pad).squeeze() * mask_f

    return (
        gm_smooth.cpu().numpy().astype(np.float16),
        csf_smooth.cpu().numpy().astype(np.float16),
        p_gm_raw.cpu().numpy().astype(np.float32),
        p_csf_raw.cpu().numpy().astype(np.float32),
        tiv_proxy,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Deney 8 GPU Bayesyen TPM+GMM-MRF GM Segmentasyonu")
    p.add_argument("--t1_cache", default=str(VARSAYILAN_T1_CACHE))
    p.add_argument("--gm_cache", default=str(VARSAYILAN_GM_CACHE))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    args = p.parse_args()

    t1_cache = Path(args.t1_cache)
    gm_cache = Path(args.gm_cache)
    cikti_kok = Path(args.cikti)
    (cikti_kok / "grafikler").mkdir(parents=True, exist_ok=True)
    gm_cache.mkdir(parents=True, exist_ok=True)

    bolme_df = pd.read_csv(t1_cache / "bolme_714_5kat.csv", encoding="utf-8")
    tpm_yol = gm_cache / "tpm_cv_cn.npz"
    if tpm_yol.exists():
        tpm = np.load(tpm_yol)["tpm"].astype(np.float32)
        print(f"[OK] Mevcut TPM yuklendi -> {tpm_yol}", flush=True)
    else:
        tpm = tpm_olustur_cv_cn(bolme_df, t1_cache, tpm_yol)

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Aşam 1b] 714 denek segmentasyonu ({cihaz})...", flush=True)

    log_tpm_t = torch.log(torch.from_numpy(tpm).to(cihaz) + 1e-6)
    mrf_cek = _komsu_cevir(cihaz)
    smooth_cek = _gaussian_cekirdek_3d(sigma=1.0, cihaz=cihaz)

    qc_ornekler = {}
    cv_cn_gm_toplam = np.zeros((96, 112, 96), dtype=np.float64)
    cv_ad_gm_toplam = np.zeros((96, 112, 96), dtype=np.float64)
    cv_cn_say, cv_ad_say = 0, 0
    ozet_satirlar = []

    t0 = time.time()
    for _, r in tqdm(bolme_df.iterrows(), total=len(bolme_df), desc="GM-MRF", ncols=90):
        sid = str(r["Subject ID"])
        lbl = str(r["label"])
        bolum = str(r["bolum"])
        vol = np.load(t1_cache / f"{sid}.npy").astype(np.float32)
        gm_sm, csf_sm, gm_raw, csf_raw, tiv_p = gpu_bayesyen_gmm_mrf(
            vol, log_tpm_t, mrf_cek, smooth_cek, cihaz
        )
        mask = np.abs(vol) > 1e-4
        gm_ort = float(gm_sm.astype(np.float32)[mask].mean())
        csf_ort = float(csf_sm.astype(np.float32)[mask].mean())

        np.savez_compressed(
            gm_cache / f"{sid}_gm_csf.npz",
            gm=gm_sm,
            csf=csf_sm,
            tiv_proxy=np.float32(tiv_p),
            gm_ort=np.float32(gm_ort),
            csf_ort=np.float32(csf_ort),
        )
        ozet_satirlar.append({"Subject ID": sid, "label": lbl, "gm_ort": gm_ort, "csf_ort": csf_ort, "tiv_proxy": tiv_p})

        if bolum == "cv" and lbl == "CN":
            cv_cn_gm_toplam += gm_sm.astype(np.float64)
            cv_cn_say += 1
        elif bolum == "cv" and lbl == "AD":
            cv_ad_gm_toplam += gm_sm.astype(np.float64)
            cv_ad_say += 1

        if lbl not in qc_ornekler:
            qc_ornekler[lbl] = (vol, gm_raw, csf_raw, gm_sm.astype(np.float32))

    # QC 1: 3 sinif ornekleri (T1, P_GM, P_CSF, GM_smooth)
    fig, axes = plt.subplots(3, 4, figsize=(12.0, 9.0))
    for ri, lbl in enumerate(["CN", "MCI", "AD"]):
        vol, g_r, c_r, g_s = qc_ornekler[lbl]
        z_mid = 48
        y_hip = 52
        paneller = [
            (np.rot90(vol[:, y_hip, :]), f"{lbl}: T1 Coronal", "gray", (-2.0, 2.0)),
            (np.rot90(g_r[:, y_hip, :]), f"{lbl}: P_GM Ham", "magma", (0.0, 1.0)),
            (np.rot90(c_r[:, y_hip, :]), f"{lbl}: P_CSF Ham", "viridis", (0.0, 1.0)),
            (np.rot90(g_s[z_mid, :, :]), f"{lbl}: GM Smooth Ax", "magma", (0.0, 0.85)),
        ]
        for ci, (img, baslik, cmap, (vmin, vmax)) in enumerate(paneller):
            axes[ri, ci].imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
            axes[ri, ci].set_title(baslik, fontsize=9)
            axes[ri, ci].axis("off")
    plt.suptitle("Deney 8 — Bayesyen TPM + GMM-MRF Doku Segmentasyonu QC", fontsize=11)
    plt.tight_layout()
    plt.savefig(cikti_kok / "qc_gm_segmentasyon_v6.png", dpi=135)
    plt.close(fig)

    # QC 2: Yalniz CV CN - AD GM Fark Haritasi
    fark = (cv_cn_gm_toplam / max(cv_cn_say, 1)) - (cv_ad_gm_toplam / max(cv_ad_say, 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.4))
    im1 = ax1.imshow(np.rot90(fark[:, 52, :]), cmap="hot", vmin=0.0, vmax=0.14)
    ax1.set_title("CV (CN - AD) Ortalama GM Fark Haritasi (Hipokampal Koronal)")
    ax1.axis("off")
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    im2 = ax2.imshow(np.rot90(fark[42, :, :]), cmap="hot", vmin=0.0, vmax=0.14)
    ax2.set_title("CV (CN - AD) Ortalama GM Fark Haritasi (Aksiyel)")
    ax2.axis("off")
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney8_cn_ad_gm_fark_haritasi.png", dpi=135)
    plt.close(fig)

    # Kimliksiz biyolojik tutarlilik ozeti
    oz_df = pd.DataFrame(ozet_satirlar)
    sinif_ozet = {
        lbl: {
            "N": int(len(grp)),
            "gm_ort": round(float(grp["gm_ort"].mean()), 5),
            "csf_ort": round(float(grp["csf_ort"].mean()), 5),
            "tiv_proxy_ort": round(float(grp["tiv_proxy"].mean()), 5),
        }
        for lbl, grp in oz_df.groupby("label")
    }

    smci_yol = t1_cache / "bolme_smci_pmci_5kat.csv"
    mci_ozet = {}
    if smci_yol.exists():
        mci_df = pd.read_csv(smci_yol, encoding="utf-8")[["Subject ID", "label"]].rename(columns={"label": "long_lbl"})
        mci_b = mci_df.merge(oz_df[["Subject ID", "gm_ort", "csf_ort"]], on="Subject ID", how="left")
        mci_ozet = {
            lbl: {
                "N": int(len(grp)),
                "gm_ort": round(float(grp["gm_ort"].mean()), 5),
                "csf_ort": round(float(grp["csf_ort"].mean()), 5),
            }
            for lbl, grp in mci_b.groupby("long_lbl")
        }

    kalite = {
        "sure_sn": round(time.time() - t0, 2),
        "toplam_dosya": int(len(oz_df)),
        "cn_gm_gt_ad_gm": bool(sinif_ozet["CN"]["gm_ort"] > sinif_ozet["AD"]["gm_ort"]),
        "ad_csf_gt_cn_csf": bool(sinif_ozet["AD"]["csf_ort"] > sinif_ozet["CN"]["csf_ort"]),
        "sinif_ozeti_714": sinif_ozet,
        "smci_pmci_ozeti": mci_ozet,
    }
    (cikti_kok / "gm_kalite_ozeti.json").write_text(json.dumps(kalite, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Segmentasyon tamamlandi ({kalite['sure_sn']}s). Biyolojik tutarlilik: "
          f"CN_gm={sinif_ozet['CN']['gm_ort']:.4f} > AD_gm={sinif_ozet['AD']['gm_ort']:.4f} | "
          f"AD_csf={sinif_ozet['AD']['csf_ort']:.4f} > CN_csf={sinif_ozet['CN']['csf_ort']:.4f}", flush=True)


if __name__ == "__main__":
    main()
