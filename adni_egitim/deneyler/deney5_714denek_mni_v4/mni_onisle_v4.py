# -*- coding: utf-8 -*-
"""
mni_onisle_v4.py — Tüm 714 (1.5T) ADNI deneği için:
  1) Sızıntısız manifest + dengeli 90 kilitli test + 624 üzerinde 5-kat tabakalı bölme (PROTOKOL K1/K2)
  2) Paralel CPU beyin çıkarma (150mm tepe kesimi, 8mm mesafe kabuk soyma, B1 bias düzeltmesi)
  3) Tarayıcı üreticisi (GE/SIEMENS/Philips) arası Nyúl-Udupa parça-doğrusal yoğunluk uyumlaması
  4) 1.8 mm fiziksel izotropik merkezleme -> (112, 128, 112)
  5) Yalnız CV CN deneklerinden şablon çıkarımı + RTX 4060 GPU üzerinde 2-ölçekli 12-DOF afin stereotaktik kayıt
  6) Sabit şablon kutusundan (96, 112, 96) kırpma, z-skorlama, önbellekleme ve QC görselleştirme
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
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

from adni_egitim.ortak.dicom_onisle import (  # noqa: E402
    _otsu_esik,
    dicom_serisi_yukle,
    kanonik_yone_cevir,
    seri_klasoru_bul,
)

VARSAYILAN_SECIM_CSV = Path(r"c:\Users\ahmet\Downloads\baseline_selection.csv")
VARSAYILAN_MANIFEST = KOK / "veri" / "adni_15t_714_tum.csv"
VARSAYILAN_DICOM = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\ADNI")
VARSAYILAN_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_mni_v4")
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney5_714denek_mni_v4"

NYUL_KAYNAK_YUZDELIKLER = np.array([5.0, 25.0, 50.0, 75.0, 95.0], dtype=np.float32)
NYUL_HEDEF_ISARETCILER = np.array([-1.45, -0.55, 0.0, 0.58, 1.50], dtype=np.float32)


def _uretici_grubu(vendor: str) -> str:
    v = str(vendor).upper()
    if "GE" in v:
        return "GE"
    if "SIEMENS" in v:
        return "SIEMENS"
    if "PHILIPS" in v:
        return "PHILIPS"
    return "OTHER"


def manifest_olustur(
    secim_csv: Path,
    dicom_kok: Path,
    hedef_csv: Path,
) -> pd.DataFrame:
    df = pd.read_csv(secim_csv, encoding="utf-8")
    df["field"] = df["field"].astype(str).str.strip()
    df = df[(df["field"] == "1.5") & (df["label"].isin(["CN", "MCI", "AD"]))].copy()

    disk_denekler = set(os.listdir(dicom_kok))
    secilenler = []
    gorulen_id = set()

    for _, satir in df.iterrows():
        sid = str(satir["Subject ID"]).strip()
        if sid in gorulen_id or sid not in disk_denekler:
            continue
        iid = str(satir["Image ID"]).strip()
        if iid.endswith(".0"):
            iid = iid[:-2]
        desen = str(dicom_kok / sid / "*" / "*" / f"I{iid}" / "*.dcm")
        if glob.glob(desen):
            satir_kopya = satir.copy()
            satir_kopya["Image ID"] = iid
            secilenler.append(satir_kopya)
            gorulen_id.add(sid)

    out_df = pd.DataFrame(secilenler).reset_index(drop=True)
    assert not out_df["Subject ID"].duplicated().any(), "Mükerrer Subject ID!"
    hedef_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(hedef_csv, index=False, encoding="utf-8")
    return out_df


def bolme_ve_harita_olustur(
    manifest_df: pd.DataFrame,
    bolme_tam_csv: Path,
    harita_csv: Path,
    tohum: int = 2026,
    sinif_basi_test: int = 30,
) -> pd.DataFrame:
    """
    PROTOKOL K1 & K2: Şablon çıkarımından ÖNCE 90 dengeli test (30 CN + 30 MCI + 30 AD)
    ve kalan havuzda 5-kat tabakalı CV bölmesi üretir; 0 kesişimi doğrular.
    """
    df = manifest_df.copy().reset_index(drop=True)
    assert not df["Subject ID"].duplicated().any(), "Manifestte mükerrer Subject ID var!"

    df["_vendor_grp"] = df["vendor"].map(_uretici_grubu)
    df["_age_num"] = pd.to_numeric(df["Age"], errors="coerce").fillna(df["Age"].median())
    df["_age_q"] = pd.qcut(df["_age_num"], q=3, labels=["Y0", "Y1", "Y2"], duplicates="drop").astype(str)

    test_indeksler = []
    for sinif in ("CN", "MCI", "AD"):
        alt_idx = df.index[df["label"] == sinif].to_numpy()
        alt_tab = df.loc[alt_idx, "_vendor_grp"] + "_" + df.loc[alt_idx, "_age_q"]
        # Küçük alt tabakaları üretici seviyesine indir
        sayim = alt_tab.value_counts()
        alt_tab = alt_tab.where(alt_tab.map(sayim) >= 2, df.loc[alt_idx, "_vendor_grp"])
        sayim2 = alt_tab.value_counts()
        if (sayim2 < 2).any():
            alt_tab = pd.Series([sinif] * len(alt_idx), index=alt_idx)

        sss = StratifiedShuffleSplit(n_splits=1, test_size=sinif_basi_test, random_state=tohum)
        _, sec_pos = next(sss.split(alt_idx, alt_tab))
        test_indeksler.extend(alt_idx[sec_pos].tolist())

    df["bolum"] = "cv"
    df.loc[test_indeksler, "bolum"] = "test"
    df["val_kat"] = -1

    cv_df = df[df["bolum"] == "cv"].copy().reset_index(drop=True)
    cv_tab = cv_df["label"] + "_" + cv_df["_vendor_grp"]
    cv_say = cv_tab.value_counts()
    cv_tab = cv_tab.where(cv_tab.map(cv_say) >= 5, cv_df["label"])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=tohum)
    for kat_no, (_, val_pos) in enumerate(skf.split(cv_df, cv_tab)):
        val_sid = set(cv_df.iloc[val_pos]["Subject ID"])
        df.loc[df["Subject ID"].isin(val_sid), "val_kat"] = kat_no

    df = df.drop(columns=["_vendor_grp", "_age_num", "_age_q"])

    test_sid = set(df[df["bolum"] == "test"]["Subject ID"])
    cv_sid = set(df[df["bolum"] == "cv"]["Subject ID"])
    assert len(test_sid & cv_sid) == 0, "Test ve CV kesişiyor!"
    for k in range(5):
        tr_sid = set(df[(df["bolum"] == "cv") & (df["val_kat"] != k)]["Subject ID"])
        va_sid = set(df[(df["bolum"] == "cv") & (df["val_kat"] == k)]["Subject ID"])
        assert len(tr_sid & va_sid) == 0, f"Kat {k}: train/val kesişiyor!"
        assert len(tr_sid & test_sid) == 0, f"Kat {k}: train/test kesişiyor!"
        assert len(va_sid & test_sid) == 0, f"Kat {k}: val/test kesişiyor!"

    bolme_tam_csv.parent.mkdir(parents=True, exist_ok=True)
    harita_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(bolme_tam_csv, index=False, encoding="utf-8")
    df[["Subject ID", "bolum", "val_kat"]].to_csv(harita_csv, index=False, encoding="utf-8")
    return df


def _nyul_udupa_uyumla_ve_zskor(duzeltilmis: np.ndarray, beyin_maske: np.ndarray) -> np.ndarray:
    """Tarayıcı kaynaklı kontrast kaymalarını gidermek için 5 yüzdelik noktasını eşler ve z-skorlar."""
    fg = duzeltilmis[beyin_maske]
    p_src = np.percentile(fg, NYUL_KAYNAK_YUZDELIKLER).astype(np.float32)
    # Tekdüze artış garantisi (sıfır aralıklı bölgede çökme olmaması için)
    for i in range(1, len(p_src)):
        if p_src[i] <= p_src[i - 1] + 1e-5:
            p_src[i] = p_src[i - 1] + 1e-4

    # Parça-doğrusal haritalama (düşük/üst kuyruklar doğrusal dışkestirim ile korunur)
    eslenmis = np.interp(fg, p_src, NYUL_HEDEF_ISARETCILER).astype(np.float32)
    # Uç kuyruklarda aşırı kesmeyi önlemek için düşük ve yüksek uç eğimleri ekle
    alt_m = fg < p_src[0]
    if np.any(alt_m):
        egim_alt = (NYUL_HEDEF_ISARETCILER[1] - NYUL_HEDEF_ISARETCILER[0]) / max(p_src[1] - p_src[0], 1e-4)
        eslenmis[alt_m] = NYUL_HEDEF_ISARETCILER[0] + egim_alt * (fg[alt_m] - p_src[0])
    ust_m = fg > p_src[-1]
    if np.any(ust_m):
        egim_ust = (NYUL_HEDEF_ISARETCILER[-1] - NYUL_HEDEF_ISARETCILER[-2]) / max(p_src[-1] - p_src[-2], 1e-4)
        eslenmis[ust_m] = NYUL_HEDEF_ISARETCILER[-1] + egim_ust * (fg[ust_m] - p_src[-1])

    ort = float(eslenmis.mean())
    ss = float(eslenmis.std())
    if ss < 1e-6:
        ss = 1.0
    cikti = np.zeros_like(duzeltilmis, dtype=np.float32)
    cikti[beyin_maske] = np.clip((eslenmis - ort) / ss, -4.5, 4.5)
    return cikti


def fiziksel_izotropik_beyin_hazirla(
    vol: np.ndarray,
    spacings: tuple[float, float, float],
    izotropik_mm: float = 1.8,
    izgara_sekil: tuple[int, int, int] = (112, 128, 112),
    soyma_mm: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    1) Superior'dan 150mm aşağısını keserek boyun/çene temizliği
    2) 8mm fiziksel mesafe dönüşümüyle kafa derisi/kafatası soyma + en büyük bağlı bileşen
    3) 20mm Gauss B1 bias düzeltmesi + Nyúl-Udupa üretici uyumlaması + maske içi Z-skor
    4) Beyin ağırlık merkezini 1.8 mm fiziksel izotropik (112, 128, 112) uzayına merkezleme
    """
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    poz = vol[vol > 0]
    if poz.size < 200:
        raise ValueError("Geçerli ön-plan vokseli bulunamadı.")

    esik = max(_otsu_esik(poz) * 0.45, float(np.percentile(poz, 15)))
    kafa_maske = vol > esik
    etiketler, sayi = ndimage.label(kafa_maske)
    if sayi > 0:
        boyutlar = np.bincount(etiketler.ravel())
        boyutlar[0] = 0
        kafa_maske = etiketler == int(np.argmax(boyutlar))

    dz_mm = max(spacings[0], 0.4)
    z_indeksler = np.where(kafa_maske.any(axis=(1, 2)))[0]
    if z_indeksler.size == 0:
        raise ValueError("Kafa maskesi boş.")
    z_ust = int(z_indeksler.max())
    z_alt = max(0, z_ust - int(round(150.0 / dz_mm)))
    if z_alt > 0:
        kafa_maske[:z_alt, :, :] = False
        vol[:z_alt, :, :] = 0.0

    for z in range(z_alt, z_ust + 1):
        if kafa_maske[z].any():
            kafa_maske[z] = ndimage.binary_fill_holes(kafa_maske[z])
    kafa_maske = ndimage.binary_fill_holes(kafa_maske)

    mesafe_mm = ndimage.distance_transform_edt(kafa_maske, sampling=spacings)
    beyin_maske = mesafe_mm >= soyma_mm
    et2, s2 = ndimage.label(beyin_maske)
    if s2 > 0:
        boy2 = np.bincount(et2.ravel())
        boy2[0] = 0
        beyin_maske = et2 == int(np.argmax(boy2))

    if int(beyin_maske.sum()) < 5000:
        beyin_maske = kafa_maske

    koord = np.argwhere(beyin_maske)
    pay = 3
    z0, y0, x0 = np.maximum(koord.min(axis=0) - pay, 0)
    z1, y1, x1 = np.minimum(koord.max(axis=0) + pay + 1, vol.shape)

    kirp_vol = vol[z0:z1, y0:y1, x0:x1].copy()
    kirp_maske = beyin_maske[z0:z1, y0:y1, x0:x1]

    deg = kirp_vol[kirp_maske]
    p1, p99 = np.percentile(deg, [1.0, 99.0])
    kirp_vol = np.clip(kirp_vol, p1, p99)

    sigma = tuple(max(20.0 / s, 1.5) for s in spacings)
    mask_f = kirp_maske.astype(np.float32)
    num = ndimage.gaussian_filter(kirp_vol * mask_f, sigma=sigma)
    den = ndimage.gaussian_filter(mask_f, sigma=sigma)
    bias = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 1.0)
    bias_med = float(np.median(bias[kirp_maske]))
    duzeltilmis = np.zeros_like(kirp_vol, dtype=np.float32)
    duzeltilmis[kirp_maske] = kirp_vol[kirp_maske] / np.maximum(bias[kirp_maske] / max(bias_med, 1e-4), 0.25)

    norm_vol = _nyul_udupa_uyumla_ve_zskor(duzeltilmis, kirp_maske)

    # Fiziksel 1.8 mm izotropik ızgara üzerine merkezle (gerçek baş açısı ve ölçeği korunur!)
    kd, kh, kw = kirp_vol.shape
    merkez = np.argwhere(kirp_maske).mean(axis=0)  # (cz, cy, cx)
    td, th, tw = izgara_sekil

    # Hedef grid koordinatlarının girdi normalize [-1, 1] eksenlerindeki karşılıkları
    gz = (merkez[0] + (np.arange(td, dtype=np.float32) - (td - 1) * 0.5) * (izotropik_mm / spacings[0]))
    gy = (merkez[1] + (np.arange(th, dtype=np.float32) - (th - 1) * 0.5) * (izotropik_mm / spacings[1]))
    gx = (merkez[2] + (np.arange(tw, dtype=np.float32) - (tw - 1) * 0.5) * (izotropik_mm / spacings[2]))

    nz = (2.0 * gz / max(kd - 1, 1)) - 1.0
    ny = (2.0 * gy / max(kh - 1, 1)) - 1.0
    nx = (2.0 * gx / max(kw - 1, 1)) - 1.0

    zz, yy, xx = np.meshgrid(nz, ny, nx, indexing="ij")
    grid = np.stack([xx, yy, zz], axis=-1)[None]  # (1, td, th, tw, 3) -> X, Y, Z sırası

    t_vol = torch.from_numpy(norm_vol)[None, None]
    t_msk = torch.from_numpy(mask_f)[None, None]
    t_grid = torch.from_numpy(grid.astype(np.float32))

    iso_vol = F.grid_sample(t_vol, t_grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0].numpy()
    iso_msk = (
        F.grid_sample(t_msk, t_grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0].numpy() >= 0.5
    )
    iso_vol[~iso_msk] = 0.0

    if not np.all(np.isfinite(iso_vol)):
        raise ValueError("İzotropik örnekleme sonrası NaN/Inf!")
    return iso_vol.astype(np.float16), iso_msk.astype(np.uint8)


def _asama_a_tek_denek(gorev: tuple[str, str, str, str, bool]):
    sid, iid, dicom_kok_s, gecici_kok_s, uzerine_yaz = gorev
    vol_yol = Path(gecici_kok_s) / f"{sid}.npy"
    msk_yol = Path(gecici_kok_s) / f"{sid}_m.npy"
    if vol_yol.exists() and msk_yol.exists() and not uzerine_yaz:
        return ("atlandi", sid, iid, None)
    try:
        seri_kl = seri_klasoru_bul(Path(dicom_kok_s), sid, iid)
        vol, iop, ilk_ipp, son_ipp, spacings = dicom_serisi_yukle(seri_kl)
        kanonik, yeni_sp = kanonik_yone_cevir(vol, iop, ilk_ipp, son_ipp, spacings)
        iso_v, iso_m = fiziksel_izotropik_beyin_hazirla(kanonik, yeni_sp)
        np.save(vol_yol, iso_v)
        np.save(msk_yol, iso_m)
        return ("ok", sid, iid, None)
    except Exception as e:
        return ("hata", sid, iid, str(e))


def _ncc_batch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(B, 1, D, H, W) ile (1, 1, D, H, W) arası batch-bazlı Normalize Çapraz Korelasyon."""
    x_f = x.flatten(1)
    y_f = y.flatten(1)
    xm = x_f - x_f.mean(dim=1, keepdim=True)
    ym = y_f - y_f.mean(dim=1, keepdim=True)
    num = torch.sum(xm * ym, dim=1)
    den = torch.sqrt(torch.sum(xm * xm, dim=1) * torch.sum(ym * ym, dim=1) + 1e-8)
    return num / den


@torch.enable_grad()
def mni_afin_kayit_gpu(
    vols_np: np.ndarray,
    msks_np: np.ndarray,
    sablon_t: torch.Tensor,
    sablon_m: torch.Tensor,
    cihaz: torch.device,
    batch_boyut: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    GPU üzerinde 2-ölçekli (56x64x56 -> 112x128x112) 12-DOF afin kayıt uygular.
    Döndürür: (kayitli_vols, kayitli_msks, pre_ncc, post_ncc, dets)
    """
    n = len(vols_np)
    kayitli_vols = np.empty(vols_np.shape, dtype=np.float16)
    kayitli_msks = np.empty(msks_np.shape, dtype=np.uint8)
    pre_ncc_tum = np.zeros(n, dtype=np.float32)
    post_ncc_tum = np.zeros(n, dtype=np.float32)
    det_tum = np.ones(n, dtype=np.float32)

    sab_kaba = F.avg_pool3d(sablon_t, kernel_size=2)
    sab_m_kaba = F.avg_pool3d(sablon_m, kernel_size=2)
    kimlik_base = torch.tensor(
        [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]],
        device=cihaz,
        dtype=torch.float32,
    )

    for bas in range(0, n, batch_boyut):
        bit = min(bas + batch_boyut, n)
        b_len = bit - bas
        v_b = torch.from_numpy(vols_np[bas:bit].astype(np.float32)).unsqueeze(1).to(cihaz)
        m_b = torch.from_numpy(msks_np[bas:bit].astype(np.float32)).unsqueeze(1).to(cihaz)

        with torch.no_grad():
            pre_ncc = _ncc_batch(v_b, sablon_t)

        v_kaba = F.avg_pool3d(v_b, kernel_size=2)
        m_kaba = F.avg_pool3d(m_b, kernel_size=2)

        delta = torch.zeros((b_len, 3, 4), device=cihaz, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.012)

        # Kaba ölçek (35 iterasyon)
        for _ in range(35):
            opt.zero_grad(set_to_none=True)
            theta = kimlik_base + delta
            grid = F.affine_grid(theta, size=v_kaba.shape, align_corners=False)
            wv = F.grid_sample(v_kaba, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            wm = F.grid_sample(m_kaba, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            ncc_l = (1.0 - _ncc_batch(wv, sab_kaba)).sum()
            mse_l = 0.4 * torch.mean((wm - sab_m_kaba) ** 2, dim=(1, 2, 3, 4)).sum()
            reg_a = 0.08 * torch.sum(delta[:, :, :3] ** 2)
            reg_t = 0.05 * torch.sum(delta[:, :, 3] ** 2)
            (ncc_l + mse_l + reg_a + reg_t).backward()
            opt.step()

        # İnce ölçek (35 iterasyon)
        for _ in range(35):
            opt.zero_grad(set_to_none=True)
            theta = kimlik_base + delta
            grid = F.affine_grid(theta, size=v_b.shape, align_corners=False)
            wv = F.grid_sample(v_b, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            wm = F.grid_sample(m_b, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            ncc_l = (1.0 - _ncc_batch(wv, sablon_t)).sum()
            mse_l = 0.4 * torch.mean((wm - sablon_m) ** 2, dim=(1, 2, 3, 4)).sum()
            reg_a = 0.08 * torch.sum(delta[:, :, :3] ** 2)
            reg_t = 0.05 * torch.sum(delta[:, :, 3] ** 2)
            (ncc_l + mse_l + reg_a + reg_t).backward()
            opt.step()

        with torch.no_grad():
            theta = kimlik_base + delta
            mats = theta[:, :, :3]
            dets = torch.det(mats)
            grid = F.affine_grid(theta, size=v_b.shape, align_corners=False)
            wv = F.grid_sample(v_b, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            wm = F.grid_sample(m_b, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            post_ncc = _ncc_batch(wv, sablon_t)

            # Güvenlik koruması: bozulma olursa kimliğe geri dön
            gecerli = (post_ncc >= (pre_ncc - 0.005)) & (dets >= 0.68) & (dets <= 1.42)
            if not bool(gecerli.all()):
                wv = torch.where(gecerli.view(-1, 1, 1, 1, 1), wv, v_b)
                wm = torch.where(gecerli.view(-1, 1, 1, 1, 1), wm, m_b)
                post_ncc = torch.where(gecerli, post_ncc, pre_ncc)
                dets = torch.where(gecerli, dets, torch.ones_like(dets))

            kayitli_vols[bas:bit] = wv[:, 0].half().cpu().numpy()
            kayitli_msks[bas:bit] = (wm[:, 0] >= 0.45).to(torch.uint8).cpu().numpy()
            pre_ncc_tum[bas:bit] = pre_ncc.cpu().numpy()
            post_ncc_tum[bas:bit] = post_ncc.cpu().numpy()
            det_tum[bas:bit] = dets.cpu().numpy()

    return kayitli_vols, kayitli_msks, pre_ncc_tum, post_ncc_tum, det_tum


def qc_mni_ciz(
    bolme_df: pd.DataFrame,
    cache_kok: Path,
    sablon_kirp: np.ndarray,
    ncc_sozluk: dict[str, tuple[float, float]],
    qc_yol: Path,
) -> None:
    secilenler = []
    gorulen = set()
    for sinif in ("CN", "MCI", "AD"):
        for anahtar in ("GE", "SIEMENS", "Philips"):
            alt = bolme_df[
                (bolme_df["label"] == sinif)
                & (bolme_df["vendor"].astype(str).str.contains(anahtar, case=False, na=False))
            ]
            for _, satir in alt.iterrows():
                sid = str(satir["Subject ID"])
                if sid not in gorulen:
                    secilenler.append(satir)
                    gorulen.add(sid)
                    break
            if len(secilenler) >= 6:
                break
        if len(secilenler) >= 6:
            break

    fig, axes = plt.subplots(len(secilenler), 3, figsize=(10.5, 3.0 * len(secilenler)))
    if len(secilenler) == 1:
        axes = axes[None, :]

    d, h, w = sablon_kirp.shape
    sab_mask = np.abs(sablon_kirp) > 0.15

    for idx, satir in enumerate(secilenler):
        sid = str(satir["Subject ID"])
        vol = np.load(cache_kok / f"{sid}.npy").astype(np.float32)
        pre_n, post_n = ncc_sozluk.get(sid, (0.0, 0.0))

        ax_img = vol[d // 2]
        cor_img = np.rot90(vol[:, h // 2, :])
        sag_img = np.rot90(vol[:, :, w // 2])

        ax_c = sab_mask[d // 2]
        cor_c = np.rot90(sab_mask[:, h // 2, :])
        sag_c = np.rot90(sab_mask[:, :, w // 2])

        paneller = [
            (ax_img, ax_c, f"{satir['label']} | {_uretici_grubu(satir['vendor'])} | Axial"),
            (cor_img, cor_c, f"NCC {pre_n:.3f}->{post_n:.3f} | Coronal"),
            (sag_img, sag_c, f"Yas {satir['Age']} | Sagittal"),
        ]
        for j, (im, kontur, baslik) in enumerate(paneller):
            ax = axes[idx, j]
            ax.imshow(im, cmap="gray", vmin=-2.5, vmax=2.5)
            ax.contour(kontur.astype(float), levels=[0.5], colors="lime", linewidths=0.7, alpha=0.75)
            ax.set_title(baslik, fontsize=8.5)
            ax.axis("off")

    plt.tight_layout()
    qc_yol.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(qc_yol, dpi=135, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="ADNI 714 denek MNI v4 onisleme ve afin kayit")
    p.add_argument("--secim_csv", default=str(VARSAYILAN_SECIM_CSV))
    p.add_argument("--manifest", default=str(VARSAYILAN_MANIFEST))
    p.add_argument("--dicom_kok", default=str(VARSAYILAN_DICOM))
    p.add_argument("--cache_kok", default=str(VARSAYILAN_CACHE))
    p.add_argument("--cikti_kok", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--isci", type=int, default=10)
    p.add_argument("--batch_gpu", type=int, default=24)
    p.add_argument("--tohum", type=int, default=2026)
    p.add_argument("--uzerine_yaz", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    cache_kok = Path(args.cache_kok)
    cikti_kok = Path(args.cikti_kok)
    gecici_kok = cache_kok / "_gecici_iso"
    gecici_kok.mkdir(parents=True, exist_ok=True)
    cikti_kok.mkdir(parents=True, exist_ok=True)

    # 1. Manifest ve Sızıntısız Bölme (ŞABLON ÇIKARIMINDAN ÖNCE!)
    manifest_df = manifest_olustur(Path(args.secim_csv), Path(args.dicom_kok), Path(args.manifest))
    print(f"Manifest hazir: N={len(manifest_df)} | {manifest_df['label'].value_counts().to_dict()}", flush=True)

    bolme_tam_csv = cache_kok / "bolme_714_5kat.csv"
    harita_csv = cikti_kok / "bolme_haritasi_714.csv"
    bolme_df = bolme_ve_harita_olustur(manifest_df, bolme_tam_csv, harita_csv, tohum=args.tohum, sinif_basi_test=30)
    print(
        f"Bolme hazir (0 kesisim): CV={len(bolme_df[bolme_df['bolum']=='cv'])} "
        f"{bolme_df[bolme_df['bolum']=='cv']['label'].value_counts().to_dict()} | "
        f"Test={len(bolme_df[bolme_df['bolum']=='test'])} "
        f"{bolme_df[bolme_df['bolum']=='test']['label'].value_counts().to_dict()}",
        flush=True,
    )

    # Zaten tam 714 çıktı dosyası varsa tekrar çalışma kontrolü
    hepsi_var = all((cache_kok / f"{sid}.npy").exists() for sid in bolme_df["Subject ID"].astype(str))
    if hepsi_var and (cache_kok / "_sablon_mni_benzeri.npy").exists() and not args.uzerine_yaz:
        print("Tum 714 kayitli MNI hacmi zaten mevcut.", flush=True)
        return

    # 2. Aşama A: Paralel CPU fiziksel beyin çıkarma + Nyúl-Udupa + 1.8mm izotropik merkezleme
    gorevler = [
        (str(r["Subject ID"]), str(r["Image ID"]), str(args.dicom_kok), str(gecici_kok), args.uzerine_yaz)
        for _, r in bolme_df.iterrows()
    ]
    hatalar = []
    ok_say, atl_say = 0, 0
    print(f"Asama A basliyor ({len(gorevler)} denek, {args.isci} isci)...", flush=True)
    with ProcessPoolExecutor(max_workers=args.isci) as havuz:
        isler = [havuz.submit(_asama_a_tek_denek, g) for g in gorevler]
        for fut in tqdm(as_completed(isler), total=len(isler), desc="Asama A (CPU)"):
            durum, sid, iid, err = fut.result()
            if durum == "ok":
                ok_say += 1
            elif durum == "atlandi":
                atl_say += 1
            else:
                hatalar.append((sid, iid, err))
    print(f"Asama A bitti ({time.time() - t0:.1f}s): ok={ok_say}, atlandi={atl_say}, hata={len(hatalar)}", flush=True)
    if hatalar:
        for h in hatalar[:10]:
            print(f"  [HATA] {h}", flush=True)
        raise RuntimeError(f"Asama A icinde {len(hatalar)} hata olustu!")

    # 3. Aşama B: Yalnızca CV CN denekleriyle şablon üret + tüm 714'ü GPU'da 12-DOF kaydet
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Asama B basliyor (Cihaz: {cihaz})...", flush=True)

    sidler = bolme_df["Subject ID"].astype(str).tolist()
    n = len(sidler)
    iso_vols = np.empty((n, 112, 128, 112), dtype=np.float16)
    iso_msks = np.empty((n, 112, 128, 112), dtype=np.uint8)
    for i, sid in enumerate(sidler):
        iso_vols[i] = np.load(gecici_kok / f"{sid}.npy")
        iso_msks[i] = np.load(gecici_kok / f"{sid}_m.npy")

    # Sadece bolum == 'cv' ve label == 'CN' olanlardan şablon oluştur (ZERO test leakage!)
    cv_cn_idx = bolme_df.index[(bolme_df["bolum"] == "cv") & (bolme_df["label"] == "CN")].to_numpy()
    v_cn = iso_vols[cv_cn_idx].astype(np.float32)
    m_cn = iso_msks[cv_cn_idx].astype(np.float32)
    t0_vol = v_cn.mean(axis=0)
    t0_msk = m_cn.mean(axis=0)
    t0_sym = 0.5 * (t0_vol + t0_vol[:, :, ::-1])
    m0_sym = 0.5 * (t0_msk + t0_msk[:, :, ::-1])

    sab0_t = torch.from_numpy(t0_sym.astype(np.float32))[None, None].to(cihaz)
    sab0_m = torch.from_numpy(m0_sym.astype(np.float32))[None, None].to(cihaz)

    # Geçiş 1: CV CN grubunu T0'a hizala -> keskin T_atlas üret
    cn_kay_v, cn_kay_m, cn_pre, cn_post, _ = mni_afin_kayit_gpu(
        v_cn, m_cn, sab0_t, sab0_m, cihaz=cihaz, batch_boyut=args.batch_gpu
    )
    print(
        f"Sablon Gecis 1 (CV CN N={len(cv_cn_idx)}): Ort NCC {cn_pre.mean():.4f} -> {cn_post.mean():.4f}",
        flush=True,
    )
    t1_vol = cn_kay_v.mean(axis=0, dtype=np.float32)
    t1_msk = cn_kay_m.mean(axis=0, dtype=np.float32)
    t_atlas = 0.5 * (t1_vol + t1_vol[:, :, ::-1])
    m_atlas_prob = 0.5 * (t1_msk + t1_msk[:, :, ::-1])
    m_atlas = (m_atlas_prob > 0.35).astype(np.float32)

    sab_t = torch.from_numpy(t_atlas.astype(np.float32))[None, None].to(cihaz)
    sab_m = torch.from_numpy((m_atlas_prob > 0.35).astype(np.float32))[None, None].to(cihaz)

    # Geçiş 2: Tüm 714 denek sabit T_atlas'a 12-DOF afin kaydedilir
    t_kay = time.time()
    kay_vols, kay_msks, pre_ncc, post_ncc, dets = mni_afin_kayit_gpu(
        iso_vols, iso_msks, sab_t, sab_m, cihaz=cihaz, batch_boyut=args.batch_gpu
    )
    geri_donen = int(np.sum(dets == 1.0))
    print(
        f"Asama B Kayit Tamam ({time.time() - t_kay:.1f}s): N={n} | "
        f"Ort NCC {pre_ncc.mean():.4f} -> {post_ncc.mean():.4f} | "
        f"Kimlige donen={geri_donen}",
        flush=True,
    )

    # Sabit şablon maskesi sınır kutusu (PROTOKOL Madde 3 — herkeste aynı koordinat çerçevesi)
    koord = np.argwhere(m_atlas > 0.5)
    pay = 3
    z0, y0, x0 = np.maximum(koord.min(axis=0) - pay, 0)
    z1, y1, x1 = np.minimum(koord.max(axis=0) + pay + 1, m_atlas.shape)
    m_atlas_kirp = m_atlas[z0:z1, y0:y1, x0:x1] > 0.5

    # Şablonu da aynı son uzaya (96, 112, 96) yeniden örnekle ve kaydet
    def _kirp_ve_96_112_96(hacim: np.ndarray, msk_k: np.ndarray) -> np.ndarray:
        alt = hacim[z0:z1, y0:y1, x0:x1].astype(np.float32)
        t_alt = torch.from_numpy(alt)[None, None]
        t_res = F.interpolate(t_alt, size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].numpy()
        t_m_res = (
            F.interpolate(torch.from_numpy(msk_k.astype(np.float32))[None, None], size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].numpy()
            >= 0.5
        )
        fg_m = t_m_res & (np.abs(t_res) > 1e-4)
        if int(fg_m.sum()) < 1000:
            fg_m = t_m_res
        vals = t_res[fg_m]
        mu = float(vals.mean())
        sd = float(vals.std())
        if sd < 1e-6:
            sd = 1.0
        son = np.zeros_like(t_res, dtype=np.float32)
        son[fg_m] = np.clip((t_res[fg_m] - mu) / sd, -5.0, 5.0)
        return son.astype(np.float16)

    sablon_son = _kirp_ve_96_112_96(t_atlas, m_atlas_kirp)
    np.save(cache_kok / "_sablon_mni_benzeri.npy", sablon_son)

    ncc_sozluk = {}
    for i, sid in enumerate(tqdm(sidler, desc="Kirpma & Kaydetme (96,112,96)")):
        k_msk = (kay_msks[i, z0:z1, y0:y1, x0:x1] > 0) & m_atlas_kirp
        hazir = _kirp_ve_96_112_96(kay_vols[i], k_msk)
        np.save(cache_kok / f"{sid}.npy", hazir)
        ncc_sozluk[sid] = (float(pre_ncc[i]), float(post_ncc[i]))

    # Geçici klasörü temizle
    shutil.rmtree(gecici_kok, ignore_errors=True)

    # QC görselini üret
    qc_yol = cikti_kok / "qc_mni_hizalama_v4.png"
    qc_mni_ciz(bolme_df, cache_kok, sablon_son.astype(np.float32), ncc_sozluk, qc_yol)

    print(f"MNI v4 onisleme tamamen tamamlandi ({time.time() - t0:.1f}s) -> {cache_kok}", flush=True)
    print(f"QC gorseli -> {qc_yol}", flush=True)


if __name__ == "__main__":
    main()
