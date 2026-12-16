# -*- coding: utf-8 -*-
"""
dicom_onisle.py — ADNI DICOM serilerini doğrudan 3B kafa içi hacme dönüştürme ve ön işleme.

Gelişmiş adımlar:
- Subject ID ve Image ID ile dinamik DICOM serisi okuma (pydicom) + fiziksel mm aralığı
- ImageOrientationPatient / ImagePositionPatient ile kanonik radyolojik (Axial +S, Row +P, Col +L) hizalama
- En üst kafa kesitinden 150 mm aşağısını keserek boyun/çene temizliği
- Fiziksel mesafe dönüşümü (8.0 mm) ile deri/yağ/kafatası soyma ve en büyük 3B bağlı bileşen beyin maskesi
- 20 mm Gauss yumuşatmalı B1 bias alanı düzeltmesi + %1-%99 kırpma + ön-plan Z-skor normalizasyonu
- (64, 128, 128) float16 .npy çok iş parçacıklı önbellekleme ve görsel QC çıktısı
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage
import torch
import torch.nn.functional as F
from tqdm import tqdm

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass


def _otsu_esik(degerler: np.ndarray) -> float:
    """Pozitif voksel yoğunlukları için Otsu eşik değeri."""
    if degerler.size == 0:
        return 0.0
    hist, bin_kenar = np.histogram(degerler, bins=256)
    hist = hist.astype(np.float64)
    merkez = (bin_kenar[:-1] + bin_kenar[1:]) * 0.5
    toplam = hist.sum()
    if toplam <= 0:
        return float(np.median(degerler))
    w1 = np.cumsum(hist)
    w2 = toplam - w1
    m1 = np.cumsum(hist * merkez)
    m_toplam = m1[-1]
    en_iyi_var = -1.0
    en_iyi_esik = float(merkez[0])
    for i in range(len(hist) - 1):
        if w1[i] <= 0 or w2[i] <= 0:
            continue
        mu1 = m1[i] / w1[i]
        mu2 = (m_toplam - m1[i]) / w2[i]
        var = w1[i] * w2[i] * (mu1 - mu2) ** 2
        if var > en_iyi_var:
            en_iyi_var = var
            en_iyi_esik = float(merkez[i])
    return en_iyi_esik


def _multiframe_dicom_yukle(d_yol: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Enhanced Multi-Frame MR DICOM (tek .dcm, N>=2 frame) dosyasini 3B hacme cevirir."""
    ds = pydicom.dcmread(d_yol, force=True)
    arr_3d = ds.pixel_array.astype(np.float32)
    if arr_3d.ndim != 3:
        raise ValueError(f"Beklenen 3B multi-frame dizi degil ({arr_3d.shape}): {d_yol}")

    pff = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    sff = getattr(ds, "SharedFunctionalGroupsSequence", None)
    sff0 = sff[0] if (sff and len(sff) > 0) else None

    def _get_pm(fg):
        if fg is not None and hasattr(fg, "PixelMeasuresSequence") and len(fg.PixelMeasuresSequence) > 0:
            return fg.PixelMeasuresSequence[0]
        return None

    pm_shared = _get_pm(sff0)
    dilimler = []
    for k in range(arr_3d.shape[0]):
        fk = pff[k] if (pff and k < len(pff)) else None
        # ImageOrientationPatient
        iop_raw = None
        for src in (fk, sff0):
            if src is not None and hasattr(src, "PlaneOrientationSequence") and len(src.PlaneOrientationSequence) > 0:
                iop_raw = src.PlaneOrientationSequence[0].ImageOrientationPatient
                break
        if iop_raw is None:
            iop_raw = getattr(ds, "ImageOrientationPatient", None)
        # ImagePositionPatient
        ipp_raw = None
        if fk is not None and hasattr(fk, "PlanePositionSequence") and len(fk.PlanePositionSequence) > 0:
            ipp_raw = fk.PlanePositionSequence[0].ImagePositionPatient
        elif hasattr(ds, "ImagePositionPatient"):
            ipp_raw = ds.ImagePositionPatient
        if iop_raw is None or ipp_raw is None:
            raise ValueError(f"Multi-frame yon/konum eksik (frame {k}): {d_yol}")

        iop = np.array(iop_raw, dtype=np.float64)
        ipp = np.array(ipp_raw, dtype=np.float64)
        normal = np.cross(iop[:3], iop[3:6])
        proj = float(np.dot(ipp, normal))

        pm = _get_pm(fk) or pm_shared
        px = getattr(pm, "PixelSpacing", getattr(ds, "PixelSpacing", [1.0, 1.0])) if pm is not None else getattr(ds, "PixelSpacing", [1.0, 1.0])
        row_sp, col_sp = float(px[0]), float(px[1])

        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        if fk is not None and hasattr(fk, "PixelValueTransformationSequence") and len(fk.PixelValueTransformationSequence) > 0:
            pvt = fk.PixelValueTransformationSequence[0]
            slope = float(getattr(pvt, "RescaleSlope", slope) or slope)
            intercept = float(getattr(pvt, "RescaleIntercept", intercept) or intercept)
        elif sff0 is not None and hasattr(sff0, "PixelValueTransformationSequence") and len(sff0.PixelValueTransformationSequence) > 0:
            pvt = sff0.PixelValueTransformationSequence[0]
            slope = float(getattr(pvt, "RescaleSlope", slope) or slope)
            intercept = float(getattr(pvt, "RescaleIntercept", intercept) or intercept)

        dilimler.append((proj, ipp, iop, row_sp, col_sp, arr_3d[k] * slope + intercept))

    dilimler.sort(key=lambda x: x[0])
    vol = np.stack([x[5] for x in dilimler], axis=0).astype(np.float32)
    iop = dilimler[0][2]
    ilk_ipp = dilimler[0][1]
    son_ipp = dilimler[-1][1]
    projlar = np.array([x[0] for x in dilimler], dtype=np.float64)
    dz_mm = float(np.median(np.diff(projlar))) if len(dilimler) > 1 else 1.2
    dy_mm = float(dilimler[0][3])
    dx_mm = float(dilimler[0][4])
    spacings = (max(abs(dz_mm), 0.4), max(abs(dy_mm), 0.4), max(abs(dx_mm), 0.4))
    return vol, iop, ilk_ipp, son_ipp, spacings


def dicom_serisi_yukle(seri_klasoru: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """DICOM dilimlerini okur; 3B hacim, yönelim ve (dz_mm, dy_mm, dx_mm) aralığını döndürür."""
    dosyalar = sorted(glob.glob(os.path.join(str(seri_klasoru), "*.dcm")))
    if not dosyalar:
        raise FileNotFoundError(f"DICOM bulunamadı: {seri_klasoru}")

    if len(dosyalar) == 1:
        ds_head = pydicom.dcmread(dosyalar[0], stop_before_pixels=True, force=True)
        if int(getattr(ds_head, "NumberOfFrames", 1) or 1) >= 2:
            return _multiframe_dicom_yukle(dosyalar[0])

    dilimler = []
    for d_yol in dosyalar:
        ds = pydicom.dcmread(d_yol, force=True)
        if not hasattr(ds, "ImageOrientationPatient") or not hasattr(ds, "ImagePositionPatient"):
            raise ValueError(f"Eksik yönelim/konum etiketi: {d_yol}")
        iop = np.array(ds.ImageOrientationPatient, dtype=np.float64)
        ipp = np.array(ds.ImagePositionPatient, dtype=np.float64)
        row_cos = iop[:3]
        col_cos = iop[3:6]
        normal = np.cross(row_cos, col_cos)
        proj = float(np.dot(ipp, normal))

        px = getattr(ds, "PixelSpacing", [1.0, 1.0])
        row_sp, col_sp = float(px[0]), float(px[1])

        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        arr = arr * slope + intercept
        dilimler.append((proj, ipp, iop, row_sp, col_sp, arr))

    dilimler.sort(key=lambda x: x[0])

    temiz = []
    onceki_proj = None
    for item in dilimler:
        if onceki_proj is None or abs(item[0] - onceki_proj) > 1e-3:
            temiz.append(item)
            onceki_proj = item[0]

    vol = np.stack([x[5] for x in temiz], axis=0).astype(np.float32)
    iop = temiz[0][2]
    ilk_ipp = temiz[0][1]
    son_ipp = temiz[-1][1]

    if len(temiz) > 1:
        projlar = np.array([x[0] for x in temiz], dtype=np.float64)
        dz_mm = float(np.median(np.diff(projlar)))
    else:
        dz_mm = 1.2
    dy_mm = float(temiz[0][3])
    dx_mm = float(temiz[0][4])
    spacings = (max(abs(dz_mm), 0.4), max(abs(dy_mm), 0.4), max(abs(dx_mm), 0.4))
    return vol, iop, ilk_ipp, son_ipp, spacings


def kanonik_yone_cevir(
    vol: np.ndarray,
    iop: np.ndarray,
    ilk_ipp: np.ndarray,
    son_ipp: np.ndarray,
    spacings: tuple[float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Hacmi ve fiziksel voksel aralıklarını kanonik (Axial +S, Row +P, Col +L) düzene çevirir."""
    row_cos = np.array(iop[:3], dtype=np.float64)
    col_cos = np.array(iop[3:6], dtype=np.float64)
    step_vec = np.array(son_ipp - ilk_ipp, dtype=np.float64)
    norm_step = np.linalg.norm(step_vec)
    step_vec = step_vec / norm_step if norm_step > 1e-6 else np.cross(row_cos, col_cos)

    girdi_vektorler = [step_vec, col_cos, row_cos]
    hedef_vektorler = [
        np.array([0.0, 0.0, 1.0]),  # +S (Axial Z)
        np.array([0.0, 1.0, 0.0]),  # +P (Row Y)
        np.array([1.0, 0.0, 0.0]),  # +L (Col X)
    ]

    kullanilan = set()
    perm = []
    tersle = []
    for hedef in hedef_vektorler:
        en_iyi_ax, en_iyi_dot, en_iyi_isaret = -1, -1.0, 1.0
        for ax in range(3):
            if ax in kullanilan:
                continue
            d = float(np.dot(girdi_vektorler[ax], hedef))
            if abs(d) > en_iyi_dot:
                en_iyi_dot = abs(d)
                en_iyi_ax = ax
                en_iyi_isaret = 1.0 if d >= 0 else -1.0
        kullanilan.add(en_iyi_ax)
        perm.append(en_iyi_ax)
        tersle.append(en_iyi_isaret < 0)

    out = np.transpose(vol, perm)
    for ax, flip_et in enumerate(tersle):
        if flip_et:
            out = np.flip(out, axis=ax)
    yeni_spacings = (spacings[perm[0]], spacings[perm[1]], spacings[perm[2]])
    return np.ascontiguousarray(out, dtype=np.float32), yeni_spacings


def kafa_ici_beyin_cikar_ve_normla(
    vol: np.ndarray,
    spacings: tuple[float, float, float],
    hedef_sekil: tuple[int, int, int] = (64, 128, 128),
    soyma_mm: float = 8.0,
) -> np.ndarray:
    """
    1) En üst kafa kesitinden aşağıya 150 mm bırakarak boyun/çeneyi keser.
    2) 8 mm fiziksel mesafe dönüşümüyle parlak deri/kafatası halkasını soyar.
    3) 20 mm Gauss B1 bias düzeltmesi + %1-%99 kırpma + ön-plan Z-skor normalizasyonu uygular.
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

    # Superior tepe noktasından aşağıya 150 mm kesim (boyun ve alt çene temizliği)
    dz_mm = max(spacings[0], 0.4)
    z_indeksler = np.where(kafa_maske.any(axis=(1, 2)))[0]
    if z_indeksler.size == 0:
        raise ValueError("Kafa maskesi boş.")
    z_ust = int(z_indeksler.max())
    z_alt = max(0, z_ust - int(round(150.0 / dz_mm)))
    if z_alt > 0:
        kafa_maske[:z_alt, :, :] = False
        vol[:z_alt, :, :] = 0.0

    # 2B aksiyel ve 3B delik doldurma
    for z in range(z_alt, z_ust + 1):
        if kafa_maske[z].any():
            kafa_maske[z] = ndimage.binary_fill_holes(kafa_maske[z])
    kafa_maske = ndimage.binary_fill_holes(kafa_maske)

    # Fiziksel mesafe dönüşümüyle dış deri/yağ/kafatası kabuğunu soy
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
    pay = 2
    z0, y0, x0 = np.maximum(koord.min(axis=0) - pay, 0)
    z1, y1, x1 = np.minimum(koord.max(axis=0) + pay + 1, vol.shape)

    kirp_vol = vol[z0:z1, y0:y1, x0:x1].copy()
    kirp_maske = beyin_maske[z0:z1, y0:y1, x0:x1]

    # %1-%99 aykırı yoğunluk kırpma
    deg = kirp_vol[kirp_maske]
    p1, p99 = np.percentile(deg, [1.0, 99.0])
    kirp_vol = np.clip(kirp_vol, p1, p99)

    # 20 mm Gauss yumuşatmalı yerel B1 bias alanı düzeltmesi
    sigma = tuple(max(20.0 / s, 1.5) for s in spacings)
    mask_f = kirp_maske.astype(np.float32)
    num = ndimage.gaussian_filter(kirp_vol * mask_f, sigma=sigma)
    den = ndimage.gaussian_filter(mask_f, sigma=sigma)
    bias = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 1.0)
    bias_med = float(np.median(bias[kirp_maske]))
    duzeltilmis = np.zeros_like(kirp_vol, dtype=np.float32)
    duzeltilmis[kirp_maske] = kirp_vol[kirp_maske] / np.maximum(bias[kirp_maske] / max(bias_med, 1e-4), 0.25)

    # Maske içi Z-skor normalizasyonu
    beyin_deg = duzeltilmis[kirp_maske]
    ort = float(beyin_deg.mean())
    ss = float(beyin_deg.std())
    if ss < 1e-6:
        ss = 1.0
    norm_vol = np.zeros_like(duzeltilmis, dtype=np.float32)
    norm_vol[kirp_maske] = np.clip((duzeltilmis[kirp_maske] - ort) / ss, -5.0, 5.0)

    t = torch.from_numpy(norm_vol)[None, None]
    t_res = F.interpolate(t, size=hedef_sekil, mode="trilinear", align_corners=False)
    sonuc = t_res[0, 0].numpy().astype(np.float16)
    if not np.all(np.isfinite(sonuc)):
        raise ValueError("Normalizasyon sonrası NaN/Inf oluştu.")
    return sonuc


def seri_klasoru_bul(dicom_kok: Path, subject_id: str, image_id: str) -> Path:
    desen = str(dicom_kok / subject_id / "*" / "*" / f"I{image_id}")
    adaylar = glob.glob(desen)
    if not adaylar:
        raise FileNotFoundError(f"Seri klasörü yok: {desen}")
    return Path(adaylar[0])


def _tek_denek_isle(gorev: tuple[str, str, str, str, tuple[int, int, int], float, bool]):
    sid, iid, dicom_kok_s, cikti_kok_s, hedef_sekil, soyma_mm, uzerine_yaz = gorev
    hedef_dosya = Path(cikti_kok_s) / f"{sid}.npy"
    if hedef_dosya.exists() and not uzerine_yaz:
        return ("atlandi", sid, iid, None)
    try:
        seri_kl = seri_klasoru_bul(Path(dicom_kok_s), sid, iid)
        vol, iop, ilk_ipp, son_ipp, spacings = dicom_serisi_yukle(seri_kl)
        kanonik, yeni_sp = kanonik_yone_cevir(vol, iop, ilk_ipp, son_ipp, spacings)
        hazir = kafa_ici_beyin_cikar_ve_normla(kanonik, yeni_sp, hedef_sekil=hedef_sekil, soyma_mm=soyma_mm)
        np.save(hedef_dosya, hazir)
        return ("ok", sid, iid, None)
    except Exception as e:
        return ("hata", sid, iid, str(e))


def qc_gorseli_uret(manifest_df: pd.DataFrame, cikti_kok: Path, qc_yol: Path) -> None:
    """Farklı sınıf ve üreticilerden 6 örnek deneğin orta Axial/Coronal/Sagittal kesitlerini çizer."""
    secilenler = []
    kullanilan_id = set()
    for sinif in ("CN", "MCI", "AD"):
        for uretici_anahtar in ("GE", "SIEMENS", "Philips"):
            alt = manifest_df[
                (manifest_df["label"] == sinif)
                & (manifest_df["vendor"].str.contains(uretici_anahtar, case=False, na=False))
            ]
            for _, satir in alt.iterrows():
                sid = str(satir["Subject ID"])
                if sid not in kullanilan_id:
                    secilenler.append(satir)
                    kullanilan_id.add(sid)
                    break
            if len(secilenler) >= 6:
                break
        if len(secilenler) >= 6:
            break

    while len(secilenler) < min(6, len(manifest_df)):
        for _, satir in manifest_df.iterrows():
            sid = str(satir["Subject ID"])
            if sid not in kullanilan_id:
                secilenler.append(satir)
                kullanilan_id.add(sid)
                break

    n = len(secilenler)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, satir in enumerate(secilenler):
        sid = str(satir["Subject ID"])
        vol = np.load(cikti_kok / f"{sid}.npy").astype(np.float32)
        zc, yc, xc = vol.shape[0] // 2, vol.shape[1] // 2, vol.shape[2] // 2
        kesitler = [
            (vol[zc, :, :], "Axial (Z)"),
            (np.rot90(vol[:, yc, :]), "Coronal (Y)"),
            (np.rot90(vol[:, :, xc]), "Sagittal (X)"),
        ]
        for j, (img, baslik) in enumerate(kesitler):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=-2.0, vmax=2.5)
            if i == 0:
                ax.set_title(baslik, fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{sid}\n{satir['label']} | {str(satir['vendor'])[:10]}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    qc_yol.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(qc_yol, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="ADNI DICOM -> Kafa ici kanonik 3B .npy ön işleme")
    p.add_argument("--csv", default=r"c:\Users\ahmet\Desktop\tasarim-alzheimer\veri\adni_15t_240_dengeli.csv")
    p.add_argument("--dicom_kok", default=r"c:\Users\ahmet\Desktop\ADNI_Dataset\ADNI")
    p.add_argument("--cikti", default=r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_240_15t")
    p.add_argument("--qc_yol", default=r"c:\Users\ahmet\Desktop\tasarim-alzheimer\adni_egitim\cikti\qc_ornekler_240.png")
    p.add_argument("--derinlik", type=int, default=64)
    p.add_argument("--boyut", type=int, default=128)
    p.add_argument("--soyma_mm", type=float, default=8.0)
    p.add_argument("--isci", type=int, default=6)
    p.add_argument("--uzerine_yaz", action="store_true")
    args = p.parse_args()

    df = pd.read_csv(args.csv, encoding="utf-8")
    cikti_kok = Path(args.cikti)
    cikti_kok.mkdir(parents=True, exist_ok=True)
    hedef_sekil = (args.derinlik, args.boyut, args.boyut)

    gorevler = [
        (str(r["Subject ID"]), str(r["Image ID"]), args.dicom_kok, args.cikti, hedef_sekil, args.soyma_mm, args.uzerine_yaz)
        for _, r in df.iterrows()
    ]

    hatalar = []
    islenen = 0
    atlanan = 0
    with ProcessPoolExecutor(max_workers=max(1, args.isci)) as havuz:
        isler = [havuz.submit(_tek_denek_isle, g) for g in gorevler]
        for fut in tqdm(as_completed(isler), total=len(isler), desc="Kafa Ici DICOM On Isleme"):
            durum, sid, iid, err = fut.result()
            if durum == "ok":
                islenen += 1
            elif durum == "atlandi":
                atlanan += 1
            else:
                hatalar.append({"Subject ID": sid, "Image ID": iid, "hata": err})

    ozet = {
        "toplam": len(df),
        "islenen": islenen,
        "atlanan_mevcut": atlanan,
        "hatali": len(hatalar),
        "hedef_sekil": list(hedef_sekil),
        "soyma_mm": args.soyma_mm,
        "hatalar": hatalar,
    }
    with open(cikti_kok / "onisleme_ozeti.json", "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)

    if len(hatalar) == 0:
        qc_gorseli_uret(df, cikti_kok, Path(args.qc_yol))
        print(f"TAMAMLANDI: {len(df)}/{len(df)} hacim hazir ({hedef_sekil}, soyma={args.soyma_mm}mm). QC -> {args.qc_yol}")
    else:
        print(f"UYARI: {len(hatalar)} hata olustu. Ilk hata: {hatalar[0]}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
