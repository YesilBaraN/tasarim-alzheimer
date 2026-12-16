# -*- coding: utf-8 -*-
"""
onisle_3t_mni_ve_gm.py — Adım 1b:
  Bagimsiz 3.0T denekleri icin (mevcut 714 1.5T onbellegine HIC DOKUNMADAN):
    - Asama A (CPU paralel): DICOM -> kanonik -> beyin soyma + Nyul-Udupa + 1.8mm izotropik
      -> kendi beyin kutusundan on-kirpma (96, 112, 96) [scale=1.0 garantisi]
    - Asama B (GPU 12-DOF): Sabit 1.5T CV-CN sablonuna (_sablon_mni_benzeri.npy) afin kayit
      -> z-skor -> cache_3t_mni_v4/<SID>.npy
    - Asama C (GPU Bayesyen GMM-MRF): Sabit 1.5T CV-CN TPM (tpm_cv_cn.npz) ile GM/CSF
      segmentasyonu -> cache_3t_gm_v6/<SID>_gm_csf.npz
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    dicom_serisi_yukle,
    kanonik_yone_cevir,
    seri_klasoru_bul,
)
from adni_egitim.deneyler.deney5_714denek_mni_v4.mni_onisle_v4 import (  # noqa: E402
    fiziksel_izotropik_beyin_hazirla,
    mni_afin_kayit_gpu,
    qc_mni_ciz,
)
from adni_egitim.deneyler.deney8_gm_kovaryat_v6.gm_segmentasyon_v6 import (  # noqa: E402
    _gaussian_cekirdek_3d,
    _komsu_cevir,
    gpu_bayesyen_gmm_mrf,
)

ADNI_ROOT = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset")
VARSAYILAN_DICOM = ADNI_ROOT / "ADNI"
VARSAYILAN_T1_714 = ADNI_ROOT / "cache_714_mni_v4"
VARSAYILAN_GM_714 = ADNI_ROOT / "cache_714_gm_v6"
VARSAYILAN_T1_3T = ADNI_ROOT / "cache_3t_mni_v4"
VARSAYILAN_GM_3T = ADNI_ROOT / "cache_3t_gm_v6"
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney10_3t_dis_test"


def _asama_a_3t_tek_denek(gorev: tuple[str, str, str, str, bool]):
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

        # Kendi beyin kutusundan on-kirpma -> (96, 112, 96) [scale ~ 1.0]
        koord = np.argwhere(iso_m > 0)
        if len(koord) < 500:
            raise ValueError("Beyin maskesi cok kucuk!")
        pay = 3
        z0, y0, x0 = np.maximum(koord.min(axis=0) - pay, 0)
        z1, y1, x1 = np.minimum(koord.max(axis=0) + pay + 1, iso_v.shape)

        v_alt = iso_v[z0:z1, y0:y1, x0:x1].astype(np.float32)
        m_alt = iso_m[z0:z1, y0:y1, x0:x1].astype(np.float32)

        v96 = F.interpolate(torch.from_numpy(v_alt)[None, None], size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].numpy()
        m96 = (F.interpolate(torch.from_numpy(m_alt)[None, None], size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].numpy() >= 0.5)
        v96[~m96] = 0.0

        np.save(vol_yol, v96.astype(np.float16))
        np.save(msk_yol, m96.astype(np.uint8))
        return ("ok", sid, iid, None)
    except Exception as e:
        return ("hata", sid, iid, str(e))


def main() -> None:
    p = argparse.ArgumentParser(description="Bagimsiz 3.0T MNI v4 + Bayesyen GM Segmentasyonu")
    p.add_argument("--dicom_kok", default=str(VARSAYILAN_DICOM))
    p.add_argument("--t1_714", default=str(VARSAYILAN_T1_714))
    p.add_argument("--gm_714", default=str(VARSAYILAN_GM_714))
    p.add_argument("--t1_3t", default=str(VARSAYILAN_T1_3T))
    p.add_argument("--gm_3t", default=str(VARSAYILAN_GM_3T))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--isci", type=int, default=10)
    p.add_argument("--batch_gpu", type=int, default=24)
    p.add_argument("--uzerine_yaz", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    t1_714 = Path(args.t1_714)
    gm_714 = Path(args.gm_714)
    t1_3t = Path(args.t1_3t)
    gm_3t = Path(args.gm_3t)
    cikti_kok = Path(args.cikti)
    gecici_kok = t1_3t / "_gecici_iso96"

    t1_3t.mkdir(parents=True, exist_ok=True)
    gm_3t.mkdir(parents=True, exist_ok=True)
    gecici_kok.mkdir(parents=True, exist_ok=True)
    cikti_kok.mkdir(parents=True, exist_ok=True)

    manifest_3t_yol = t1_3t / "manifest_3t_bagimsiz.csv"
    df_3t = pd.read_csv(manifest_3t_yol, encoding="utf-8")
    df_3t["Subject ID"] = df_3t["Subject ID"].astype(str).str.strip()
    df_3t["Image ID"] = df_3t["Image ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

    # Halihazirda hem T1 hem GM'si tamamlanmis olanlari ayir
    eksik_mni_df = df_3t[~df_3t["Subject ID"].apply(lambda s: (t1_3t / f"{s}.npy").exists())].copy()
    if args.uzerine_yaz:
        eksik_mni_df = df_3t.copy()

    ncc_sozluk: dict[str, tuple[float, float]] = {}
    bozuk_sidler: set[str] = set()

    if len(eksik_mni_df) > 0:
        print(f"[Asama A] {len(eksik_mni_df)} adet 3.0T hacmi CPU ile hazirlaniyor ({args.isci} isci)...", flush=True)
        gorevler = [
            (str(r["Subject ID"]), str(r["Image ID"]), str(args.dicom_kok), str(gecici_kok), args.uzerine_yaz)
            for _, r in eksik_mni_df.iterrows()
        ]
        hatalar = []
        ok_say, atl_say = 0, 0
        with ProcessPoolExecutor(max_workers=args.isci) as havuz:
            isler = [havuz.submit(_asama_a_3t_tek_denek, g) for g in gorevler]
            for fut in tqdm(as_completed(isler), total=len(isler), desc="3T-AsamaA", ncols=90):
                durum, sid, iid, err = fut.result()
                if durum == "ok":
                    ok_say += 1
                elif durum == "atlandi":
                    atl_say += 1
                else:
                    hatalar.append((sid, iid, err))
                    bozuk_sidler.add(sid)
        print(f"[Asama A Bitti] ok={ok_say}, atlandi={atl_say}, hata={len(hatalar)} ({time.time() - t0:.1f}s)", flush=True)
        if hatalar:
            for h in hatalar[:10]:
                print(f"  [HATA-DISLANDI] {h}", flush=True)
        if len(hatalar) > max(10, int(0.05 * len(eksik_mni_df))):
            raise RuntimeError(f"Cok fazla hata olustu: {len(hatalar)}/{len(eksik_mni_df)}")

        gecerli_mni_df = eksik_mni_df[~eksik_mni_df["Subject ID"].isin(bozuk_sidler)].reset_index(drop=True)
        sidler = gecerli_mni_df["Subject ID"].tolist()
        n = len(sidler)

        # Sabit 1.5T CV-CN sablonu (96, 112, 96)
        sablon_son = np.load(t1_714 / "_sablon_mni_benzeri.npy").astype(np.float32)
        sab_m = (np.abs(sablon_son) > 1e-4).astype(np.float32)

        cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sab_t = torch.from_numpy(sablon_son)[None, None].to(cihaz)
        sab_m_t = torch.from_numpy(sab_m)[None, None].to(cihaz)

        print(f"[Asama B] GPU 12-DOF Afin Kayit -> Sabit 1.5T Sablon (N={n}, {cihaz})...", flush=True)
        iso_vols = np.empty((n, 96, 112, 96), dtype=np.float16)
        iso_msks = np.empty((n, 96, 112, 96), dtype=np.uint8)
        for i, sid in enumerate(sidler):
            iso_vols[i] = np.load(gecici_kok / f"{sid}.npy")
            iso_msks[i] = np.load(gecici_kok / f"{sid}_m.npy")

        t_kay = time.time()
        kay_vols, kay_msks, pre_ncc, post_ncc, dets = mni_afin_kayit_gpu(
            iso_vols, iso_msks, sab_t, sab_m_t, cihaz=cihaz, batch_boyut=args.batch_gpu
        )
        geri_donen = int(np.sum(dets == 1.0))
        print(
            f"[Asama B Bitti] ({time.time() - t_kay:.1f}s) | Ort NCC {pre_ncc.mean():.4f} -> {post_ncc.mean():.4f} | "
            f"Kimlige donen={geri_donen}/{n}",
            flush=True,
        )

        sab_mask_bool = sab_m > 0.5
        for i, sid in enumerate(tqdm(sidler, desc="3T-Kaydet", ncols=90)):
            vol_f = kay_vols[i].astype(np.float32)
            fg_m = (kay_msks[i] > 0) & sab_mask_bool & (np.abs(vol_f) > 1e-4)
            if int(fg_m.sum()) < 1000:
                fg_m = sab_mask_bool & (np.abs(vol_f) > 1e-4)
            vals = vol_f[fg_m]
            mu = float(vals.mean()) if vals.size > 0 else 0.0
            sd = float(vals.std()) if vals.size > 0 else 1.0
            if sd < 1e-6:
                sd = 1.0
            son = np.zeros_like(vol_f, dtype=np.float32)
            son[fg_m] = np.clip((vol_f[fg_m] - mu) / sd, -5.0, 5.0)
            np.save(t1_3t / f"{sid}.npy", son.astype(np.float16))
            ncc_sozluk[sid] = (float(pre_ncc[i]), float(post_ncc[i]))

        shutil.rmtree(gecici_kok, ignore_errors=True)
        qc_mni_ciz(gecerli_mni_df, t1_3t, sablon_son, ncc_sozluk, cikti_kok / "qc_mni_3t_hizalama.png")
    else:
        print("[Asama A/B] Tum 3.0T MNI hacimleri zaten mevcut.", flush=True)

    # Bozuklari manifest ve etiket CSV'lerinden temizle (varsa)
    if bozuk_sidler:
        df_3t = df_3t[~df_3t["Subject ID"].isin(bozuk_sidler)].reset_index(drop=True)
        df_3t.to_csv(manifest_3t_yol, index=False, encoding="utf-8")
        for csv_ad in (
            "manifest_tam_15t_3t.csv",
            "etiket_3t_smci_pmci.csv",
            "etiket_3t_scn_cad.csv",
            "etiket_tam_smci_pmci.csv",
            "etiket_tam_scn_cad.csv",
        ):
            csv_p = t1_3t / csv_ad
            if csv_p.exists():
                sub_df = pd.read_csv(csv_p, encoding="utf-8")
                sub_df = sub_df[~sub_df["Subject ID"].astype(str).isin(bozuk_sidler)].reset_index(drop=True)
                sub_df.to_csv(csv_p, index=False, encoding="utf-8")

    # Asama C: GPU Bayesyen GMM-MRF (Sabit 1.5T CV-CN TPM ile!)
    tpm = np.load(gm_714 / "tpm_cv_cn.npz")["tpm"].astype(np.float32)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_tpm_t = torch.log(torch.from_numpy(tpm).to(cihaz) + 1e-6)
    mrf_cek = _komsu_cevir(cihaz)
    smooth_cek = _gaussian_cekirdek_3d(sigma=1.0, cihaz=cihaz)

    eksik_gm_df = df_3t[~df_3t["Subject ID"].apply(lambda s: (gm_3t / f"{s}_gm_csf.npz").exists())].copy()
    if args.uzerine_yaz:
        eksik_gm_df = df_3t.copy()

    print(f"[Asama C] GPU Bayesyen GM Segmentasyonu (Yeni={len(eksik_gm_df)}, Toplam={len(df_3t)}, {cihaz})...", flush=True)
    for _, r in tqdm(eksik_gm_df.iterrows(), total=len(eksik_gm_df), desc="3T-GM-MRF", ncols=90):
        sid = str(r["Subject ID"])
        vol = np.load(t1_3t / f"{sid}.npy").astype(np.float32)
        gm_sm, csf_sm, _, _, tiv_p = gpu_bayesyen_gmm_mrf(vol, log_tpm_t, mrf_cek, smooth_cek, cihaz)
        mask = np.abs(vol) > 1e-4
        gm_ort = float(gm_sm.astype(np.float32)[mask].mean())
        csf_ort = float(csf_sm.astype(np.float32)[mask].mean())
        np.savez_compressed(
            gm_3t / f"{sid}_gm_csf.npz",
            gm=gm_sm,
            csf=csf_sm,
            tiv_proxy=np.float32(tiv_p),
            gm_ort=np.float32(gm_ort),
            csf_ort=np.float32(csf_ort),
        )

    # Biyolojik tutarlilik ozeti ve QC gorseli
    ozet_satirlar = []
    qc_ornekler = {}
    for _, r in df_3t.iterrows():
        sid = str(r["Subject ID"])
        lbl = str(r["label"])
        g = np.load(gm_3t / f"{sid}_gm_csf.npz")
        ozet_satirlar.append({
            "label": lbl,
            "gm_ort": float(g["gm_ort"]),
            "csf_ort": float(g["csf_ort"]),
            "tiv_proxy": float(g["tiv_proxy"]),
        })
        if lbl not in qc_ornekler:
            vol = np.load(t1_3t / f"{sid}.npy").astype(np.float32)
            qc_ornekler[lbl] = (vol, g["gm"].astype(np.float32), g["csf"].astype(np.float32))

    fig, axes = plt.subplots(3, 3, figsize=(9.5, 9.0))
    for ri, lbl in enumerate(["CN", "MCI", "AD"]):
        if lbl not in qc_ornekler:
            continue
        vol, gm_s, csf_s = qc_ornekler[lbl]
        y_hip = 52
        paneller = [
            (np.rot90(vol[:, y_hip, :]), f"{lbl} (3T): T1 Coronal", "gray", (-2.0, 2.0)),
            (np.rot90(gm_s[:, y_hip, :]), f"{lbl} (3T): GM Smooth", "magma", (0.0, 0.85)),
            (np.rot90(csf_s[:, y_hip, :]), f"{lbl} (3T): CSF Smooth", "viridis", (0.0, 0.85)),
        ]
        for ci, (im, baslik, cm, (v0, v1)) in enumerate(paneller):
            axes[ri, ci].imshow(im, cmap=cm, vmin=v0, vmax=v1)
            axes[ri, ci].set_title(baslik, fontsize=9)
            axes[ri, ci].axis("off")
    plt.suptitle("Deney 10 — 3.0T Sabit 1.5T TPM Ile GM/CSF Segmentasyonu QC", fontsize=11)
    plt.tight_layout()
    plt.savefig(cikti_kok / "qc_gm_3t_segmentasyon.png", dpi=135)
    plt.close(fig)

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
    ncc_ozet = {}
    if ncc_sozluk:
        pre_v = [v[0] for v in ncc_sozluk.values()]
        post_v = [v[1] for v in ncc_sozluk.values()]
        ncc_ozet = {
            "pre_ncc_ort": round(float(np.mean(pre_v)), 4),
            "post_ncc_ort": round(float(np.mean(post_v)), 4),
        }

    sonuc_json = {
        "sure_sn": round(time.time() - t0, 1),
        "gecerli_3t_toplam": int(len(df_3t)),
        "dislanan_bozuk_sayisi": int(len(bozuk_sidler)),
        "ncc": ncc_ozet,
        "sinif_ozet": sinif_ozet,
    }
    with open(cikti_kok / "onisleme_3t_ozeti.json", "w", encoding="utf-8") as f:
        json.dump(sonuc_json, f, indent=2, ensure_ascii=False)

    print("\n=== 3.0T ON ISLEME & GM OZETI ===", flush=True)
    print(f"Gecerli 3T: {len(df_3t)} | Dislanan bozuk: {len(bozuk_sidler)}", flush=True)
    if ncc_ozet:
        print(f"NCC: {ncc_ozet}", flush=True)
    print(f"Biyolojik GM/CSF Ozeti: {sinif_ozet}", flush=True)


if __name__ == "__main__":
    main()
