# -*- coding: utf-8 -*-
r"""
veri_genislet_ve_onisle.py — Deney 14 (Adim 1):
tasarim_dataset.zip ile yeni gelen ~304 ADNI denegini:
  1) baseline_selection.csv ile eslestirir (mevcut 2215 ile 0 kesisim).
  2) Sadece yeni denekler icin MNI v4 (CPU 4 isci + GPU 12-DOF afin kayit) ve
     GPU Bayesyen GMM-MRF (sabit 1.5T CV-CN sablon & TPM) calistirir ->
     cache_3t_mni_v4 / cache_3t_gm_v6 icine ekler (eski 2215'e dokunmaz!).
  3) c:\Users\ahmet\Desktop\ADNI_Dataset\cache_tam_v2\ altina yeni ~2519 deneklik:
       - manifest_tam_15t_3t.csv
       - adnimerge_tam_klinik.csv
       - bolme_tam_3sinif_5kat.csv     (eski 300 Kilitli Test BIREBIR korunur!)
       - bolme_tam_smci_pmci_5kat.csv  (eski 100 Kilitli Test BIREBIR korunur!)
       - bolme_tam_scn_cad_5kat.csv
     dosyalarini uretir.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import pydicom
from sklearn.model_selection import StratifiedKFold
import torch
from tqdm import tqdm

torch.set_num_threads(4)

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney5_714denek_mni_v4.mni_onisle_v4 import mni_afin_kayit_gpu  # noqa: E402
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.longitudinal_etiketle import longitudinal_siniflandir  # noqa: E402
from adni_egitim.deneyler.deney7_adnimerge_multimodal_v5.adnimerge_hazirla import (  # noqa: E402
    hazirla as adnimerge_hazirla_fn,
)
from adni_egitim.deneyler.deney8_gm_kovaryat_v6.gm_segmentasyon_v6 import (  # noqa: E402
    _gaussian_cekirdek_3d,
    _komsu_cevir,
    gpu_bayesyen_gmm_mrf,
)
from adni_egitim.deneyler.deney10_3t_dis_test.onisle_3t_mni_ve_gm import _asama_a_3t_tek_denek  # noqa: E402
from adni_egitim.deneyler.deney11_tam_veri_15t_3t.bolme_olustur_tam import _tabaka  # noqa: E402

ADNI_ROOT = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset")
DICOM_KOK = ADNI_ROOT / "ADNI"
T1_714 = ADNI_ROOT / "cache_714_mni_v4"
GM_714 = ADNI_ROOT / "cache_714_gm_v6"
T1_3T = ADNI_ROOT / "cache_3t_mni_v4"
GM_3T = ADNI_ROOT / "cache_3t_gm_v6"
CACHE_V2 = ADNI_ROOT / "cache_tam_v2"
CIKTI_D14 = KOK / "adni_egitim" / "cikti" / "deney14_tam_kohort_ve_teknofest"

BASELINE_CSV = Path(r"c:\Users\ahmet\Downloads\baseline_selection.csv")
DXSUM_CSV = KOK / "veri" / "DXSUM_07Dec2026.csv"
ADNIMERGE_KOK = KOK / "veri" / "ADNIMERGE2" / "data"


def _vendor_ve_field_al(dicom_kok: Path, sid: str, iid: str, field_varsayilan: str) -> tuple[str, str, int]:
    dcms = glob.glob(str(dicom_kok / sid / "*" / "*" / f"I{iid}" / "*.dcm"))
    n_dcm = len(dcms)
    if n_dcm == 0:
        # Bazen I<iid> altinda veya baska seri adinda olabilir
        dcms = glob.glob(str(dicom_kok / sid / "**" / f"I{iid}" / "*.dcm"), recursive=True)
        n_dcm = len(dcms)
    if n_dcm == 0:
        return "UNKNOWN", field_varsayilan, 0
    try:
        ds = pydicom.dcmread(dcms[0], stop_before_pixels=True, force=True)
        vendor = str(getattr(ds, "Manufacturer", "UNKNOWN") or "UNKNOWN").strip()
        fs = getattr(ds, "MagneticFieldStrength", None)
        if fs is not None:
            f_val = float(fs)
            field_s = "3.0" if f_val >= 2.2 else "1.5"
        else:
            field_s = field_varsayilan
        if n_dcm == 1:
            nf = int(getattr(ds, "NumberOfFrames", 1) or 1)
            if nf >= 80:
                n_dcm = nf
        return vendor, field_s, n_dcm
    except Exception:
        return "UNKNOWN", field_varsayilan, n_dcm


def _eski_test_koruyarak_bol(yeni_df: pd.DataFrame, eski_bolme_df: pd.DataFrame,
                             siniflar: tuple[str, ...], tohum: int = 2026) -> pd.DataFrame:
    """
    Eski kilitli Test kumesini BIREBIR korur; eski CV deneklerinin val_kat atamalarini
    korur ve yeni gelen denekleri 5-kat CV'ye tabakali olarak dagitir.
    """
    df = yeni_df[yeni_df["label"].isin(siniflar)].drop_duplicates("Subject ID").copy().reset_index(drop=True)
    df["Subject ID"] = df["Subject ID"].astype(str).str.strip()

    eski = eski_bolme_df.copy()
    eski["Subject ID"] = eski["Subject ID"].astype(str).str.strip()
    eski_test_sids = set(eski[eski["bolum"] == "test"]["Subject ID"])
    eski_cv_kat = dict(zip(eski[eski["bolum"] == "cv"]["Subject ID"], eski[eski["bolum"] == "cv"]["val_kat"]))

    df["bolum"] = "cv"
    df["val_kat"] = -1

    # 1) Eski test kumesi aynen kilitli test kalir
    test_m = df["Subject ID"].isin(eski_test_sids)
    df.loc[test_m, "bolum"] = "test"
    df.loc[test_m, "val_kat"] = -1

    # 2) Eski CV deneklerinin kat numaralari korunur
    for idx, sid in df.loc[~test_m, "Subject ID"].items():
        if sid in eski_cv_kat:
            df.at[idx, "val_kat"] = int(eski_cv_kat[sid])

    # 3) Yeni gelen denekleri 5 kata tabakali dagit
    yeni_cv_idx = df.index[(df["bolum"] == "cv") & (df["val_kat"] == -1)].to_numpy()
    if len(yeni_cv_idx) >= 5:
        sub = df.loc[yeni_cv_idx].copy()
        tab = _tabaka(sub, min_sayi=5)
        if (tab.value_counts() < 5).any():
            tab = sub["label"].astype(str)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=tohum)
        for k, (_, v_pos) in enumerate(skf.split(sub, tab)):
            df.loc[yeni_cv_idx[v_pos], "val_kat"] = k
    elif len(yeni_cv_idx) > 0:
        for j, idx in enumerate(yeni_cv_idx):
            df.at[idx, "val_kat"] = j % 5

    assert (df[df["bolum"] == "cv"]["val_kat"] >= 0).all(), "Atanmamis CV kati var!"
    assert len(set(df[df["bolum"] == "test"]["Subject ID"]) & set(df[df["bolum"] == "cv"]["Subject ID"])) == 0
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isci", type=int, default=4)
    ap.add_argument("--batch-gpu", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    CACHE_V2.mkdir(parents=True, exist_ok=True)
    CIKTI_D14.mkdir(parents=True, exist_ok=True)

    mf_eski = pd.read_csv(T1_3T / "manifest_tam_15t_3t.csv", encoding="utf-8")
    mf_eski["Subject ID"] = mf_eski["Subject ID"].astype(str).str.strip()
    eski_sids = set(mf_eski["Subject ID"])

    bs = pd.read_csv(BASELINE_CSV, encoding="utf-8")
    bs["Subject ID"] = bs["Subject ID"].astype(str).str.strip()
    bs["iid"] = bs["Image ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

    # Diskte ADNI/<SID> klasoru bulunan ve eski 2215'te olmayan adaylar
    disk_sids = {d.name for d in DICOM_KOK.iterdir() if d.is_dir() and "_S_" in d.name}
    yeni_aday_sids = sorted(disk_sids - eski_sids)
    print(f"[Envanter] Eski manifest={len(eski_sids)}, Diskteki yeni _S_ klasoru={len(yeni_aday_sids)}", flush=True)

    aday_df = bs[bs["Subject ID"].isin(yeni_aday_sids)].drop_duplicates("Subject ID").copy().reset_index(drop=True)
    print(f"[Envanter] baseline_selection ile eslesen yeni aday={len(aday_df)}", flush=True)

    gecerli_satirlar = []
    eksik_dcm = 0
    for _, r in aday_df.iterrows():
        sid = str(r["Subject ID"])
        iid = str(r["iid"])
        # baseline_selection'daki alan gucu varsayilani
        ip = str(r.get("Imaging Protocol", ""))
        f_def = "3.0" if "3.0" in ip or "3T" in ip.upper() else "1.5"
        vendor, field_s, n_dcm = _vendor_ve_field_al(DICOM_KOK, sid, iid, f_def)
        if n_dcm >= 80:
            row = r.to_dict()
            row["field"] = field_s
            row["vendor"] = vendor
            # label normalizasyonu
            grp = str(r.get("Research Group", "")).strip().upper()
            if grp in ("CN", "SMC", "NORMAL"):
                lbl = "CN"
            elif grp in ("AD", "DEMENTIA"):
                lbl = "AD"
            else:
                lbl = "MCI"
            row["label"] = lbl
            row["Image ID"] = iid
            gecerli_satirlar.append(row)
        else:
            eksik_dcm += 1

    yeni_df = pd.DataFrame(gecerli_satirlar)
    print(f"[Envanter] Gecerli (>=80 kesit/frame) yeni denek={len(yeni_df)}, dislanan (<80)={eksik_dcm}", flush=True)

    # Sadece cache_3t_mni_v4'te henuz olmayan yeni denekleri MNI v4 + GM/CSF on-isle
    eksik_mni = yeni_df[~yeni_df["Subject ID"].apply(lambda s: (T1_3T / f"{s}.npy").exists())].copy().reset_index(drop=True)
    bozuk_sids: set[str] = set()
    if len(eksik_mni) > 0:
        gecici_kok = T1_3T / "_gecici_yeni304"
        gecici_kok.mkdir(parents=True, exist_ok=True)
        print(f"[Asama A] {len(eksik_mni)} yeni hacim CPU ile hazirlaniyor ({args.isci} isci)...", flush=True)
        gorevler = [
            (str(r["Subject ID"]), str(r["Image ID"]), str(DICOM_KOK), str(gecici_kok), False)
            for _, r in eksik_mni.iterrows()
        ]
        ok_s = 0
        with ProcessPoolExecutor(max_workers=args.isci) as havuz:
            isler = [havuz.submit(_asama_a_3t_tek_denek, g) for g in gorevler]
            for fut in tqdm(as_completed(isler), total=len(isler), desc="Yeni-AsamaA", ncols=90):
                durum, sid, iid, err = fut.result()
                if durum in ("ok", "atlandi"):
                    ok_s += 1
                else:
                    bozuk_sids.add(sid)
                    print(f"  [HATA] {sid} ({iid}): {err}", flush=True)
        print(f"[Asama A Bitti] ok={ok_s}, hata={len(bozuk_sids)} ({time.time()-t0:.1f}s)", flush=True)

        gec_mni = eksik_mni[~eksik_mni["Subject ID"].isin(bozuk_sids)].reset_index(drop=True)
        sidler = gec_mni["Subject ID"].tolist()
        n = len(sidler)
        if n > 0:
            sablon_son = np.load(T1_714 / "_sablon_mni_benzeri.npy").astype(np.float32)
            sab_m = (np.abs(sablon_son) > 1e-4).astype(np.float32)
            cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            sab_t = torch.from_numpy(sablon_son)[None, None].to(cihaz)
            sab_m_t = torch.from_numpy(sab_m)[None, None].to(cihaz)

            iso_vols = np.empty((n, 96, 112, 96), dtype=np.float16)
            iso_msks = np.empty((n, 96, 112, 96), dtype=np.uint8)
            for i, sid in enumerate(sidler):
                iso_vols[i] = np.load(gecici_kok / f"{sid}.npy")
                iso_msks[i] = np.load(gecici_kok / f"{sid}_m.npy")

            t_k = time.time()
            kay_vols, kay_msks, pre_ncc, post_ncc, dets = mni_afin_kayit_gpu(
                iso_vols, iso_msks, sab_t, sab_m_t, cihaz=cihaz, batch_boyut=args.batch_gpu
            )
            print(
                f"[Asama B Bitti] ({time.time()-t_k:.1f}s) | Ort NCC {pre_ncc.mean():.4f} -> {post_ncc.mean():.4f} | "
                f"Kimlige donen={int(np.sum(dets == 1.0))}/{n}",
                flush=True,
            )
            sab_mask_bool = sab_m > 0.5
            for i, sid in enumerate(sidler):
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
                np.save(T1_3T / f"{sid}.npy", son.astype(np.float16))
        shutil.rmtree(gecici_kok, ignore_errors=True)

    yeni_df = yeni_df[~yeni_df["Subject ID"].isin(bozuk_sids)].reset_index(drop=True)

    # Asama C: GPU Bayesyen GMM-MRF (sadece eksik yeni denekler)
    eksik_gm = yeni_df[~yeni_df["Subject ID"].apply(lambda s: (GM_3T / f"{s}_gm_csf.npz").exists())].reset_index(drop=True)
    if len(eksik_gm) > 0:
        tpm = np.load(GM_714 / "tpm_cv_cn.npz")["tpm"].astype(np.float32)
        cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log_tpm_t = torch.log(torch.from_numpy(tpm).to(cihaz) + 1e-6)
        mrf_cek = _komsu_cevir(cihaz)
        smooth_cek = _gaussian_cekirdek_3d(sigma=1.0, cihaz=cihaz)
        print(f"[Asama C] GPU Bayesyen GM Segmentasyonu (Yeni={len(eksik_gm)})...", flush=True)
        for _, r in tqdm(eksik_gm.iterrows(), total=len(eksik_gm), desc="Yeni-GM-MRF", ncols=90):
            sid = str(r["Subject ID"])
            vol = np.load(T1_3T / f"{sid}.npy").astype(np.float32)
            gm_sm, csf_sm, _, _, tiv_p = gpu_bayesyen_gmm_mrf(vol, log_tpm_t, mrf_cek, smooth_cek, cihaz)
            mask = np.abs(vol) > 1e-4
            np.savez_compressed(
                GM_3T / f"{sid}_gm_csf.npz",
                gm=gm_sm,
                csf=csf_sm,
                tiv_proxy=np.float32(tiv_p),
                gm_ort=np.float32(float(gm_sm.astype(np.float32)[mask].mean())),
                csf_ort=np.float32(float(csf_sm.astype(np.float32)[mask].mean())),
            )

    # Yeni birlesik manifest (eski 2215 + yeni ~304)
    ortak_kols = [c for c in mf_eski.columns if c in yeni_df.columns]
    for c in mf_eski.columns:
        if c not in yeni_df.columns:
            yeni_df[c] = ""
    mf_v2 = pd.concat([mf_eski, yeni_df[mf_eski.columns]], axis=0, ignore_index=True)
    mf_v2 = mf_v2.drop_duplicates("Subject ID").reset_index(drop=True)
    mf_v2_yol = CACHE_V2 / "manifest_tam_15t_3t.csv"
    mf_v2.to_csv(mf_v2_yol, index=False, encoding="utf-8")

    # DXSUM longitudinal etiketleme
    dx_df = pd.read_csv(DXSUM_CSV, encoding="utf-8", low_memory=False)
    long_v2, dis_v2 = longitudinal_siniflandir(mf_v2, dx_df, min_smci_ay=22.0)

    # Eski kilitli Test kumesini koruyarak yeni bolmeler olustur
    eski_3s = pd.read_csv(T1_3T / "bolme_tam_3sinif_5kat.csv")
    eski_mci = pd.read_csv(T1_3T / "bolme_tam_smci_pmci_5kat.csv")
    eski_cnad = pd.read_csv(T1_3T / "bolme_tam_scn_cad_5kat.csv")

    b_3s = _eski_test_koruyarak_bol(mf_v2, eski_3s, ("CN", "MCI", "AD"))
    b_mci = _eski_test_koruyarak_bol(long_v2, eski_mci, ("sMCI", "pMCI"))

    # sCN/cAD: mci test kumesiyle 0 kesisim (tum ornekler CV)
    mci_test_sids = set(b_mci[b_mci["bolum"] == "test"]["Subject ID"])
    cnad_df = long_v2[long_v2["label"].isin(["sCN", "cAD"]) & (~long_v2["Subject ID"].astype(str).isin(mci_test_sids))].copy()
    b_cnad = _eski_test_koruyarak_bol(cnad_df, eski_cnad, ("sCN", "cAD"))

    b_3s.to_csv(CACHE_V2 / "bolme_tam_3sinif_5kat.csv", index=False, encoding="utf-8")
    b_mci.to_csv(CACHE_V2 / "bolme_tam_smci_pmci_5kat.csv", index=False, encoding="utf-8")
    b_cnad.to_csv(CACHE_V2 / "bolme_tam_scn_cad_5kat.csv", index=False, encoding="utf-8")

    # ADNIMERGE2 klinik tablosu (yeni tam kohort icin)
    adnimerge_hazirla_fn(
        manifest_yol=mf_v2_yol,
        adnimerge_veri_kok=ADNIMERGE_KOK,
        cikti_csv=CACHE_V2 / "adnimerge_tam_klinik.csv",
        ozet_json=CACHE_V2 / "adnimerge_tam_ozet.json",
        bolme_smci_pmci=None,
    )

    ozet = {
        "sure_sn": round(time.time() - t0, 1),
        "eski_toplam": int(len(mf_eski)),
        "yeni_eklenen": int(len(mf_v2) - len(mf_eski)),
        "yeni_toplam": int(len(mf_v2)),
        "bozuk_dislanan": int(len(bozuk_sids)),
        "uc_sinif": {
            "toplam": int(len(b_3s)),
            "cv": b_3s[b_3s["bolum"] == "cv"]["label"].value_counts().to_dict(),
            "test": b_3s[b_3s["bolum"] == "test"]["label"].value_counts().to_dict(),
        },
        "smci_pmci": {
            "toplam": int(len(b_mci)),
            "cv": b_mci[b_mci["bolum"] == "cv"]["label"].value_counts().to_dict(),
            "test": b_mci[b_mci["bolum"] == "test"]["label"].value_counts().to_dict(),
        },
        "scn_cad": {
            "toplam": int(len(b_cnad)),
            "cv": b_cnad[b_cnad["bolum"] == "cv"]["label"].value_counts().to_dict(),
        },
        "alan_dagilimi": mf_v2["field"].astype(str).value_counts().to_dict(),
    }
    (CIKTI_D14 / "veri_genisletme_ozeti.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DENEY 14 TAM KOHORT OZETI ===", flush=True)
    print(json.dumps(ozet, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
