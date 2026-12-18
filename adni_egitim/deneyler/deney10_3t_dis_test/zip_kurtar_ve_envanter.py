# -*- coding: utf-8 -*-
"""
zip_kurtar_ve_envanter.py — Adım 1a:
  1) EOCD'siz / yarim kalmis ADNI ZIP arsivlerinden PK\\x03\\x04 akisli kurtarma ile
     eksik 3.0T DICOM serilerini c:\\Users\\ahmet\\Desktop\\ADNI_Dataset\\ADNI\\ altina cikarir.
  2) Tek-dosyali (.dcm) serilerin Enhanced Multi-Frame olup olmadigini kontrol eder.
  3) 714 (1.5T) ile 0 kesisimli bagimsiz 3.0T manifestini, birlesik 1.5T+3.0T manifestini,
     DXSUM longitudinal etiketlerini ve ADNIMERGE2 klinik tablosunu depo-disi cache'e yazar.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from tqdm import tqdm

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.longitudinal_etiketle import (  # noqa: E402
    longitudinal_siniflandir,
)
from adni_egitim.deneyler.deney7_adnimerge_multimodal_v5.adnimerge_hazirla import (  # noqa: E402
    hazirla as adnimerge_hazirla_fn,
)

VARSAYILAN_SECIM_CSV = Path(r"c:\Users\ahmet\Downloads\baseline_selection.csv")
VARSAYILAN_M714 = KOK / "veri" / "adni_15t_714_tum.csv"
VARSAYILAN_DXSUM = KOK / "veri" / "DXSUM_07Dec2026.csv"
VARSAYILAN_ADNIMERGE = KOK / "veri" / "ADNIMERGE2" / "data"
VARSAYILAN_ADNI_ROOT = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset")
VARSAYILAN_CACHE_3T = VARSAYILAN_ADNI_ROOT / "cache_3t_mni_v4"
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney10_3t_dis_test"


def _mevcut_seri_sayilari(dicom_kok: Path) -> dict[tuple[str, str], int]:
    sayilar: dict[tuple[str, str], int] = {}
    if not dicom_kok.exists():
        return sayilar
    for sid in os.listdir(dicom_kok):
        sp = dicom_kok / sid
        if not sp.is_dir():
            continue
        for p in glob.glob(str(sp / "*" / "*" / "I*")):
            bn = os.path.basename(p)
            if bn.startswith("I"):
                n_dcm = len(glob.glob(os.path.join(p, "*.dcm")))
                if n_dcm > 0:
                    iid = bn[1:]
                    if n_dcm > sayilar.get((sid, iid), 0):
                        sayilar[(sid, iid)] = n_dcm
    return sayilar


def _akisli_zip_kurtar(
    adni_root: Path,
    dicom_kok: Path,
    hedef_ciftler: set[tuple[str, str]],
    mevcut_sayilar: dict[tuple[str, str], int],
) -> dict:
    """
    15 ZIP arsivini PK\\x03\\x04 yerel basliklari uzerinden akisli okuyarak
    eksik (mevcut < 80 kesit) ve hedef_ciftler icindeki .dcm dosyalarini cikarir.
    """
    eksik_ciftler = {p for p in hedef_ciftler if mevcut_sayilar.get(p, 0) < 80}
    zips = sorted(list(adni_root.glob("*.zip")) + list(adni_root.glob("kalan_zipler*/*.zip")))

    if not eksik_ciftler:
        print("[ZIP] Tum hedef seriler diskte zaten mevcut (>=80 kesit).", flush=True)
        return {"cikarilan_dosya": 0, "atlanan_bozuk": 0, "zip_sayisi": len(zips)}

    print(f"[ZIP] {len(zips)} arsivden {len(eksik_ciftler)} eksik seri kurtariliyor...", flush=True)
    cikarilan_dosya = 0
    atlanan_bozuk = 0
    cikarilan_seriler: set[tuple[str, str]] = set()

    for zp in zips:
        sz = zp.stat().st_size
        rel = str(zp.relative_to(adni_root))
        z_ok = 0
        z_bad = 0
        with open(zp, "rb") as f:
            pos = 0
            # Bellek-dostu ileri tarama: dosya basindan sonuna kadar PK\x03\x04 zinciri veya tarama
            while pos + 30 <= sz:
                f.seek(pos)
                hdr = f.read(30)
                if len(hdr) < 30:
                    break
                if hdr[:4] == b"PK\x03\x04":
                    ver, flags, comp, _mt, _md, crc, csz, usz, fnlen, exlen = struct.unpack("<HHHHHIIIHH", hdr[4:])
                    if fnlen == 0 or fnlen > 512 or pos + 30 + fnlen + exlen > sz:
                        pos += 4
                        continue
                    fn_bytes = f.read(fnlen)
                    if exlen:
                        f.seek(exlen, os.SEEK_CUR)
                    data_start = pos + 30 + fnlen + exlen
                    fn_str = fn_bytes.decode("utf-8", errors="ignore").replace("\\", "/")
                    parts = [p for p in fn_str.split("/") if p and p != "."]

                    hedef_yaz = False
                    rel_hedef = None
                    pair = None
                    if fn_str.lower().endswith(".dcm") and "ADNI" in parts:
                        ai = parts.index("ADNI")
                        if len(parts) >= ai + 6 and parts[ai + 4].startswith("I"):
                            sid = parts[ai + 1]
                            iid = parts[ai + 4][1:]
                            pair = (sid, iid)
                            if pair in eksik_ciftler:
                                rel_hedef = Path(*parts[ai + 1 :])
                                hedef_yaz = True

                    has_dd = (flags & 0x08) != 0
                    if not has_dd and csz > 0 and data_start + csz <= sz:
                        if hedef_yaz and rel_hedef is not None:
                            out_path = dicom_kok / rel_hedef
                            if not (out_path.exists() and out_path.stat().st_size > 0):
                                raw = f.read(csz)
                                try:
                                    if comp == 0:
                                        plain = raw
                                    elif comp == 8:
                                        d = zlib.decompressobj(-zlib.MAX_WBITS)
                                        plain = d.decompress(raw) + d.flush()
                                        if not d.eof:
                                            raise zlib.error("eksik deflate akisi")
                                    else:
                                        plain = b""
                                    if plain and (crc == 0 or (zlib.crc32(plain) & 0xFFFFFFFF) == crc):
                                        out_path.parent.mkdir(parents=True, exist_ok=True)
                                        with open(out_path, "wb") as out_f:
                                            out_f.write(plain)
                                        cikarilan_dosya += 1
                                        z_ok += 1
                                        cikarilan_seriler.add(pair)
                                    else:
                                        atlanan_bozuk += 1
                                        z_bad += 1
                                except Exception:
                                    atlanan_bozuk += 1
                                    z_bad += 1
                        pos = data_start + csz
                        continue
                    elif comp == 8:
                        # Data descriptor (flags & 0x08): akisli ac ve d.unused_data ile sonu bul
                        d = zlib.decompressobj(-zlib.MAX_WBITS)
                        chunks = []
                        bozuk = False
                        f.seek(data_start)
                        while not d.eof:
                            buf = f.read(262144)
                            if not buf:
                                bozuk = True
                                break
                            try:
                                out_c = d.decompress(buf)
                                if hedef_yaz and out_c:
                                    chunks.append(out_c)
                            except zlib.error:
                                bozuk = True
                                break
                        if not bozuk and d.eof:
                            if hedef_yaz:
                                try:
                                    tail_c = d.flush()
                                    if tail_c:
                                        chunks.append(tail_c)
                                except Exception:
                                    bozuk = True
                            comp_end = f.tell() - len(d.unused_data)
                            # Opsiyonel PK\x07\x08 (16 byte) veya 12 byte data descriptor atla
                            f.seek(comp_end)
                            dd = f.read(16)
                            dd_crc = None
                            if dd[:4] == b"PK\x07\x08" and len(dd) == 16:
                                dd_crc = struct.unpack("<I", dd[4:8])[0]
                                pos = comp_end + 16
                            elif len(dd) >= 12:
                                dd_crc = struct.unpack("<I", dd[:4])[0]
                                pos = comp_end + 12
                            else:
                                pos = comp_end

                            if not bozuk and hedef_yaz and rel_hedef is not None:
                                plain = b"".join(chunks)
                                if plain and (dd_crc is None or dd_crc == 0 or (zlib.crc32(plain) & 0xFFFFFFFF) == dd_crc):
                                    out_path = dicom_kok / rel_hedef
                                    if not (out_path.exists() and out_path.stat().st_size > 0):
                                        out_path.parent.mkdir(parents=True, exist_ok=True)
                                        with open(out_path, "wb") as out_f:
                                            out_f.write(plain)
                                        cikarilan_dosya += 1
                                        z_ok += 1
                                        cikarilan_seriler.add(pair)
                                else:
                                    atlanan_bozuk += 1
                                    z_bad += 1
                        else:
                            atlanan_bozuk += 1
                            z_bad += 1
                            # Bozuk/kesik son dosya: bir sonraki PK\x03\x04'e atla
                            f.seek(data_start)
                            rem = f.read(min(4 * 1024 * 1024, sz - data_start))
                            nxt = rem.find(b"PK\x03\x04", 4)
                            if nxt != -1:
                                pos = data_start + nxt
                            else:
                                break
                        continue
                    elif comp == 0 and csz == 0 and fn_str.endswith("/"):
                        pos = data_start
                        continue
                    else:
                        pos += 4
                elif hdr[:4] == b"PK\x01\x02" or hdr[:4] == b"PK\x05\x06":
                    # Merkezi dizine gelindiyse bu ZIP'te baska yerel dosya yok
                    break
                else:
                    # Bir sonraki PK\x03\x04 imzasini ara
                    f.seek(pos)
                    blok = f.read(1024 * 1024)
                    if not blok:
                        break
                    nxt = blok.find(b"PK\x03\x04", 1)
                    if nxt == -1:
                        pos += len(blok) - 4
                    else:
                        pos += nxt
        print(f"  [{rel}] cikarilan={z_ok} dcm, atlanan={z_bad}", flush=True)

    return {
        "cikarilan_dosya": int(cikarilan_dosya),
        "cikarilan_seri": int(len(cikarilan_seriler)),
        "atlanan_bozuk": int(atlanan_bozuk),
        "zip_sayisi": len(zips),
    }


def _tek_dcm_kontrol_et(dicom_kok: Path, df_az: pd.DataFrame) -> dict:
    """1 adet .dcm iceren serilerin Enhanced Multi-Frame olup olmadigini inceler."""
    ornekler = []
    multiframe_say = 0
    tek_kesit_say = 0
    for _, r in df_az.iterrows():
        sid, iid = r["Subject ID"], r["iid"]
        dcms = glob.glob(str(dicom_kok / sid / "*" / "*" / f"I{iid}" / "*.dcm"))
        if len(dcms) == 1:
            try:
                ds = pydicom.dcmread(dcms[0], stop_before_pixels=True, force=True)
                nf = int(getattr(ds, "NumberOfFrames", 1) or 1)
                sop = str(getattr(ds, "SOPClassUID", ""))
                if nf >= 80:
                    multiframe_say += 1
                else:
                    tek_kesit_say += 1
                if len(ornekler) < 3:
                    ornekler.append({"NumberOfFrames": nf, "SOPClassUID": sop})
            except Exception as e:
                tek_kesit_say += 1
                if len(ornekler) < 3:
                    ornekler.append({"err": str(e)})
    return {
        "tek_dcm_multiframe_ge80": multiframe_say,
        "tek_dcm_tek_kesit_bozuk": tek_kesit_say,
        "ornekler": ornekler,
    }


def main() -> None:
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description="ADNI ZIP kurtarma ve tam envanter hazirlama")
    p.add_argument("--secim_csv", default=str(VARSAYILAN_SECIM_CSV))
    p.add_argument("--m714", default=str(VARSAYILAN_M714))
    p.add_argument("--dxsum", default=str(VARSAYILAN_DXSUM))
    p.add_argument("--adnimerge", default=str(VARSAYILAN_ADNIMERGE))
    p.add_argument("--adni_root", default=str(VARSAYILAN_ADNI_ROOT))
    p.add_argument("--cache_3t", default=str(VARSAYILAN_CACHE_3T))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--zip_atla", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    adni_root = Path(args.adni_root)
    dicom_kok = adni_root / "ADNI"
    cache_3t = Path(args.cache_3t)
    cikti_kok = Path(args.cikti)
    cache_3t.mkdir(parents=True, exist_ok=True)
    cikti_kok.mkdir(parents=True, exist_ok=True)

    secim_df = pd.read_csv(args.secim_csv, encoding="utf-8")
    secim_df["Subject ID"] = secim_df["Subject ID"].astype(str).str.strip()
    secim_df["field"] = secim_df["field"].astype(str).str.strip()
    secim_df["label"] = secim_df["label"].astype(str).str.strip()
    secim_df["iid"] = secim_df["Image ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    secim_df = secim_df[secim_df["label"].isin(["CN", "MCI", "AD"])].copy()

    mevcut_once = _mevcut_seri_sayilari(dicom_kok)
    hedef_ciftler = set(zip(secim_df["Subject ID"], secim_df["iid"]))

    zip_ozet = {"atlandi": True}
    if not args.zip_atla:
        zip_ozet = _akisli_zip_kurtar(adni_root, dicom_kok, hedef_ciftler, mevcut_once)

    mevcut_sonra = _mevcut_seri_sayilari(dicom_kok)
    secim_df["n_dcm"] = [mevcut_sonra.get((s, i), 0) for s, i in zip(secim_df["Subject ID"], secim_df["iid"])]

    az_df = secim_df[(secim_df["n_dcm"] > 0) & (secim_df["n_dcm"] < 80)].copy()
    tek_dcm_ozet = _tek_dcm_kontrol_et(dicom_kok, az_df)
    print(f"[Tek-DCM Kontrol] {tek_dcm_ozet}", flush=True)

    # Multi-frame (>=80 frame) tek-dosyali serileri de gecerli say
    mf_gecerli_ciftler: set[tuple[str, str]] = set()
    for _, r in az_df.iterrows():
        if int(r["n_dcm"]) == 1:
            sid, iid = str(r["Subject ID"]), str(r["iid"])
            dcms = glob.glob(str(dicom_kok / sid / "*" / "*" / f"I{iid}" / "*.dcm"))
            if len(dcms) == 1:
                try:
                    ds = pydicom.dcmread(dcms[0], stop_before_pixels=True, force=True)
                    if int(getattr(ds, "NumberOfFrames", 1) or 1) >= 80:
                        mf_gecerli_ciftler.add((sid, iid))
                except Exception:
                    pass

    tam_mask = (secim_df["n_dcm"] >= 80) | [
        (s, i) in mf_gecerli_ciftler for s, i in zip(secim_df["Subject ID"], secim_df["iid"])
    ]
    tam_df = secim_df[tam_mask].copy()
    m714_df = pd.read_csv(args.m714, encoding="utf-8")
    m714_df["Subject ID"] = m714_df["Subject ID"].astype(str).str.strip()
    m714_df["field"] = m714_df["field"].astype(str).str.strip()
    s714 = set(m714_df["Subject ID"])

    bagimsiz_3t = (
        tam_df[(tam_df["field"] == "3.0") & (~tam_df["Subject ID"].isin(s714))]
        .drop_duplicates("Subject ID")
        .reset_index(drop=True)
    )
    # 714 (1.5T) + bagimsiz 3.0T birlesimi (0 kesisim)
    ortak_kolonlar = [c for c in m714_df.columns if c in bagimsiz_3t.columns]
    tam_15t_3t = pd.concat([m714_df[ortak_kolonlar], bagimsiz_3t[ortak_kolonlar]], axis=0, ignore_index=True)
    assert not tam_15t_3t["Subject ID"].duplicated().any(), "Mukerrer Subject ID!"
    assert len(set(bagimsiz_3t["Subject ID"]) & s714) == 0, "3T ve 714 kesisiyor!"

    bagimsiz_3t_yol = cache_3t / "manifest_3t_bagimsiz.csv"
    tam_manifest_yol = cache_3t / "manifest_tam_15t_3t.csv"
    bagimsiz_3t.to_csv(bagimsiz_3t_yol, index=False, encoding="utf-8")
    tam_15t_3t.to_csv(tam_manifest_yol, index=False, encoding="utf-8")

    # DXSUM longitudinal etiketleme (hem bagimsiz 3T hem tam 1.5T+3T)
    dx_df = pd.read_csv(args.dxsum, encoding="utf-8", low_memory=False)
    long_3t, dis_3t = longitudinal_siniflandir(bagimsiz_3t, dx_df, min_smci_ay=22.0)
    long_tam, dis_tam = longitudinal_siniflandir(tam_15t_3t, dx_df, min_smci_ay=22.0)

    long_3t[long_3t["label"].isin(["sMCI", "pMCI"])].to_csv(
        cache_3t / "etiket_3t_smci_pmci.csv", index=False, encoding="utf-8"
    )
    long_3t[long_3t["label"].isin(["sCN", "cAD"])].to_csv(
        cache_3t / "etiket_3t_scn_cad.csv", index=False, encoding="utf-8"
    )

    long_tam[long_tam["label"].isin(["sMCI", "pMCI"])].to_csv(
        cache_3t / "etiket_tam_smci_pmci.csv", index=False, encoding="utf-8"
    )
    long_tam[long_tam["label"].isin(["sCN", "cAD"])].to_csv(
        cache_3t / "etiket_tam_scn_cad.csv", index=False, encoding="utf-8"
    )

    # ADNIMERGE2 tum birlesik kume icin klinik tablo
    adnimerge_tam_csv = cache_3t / "adnimerge_tam_klinik.csv"
    adnimerge_ozet_tmp = cache_3t / "adnimerge_tam_ozet.json"
    adnimerge_hazirla_fn(
        manifest_yol=tam_manifest_yol,
        adnimerge_veri_kok=Path(args.adnimerge),
        cikti_csv=adnimerge_tam_csv,
        ozet_json=adnimerge_ozet_tmp,
        bolme_smci_pmci=None,
    )

    ozet = {
        "sure_sn": round(time.time() - t0, 1),
        "zip_kurtarma": zip_ozet,
        "tek_dcm_kontrol": tek_dcm_ozet,
        "multiframe_eklenen": len(mf_gecerli_ciftler),
        "bagimsiz_3t": {
            "toplam": int(len(bagimsiz_3t)),
            "siniflar": {str(k): int(v) for k, v in bagimsiz_3t["label"].value_counts().items()},
            "longitudinal": {str(k): int(v) for k, v in long_3t["label"].value_counts().items()},
            "dislanan": dis_3t,
        },
        "tam_15t_3t": {
            "toplam": int(len(tam_15t_3t)),
            "alan_dagilimi": {str(k): int(v) for k, v in tam_15t_3t["field"].value_counts().items()},
            "siniflar": {str(k): int(v) for k, v in tam_15t_3t["label"].value_counts().items()},
            "longitudinal": {str(k): int(v) for k, v in long_tam["label"].value_counts().items()},
            "dislanan": dis_tam,
        },
    }
    with open(cikti_kok / "veri_envanter_ozeti.json", "w", encoding="utf-8") as f:
        json.dump(ozet, f, indent=2, ensure_ascii=False)

    print("\n=== ENVANTER OZETI ===", flush=True)
    print(f"Bagimsiz 3.0T : N={ozet['bagimsiz_3t']['toplam']} | {ozet['bagimsiz_3t']['siniflar']}", flush=True)
    print(f"  Longitudinal: {ozet['bagimsiz_3t']['longitudinal']}", flush=True)
    print(f"Tam 1.5T+3.0T : N={ozet['tam_15t_3t']['toplam']} | {ozet['tam_15t_3t']['alan_dagilimi']} | {ozet['tam_15t_3t']['siniflar']}", flush=True)
    print(f"  Longitudinal: {ozet['tam_15t_3t']['longitudinal']}", flush=True)
    print(f"Ozet yazildi -> {cikti_kok / 'veri_envanter_ozeti.json'}", flush=True)


if __name__ == "__main__":
    main()
