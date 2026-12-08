# -*- coding: utf-8 -*-
"""
egit_ve_degerlendir.py — Canlı epoch loglamalı, early-stopping'li ADNI 5-kat CV eğitim boru hattı.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.ortak.bolme_ve_veri import (  # noqa: E402
    bolme_olustur,
    gorev_etiket_haritasi,
    ramden_yukle,
    yukleyici_olustur,
)
from adni_egitim.ortak.modeller import (  # noqa: E402
    DERIN_MODELLER,
    TUM_MODELLER,
    bolgesel_ozellik_cikar,
    egit_catboost,
    egit_lightgbm,
    hibrit_ozellik_birlestir,
    model_olustur,
)


def tohum_sabitle(tohum: int) -> None:
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tohum)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metrik_hesapla(y_gercek: np.ndarray, y_olasilik: np.ndarray, sinif_sayisi: int) -> dict:
    y_tahmin = np.argmax(y_olasilik, axis=1)
    bacc = float(balanced_accuracy_score(y_gercek, y_tahmin))
    acc = float(accuracy_score(y_gercek, y_tahmin))
    f1 = float(f1_score(y_gercek, y_tahmin, average="macro", zero_division=0))
    prec = float(precision_score(y_gercek, y_tahmin, average="macro", zero_division=0))
    rec = float(recall_score(y_gercek, y_tahmin, average="macro", zero_division=0))
    try:
        if sinif_sayisi == 2:
            auc = float(roc_auc_score(y_gercek, y_olasilik[:, 1]))
        else:
            auc = float(roc_auc_score(y_gercek, y_olasilik, multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")
    cm = confusion_matrix(y_gercek, y_tahmin, labels=list(range(sinif_sayisi)))
    return {
        "acc": acc,
        "bacc": bacc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "auc": auc,
        "cm": cm.tolist(),
    }


def _amp_scaler(cihaz: torch.device):
    etkin = cihaz.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=etkin)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=etkin)


@torch.no_grad()
def derin_degerlendir(model: nn.Module, dl, cihaz: torch.device, kriter, tta: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    kayiplar = []
    gercekler, olasiliklar = [], []
    for x, y, _ in dl:
        x = x.to(cihaz, non_blocking=True)
        y = y.to(cihaz, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
            logits = model(x)
            if tta:
                logits_flip = model(torch.flip(x, dims=[-1]))
                logits = 0.5 * (logits + logits_flip)
            loss = kriter(logits, y)
        kayiplar.append(float(loss.item()) * x.size(0))
        prob = torch.softmax(logits.float(), dim=1).cpu().numpy()
        gercekler.append(y.cpu().numpy())
        olasiliklar.append(prob)
    y_true = np.concatenate(gercekler, axis=0)
    y_prob = np.concatenate(olasiliklar, axis=0)
    ort_kayip = sum(kayiplar) / max(len(y_true), 1)
    return ort_kayip, y_true, y_prob


@torch.no_grad()
def derin_ve_anatomik_ozellik_cikar(model: nn.Module, dl, veri_kok: Path, cihaz: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    derinler, anatomikler, etiketler = [], [], []
    for x, y, sidler in dl:
        x = x.to(cihaz, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
            feat = model.ozellik_cikar(x)
        derinler.append(feat.float().cpu().numpy())
        for sid in sidler:
            anatomikler.append(bolgesel_ozellik_cikar(ramden_yukle(veri_kok, sid)))
        etiketler.append(y.numpy())
    return np.concatenate(derinler, axis=0), np.stack(anatomikler, axis=0), np.concatenate(etiketler, axis=0)


def egri_ciz(gecmis: dict, kayit_yol: Path, baslik: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ep = range(1, len(gecmis["tr_loss"]) + 1)
    ax1.plot(ep, gecmis["tr_loss"], label="Egitim Kayip")
    if "te_loss" in gecmis and gecmis["te_loss"]:
        ax1.plot(ep, gecmis["te_loss"], label="Test Kayip")
    ax1.plot(ep, gecmis["va_loss"], label="Dogrulama Kayip")
    ax1.set_title(f"{baslik} — Kayip")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(ep, gecmis["tr_f1"], label="Egitim Macro-F1")
    if "te_f1" in gecmis and gecmis["te_f1"]:
        ax2.plot(ep, gecmis["te_f1"], label="Test Macro-F1")
    ax2.plot(ep, gecmis["va_f1"], label="Dogrulama Macro-F1")
    ax2.set_title(f"{baslik} — Macro-F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro-F1")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(kayit_yol, dpi=130, bbox_inches="tight")
    plt.close(fig)


def cm_ciz(cm: np.ndarray, sinif_adlari: list[str], kayit_yol: Path, baslik: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=sinif_adlari, yticklabels=sinif_adlari, ax=ax)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(baslik)
    plt.tight_layout()
    plt.savefig(kayit_yol, dpi=130, bbox_inches="tight")
    plt.close(fig)


def derin_kat_egit(
    model_adi: str,
    kat_no: int,
    bolme_df: pd.DataFrame,
    veri_kok: Path,
    cikti_kok: Path,
    gorev: str,
    sinif_sayisi: int,
    cihaz: torch.device,
    args,
) -> dict:
    tr_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["val_kat"] != kat_no)]
    va_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["val_kat"] == kat_no)]
    te_df = bolme_df[bolme_df["bolum"] == "test"]

    tr_ds, tr_dl = yukleyici_olustur(tr_df, veri_kok, gorev, egitim=True, batch=args.batch, isci=args.isci, tohum=args.tohum + kat_no)
    _, va_dl = yukleyici_olustur(va_df, veri_kok, gorev, egitim=False, batch=args.batch * 2, isci=args.isci, tohum=args.tohum)
    _, te_dl = yukleyici_olustur(te_df, veri_kok, gorev, egitim=False, batch=args.batch * 2, isci=args.isci, tohum=args.tohum)

    agirlik_yol = cikti_kok / "agirliklar" / f"{model_adi}_{gorev}{args.son_ek}_kat{kat_no}.pth"
    agirlik_yol.parent.mkdir(parents=True, exist_ok=True)

    model = model_olustur(model_adi, sinif_sayisi=sinif_sayisi, on_egitimli=not args.on_egitimsiz).to(cihaz)
    sinif_w = tr_ds.sinif_agirliklari().to(cihaz)
    kriter = nn.CrossEntropyLoss(weight=sinif_w, label_smoothing=0.05)
    scaler = _amp_scaler(cihaz)

    iki_asama = hasattr(model, "govde_ac") and args.isinma_epoch > 0
    if iki_asama:
        model.govde_ac("donuk")
        opt = torch.optim.AdamW(model.parametre_gruplari(args.lr), weight_decay=5e-3)
    else:
        if hasattr(model, "govde_ac"):
            model.govde_ac("ust_asama")
        gruplar = model.parametre_gruplari(args.lr) if hasattr(model, "parametre_gruplari") else model.parameters()
        opt = torch.optim.AdamW(gruplar, lr=args.lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epoch, 1))

    en_iyi_skor = -1e9
    en_iyi_epoch = 1
    sabir_sayac = 0
    gecmis = {"tr_loss": [], "te_loss": [], "va_loss": [], "tr_f1": [], "te_f1": [], "va_f1": []}
    bas_zaman = time.time()

    print(f"  -- {model_adi} | Kat {kat_no} ({len(tr_ds)} egitim, {len(va_df)} val, {len(te_df)} test) --", flush=True)

    for ep in range(1, args.epoch + 1):
        ep_bas = time.time()
        if iki_asama and ep == args.isinma_epoch + 1:
            model.govde_ac("ust_asama")
            opt = torch.optim.AdamW(model.parametre_gruplari(args.lr), weight_decay=5e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epoch - args.isinma_epoch, 1))

        model.train()
        tr_kayip_top = 0.0
        tr_ornek = 0
        tr_y, tr_p = [], []
        for x, y, _ in tr_dl:
            x = x.to(cihaz, non_blocking=True)
            y = y.to(cihaz, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                logits = model(x)
                loss = kriter(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()

            tr_kayip_top += float(loss.item()) * x.size(0)
            tr_ornek += x.size(0)
            tr_y.append(y.detach().cpu().numpy())
            tr_p.append(torch.softmax(logits.detach().float(), dim=1).cpu().numpy())

        sched.step()
        tr_loss = tr_kayip_top / max(tr_ornek, 1)
        tr_m = metrik_hesapla(np.concatenate(tr_y), np.concatenate(tr_p), sinif_sayisi)

        va_loss, va_y, va_p = derin_degerlendir(model, va_dl, cihaz, kriter, tta=False)
        va_m = metrik_hesapla(va_y, va_p, sinif_sayisi)

        te_loss, te_y, te_p = derin_degerlendir(model, te_dl, cihaz, kriter, tta=False)
        te_m = metrik_hesapla(te_y, te_p, sinif_sayisi)

        gecmis["tr_loss"].append(tr_loss)
        gecmis["te_loss"].append(te_loss)
        gecmis["va_loss"].append(va_loss)
        gecmis["tr_f1"].append(tr_m["f1"])
        gecmis["te_f1"].append(te_m["f1"])
        gecmis["va_f1"].append(va_m["f1"])

        va_auc = va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"]
        loss_ceza = max(0.0, va_loss - 1.12)
        secim_skoru = va_m["f1"] - 0.12 * loss_ceza + 1e-3 * va_auc

        en_iyi_isaret = ""
        if secim_skoru > en_iyi_skor:
            en_iyi_skor = secim_skoru
            en_iyi_epoch = ep
            sabir_sayac = 0
            torch.save({"model": model.state_dict(), "epoch": ep, "va_metrik": va_m}, agirlik_yol)
            en_iyi_isaret = " *EN IYI*"
        else:
            if ep >= 8:
                sabir_sayac += 1

        ep_sn = time.time() - ep_bas
        print(
            f"    [Ep {ep:02d}/{args.epoch:02d}] "
            f"Train(L={tr_loss:.3f} Acc={tr_m['acc']:.3f} F1={tr_m['f1']:.3f}) | "
            f"Test(L={te_loss:.3f} Acc={te_m['acc']:.3f} F1={te_m['f1']:.3f}) | "
            f"Val(L={va_loss:.3f} Acc={va_m['acc']:.3f} F1={va_m['f1']:.3f} BAcc={va_m['bacc']:.3f} AUC={va_auc:.3f}) "
            f"Gap={tr_m['f1'] - va_m['f1']:+.3f}{en_iyi_isaret} ({ep_sn:.1f}s)",
            flush=True,
        )

        if sabir_sayac >= args.sabir:
            print(
                f"    >> Early Stopping (Epoch {ep}): {args.sabir} epoch boyunca Val skoru iyilesmedi "
                f"(En iyi Epoch={en_iyi_epoch}, Skor={en_iyi_skor:.4f}).",
                flush=True,
            )
            break

    sure_sn = time.time() - bas_zaman
    ckpt = torch.load(agirlik_yol, map_location=cihaz, weights_only=False)
    model.load_state_dict(ckpt["model"])
    _, va_y, va_p = derin_degerlendir(model, va_dl, cihaz, kriter, tta=True)
    _, te_y, te_p = derin_degerlendir(model, te_dl, cihaz, kriter, tta=True)

    return {
        "model": model_adi,
        "kat": kat_no,
        "en_iyi_epoch": int(ckpt["epoch"]),
        "sure_sn": round(sure_sn, 2),
        "val_metrik": metrik_hesapla(va_y, va_p, sinif_sayisi),
        "test_metrik": metrik_hesapla(te_y, te_p, sinif_sayisi),
        "test_y": te_y,
        "test_prob": te_p,
        "gecmis": gecmis,
        "agirlik_yol": str(agirlik_yol),
    }


def hibrit_kat_egit(
    model_adi: str,
    kat_no: int,
    bolme_df: pd.DataFrame,
    veri_kok: Path,
    cikti_kok: Path,
    gorev: str,
    sinif_sayisi: int,
    cihaz: torch.device,
    args,
) -> dict:
    temel_yol = cikti_kok / "agirliklar" / f"ozel_3d_cnn_{gorev}_kat{kat_no}.pth"
    if not temel_yol.exists():
        derin_kat_egit("ozel_3d_cnn", kat_no, bolme_df, veri_kok, cikti_kok, gorev, sinif_sayisi, cihaz, args)

    tr_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["val_kat"] != kat_no)]
    va_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["val_kat"] == kat_no)]
    te_df = bolme_df[bolme_df["bolum"] == "test"]

    _, tr_dl = yukleyici_olustur(tr_df, veri_kok, gorev, egitim=False, batch=args.batch, isci=args.isci, tohum=args.tohum)
    _, va_dl = yukleyici_olustur(va_df, veri_kok, gorev, egitim=False, batch=args.batch, isci=args.isci, tohum=args.tohum)
    _, te_dl = yukleyici_olustur(te_df, veri_kok, gorev, egitim=False, batch=args.batch, isci=args.isci, tohum=args.tohum)

    omurga = model_olustur("ozel_3d_cnn", sinif_sayisi=sinif_sayisi, on_egitimli=False).to(cihaz)
    ckpt = torch.load(temel_yol, map_location=cihaz, weights_only=False)
    omurga.load_state_dict(ckpt["model"])

    bas_zaman = time.time()
    D_tr, A_tr, y_tr = derin_ve_anatomik_ozellik_cikar(omurga, tr_dl, veri_kok, cihaz)
    D_va, A_va, y_va = derin_ve_anatomik_ozellik_cikar(omurga, va_dl, veri_kok, cihaz)
    D_te, A_te, y_te = derin_ve_anatomik_ozellik_cikar(omurga, te_dl, veri_kok, cihaz)

    X_tr, X_va, X_te = hibrit_ozellik_birlestir(D_tr, A_tr, D_va, A_va, D_te, A_te, tohum=args.tohum + kat_no)

    if model_adi == "ozel_3d_cnn_lightgbm":
        clf = egit_lightgbm(X_tr, y_tr, X_va, y_va, sinif_sayisi, tohum=args.tohum + kat_no)
    elif model_adi == "ozel_3d_cnn_catboost":
        clf = egit_catboost(X_tr, y_tr, X_va, y_va, sinif_sayisi, tohum=args.tohum + kat_no)
    else:
        raise ValueError(f"Bilinmeyen hibrit model: {model_adi}")

    va_prob = clf.predict_proba(X_va)
    te_prob = clf.predict_proba(X_te)
    sure_sn = time.time() - bas_zaman

    return {
        "model": model_adi,
        "kat": kat_no,
        "en_iyi_epoch": 0,
        "sure_sn": round(sure_sn, 2),
        "val_metrik": metrik_hesapla(y_va, va_prob, sinif_sayisi),
        "test_metrik": metrik_hesapla(y_te, te_prob, sinif_sayisi),
        "test_y": y_te,
        "test_prob": te_prob,
        "gecmis": None,
        "agirlik_yol": str(temel_yol),
    }


def main():
    p = argparse.ArgumentParser(description="ADNI 240 denek 7 model 5-kat CV eğitim ve değerlendirme")
    p.add_argument("--modeller", nargs="+", default=TUM_MODELLER, choices=TUM_MODELLER)
    p.add_argument("--gorev", default="ikili", choices=["uc", "ikili"])
    p.add_argument("--katlar", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--csv", default=r"c:\Users\ahmet\Desktop\tasarim-alzheimer\veri\adni_15t_240_dengeli.csv")
    p.add_argument("--veri_kok", default=r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_240_15t")
    p.add_argument("--cikti", default=r"c:\Users\ahmet\Desktop\tasarim-alzheimer\adni_egitim\cikti")
    p.add_argument("--epoch", type=int, default=45)
    p.add_argument("--sabir", type=int, default=12)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--isinma_epoch", type=int, default=3)
    p.add_argument("--isci", type=int, default=0)
    p.add_argument("--tohum", type=int, default=42)
    p.add_argument("--son_ek", default="")
    p.add_argument("--on_egitimsiz", action="store_true")
    args = p.parse_args()

    tohum_sabitle(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {cihaz} | Gorev: {args.gorev} | Modeller: {args.modeller}", flush=True)

    veri_kok = Path(args.veri_kok)
    cikti_kok = Path(args.cikti)
    (cikti_kok / "grafikler").mkdir(parents=True, exist_ok=True)
    (cikti_kok / "kayitlar").mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.csv, encoding="utf-8")
    bolme_tam_yol = veri_kok / f"bolme_{len(manifest)}_5kat.csv"
    if bolme_tam_yol.exists():
        bolme_df = pd.read_csv(bolme_tam_yol, encoding="utf-8")
    else:
        bolme_df = bolme_olustur(manifest, tohum=args.tohum)
        bolme_df.to_csv(bolme_tam_yol, index=False, encoding="utf-8")

    harita = gorev_etiket_haritasi(args.gorev)
    sinif_sayisi = len(harita)
    sinif_adlari = [k for k, _ in sorted(harita.items(), key=lambda kv: kv[1])]

    ozet_satirlar = []
    for model_adi in args.modeller:
        print(f"\n=== Model: {model_adi} ===", flush=True)
        kat_sonuclari = []
        test_olasiliklar = []
        test_y_ref = None

        for kat_no in args.katlar:
            tohum_sabitle(args.tohum + kat_no)
            if model_adi in DERIN_MODELLER:
                sonuc = derin_kat_egit(model_adi, kat_no, bolme_df, veri_kok, cikti_kok, args.gorev, sinif_sayisi, cihaz, args)
                if sonuc["gecmis"] is not None and kat_no == args.katlar[0]:
                    egri_ciz(
                        sonuc["gecmis"],
                        cikti_kok / "grafikler" / f"{model_adi}_{args.gorev}{args.son_ek}_egitim_egrileri.png",
                        f"{model_adi} (Kat {kat_no})",
                    )
            else:
                sonuc = hibrit_kat_egit(model_adi, kat_no, bolme_df, veri_kok, cikti_kok, args.gorev, sinif_sayisi, cihaz, args)

            vm = sonuc["val_metrik"]
            tm = sonuc["test_metrik"]
            print(
                f"  => Kat {kat_no} Ozeti | Val F1={vm['f1']:.3f} BAcc={vm['bacc']:.3f} | "
                f"Test F1={tm['f1']:.3f} BAcc={tm['bacc']:.3f} AUC={tm['auc']:.3f} ({sonuc['sure_sn']}s)",
                flush=True,
            )
            kat_sonuclari.append(
                {
                    "kat": kat_no,
                    "en_iyi_epoch": sonuc["en_iyi_epoch"],
                    "sure_sn": sonuc["sure_sn"],
                    "val_metrik": vm,
                    "test_metrik": tm,
                }
            )
            test_olasiliklar.append(sonuc["test_prob"])
            test_y_ref = sonuc["test_y"]

        ens_prob = np.mean(test_olasiliklar, axis=0)
        ens_m = metrik_hesapla(test_y_ref, ens_prob, sinif_sayisi)
        cm_ciz(
            np.array(ens_m["cm"]),
            sinif_adlari,
            cikti_kok / "grafikler" / f"{model_adi}_{args.gorev}{args.son_ek}_karmasiklik_matrisi.png",
            f"{model_adi} — Kilitli Test ({len(args.katlar)}-Kat Topluluk)",
        )

        cv_f1 = [k["val_metrik"]["f1"] for k in kat_sonuclari]
        cv_bacc = [k["val_metrik"]["bacc"] for k in kat_sonuclari]
        te_f1 = [k["test_metrik"]["f1"] for k in kat_sonuclari]
        te_bacc = [k["test_metrik"]["bacc"] for k in kat_sonuclari]
        te_auc = [k["test_metrik"]["auc"] for k in kat_sonuclari]

        kayit_ozet = {
            "model": model_adi,
            "gorev": args.gorev,
            "katlar": kat_sonuclari,
            "topluluk_test_metrik": ens_m,
        }
        with open(cikti_kok / "kayitlar" / f"{model_adi}_{args.gorev}{args.son_ek}_ozet.json", "w", encoding="utf-8") as f:
            json.dump(kayit_ozet, f, ensure_ascii=False, indent=2)

        ozet_satirlar.append(
            {
                "Model": model_adi,
                "Gorev": args.gorev,
                "CV_Val_F1_Ort": round(float(np.mean(cv_f1)), 4),
                "CV_Val_BAcc_Ort": round(float(np.mean(cv_bacc)), 4),
                "Test_F1_Ort": round(float(np.mean(te_f1)), 4),
                "Test_BAcc_Ort": round(float(np.mean(te_bacc)), 4),
                "Test_AUC_Ort": round(float(np.nanmean(te_auc)), 4),
                "Topluluk_Test_F1": round(ens_m["f1"], 4),
                "Topluluk_Test_BAcc": round(ens_m["bacc"], 4),
                "Topluluk_Test_Acc": round(ens_m["acc"], 4),
                "Topluluk_Test_AUC": round(ens_m["auc"], 4) if np.isfinite(ens_m["auc"]) else None,
            }
        )

    tablo_df = pd.DataFrame(ozet_satirlar)
    tablo_yol = cikti_kok / f"karsilastirma_tablosu_{args.gorev}{args.son_ek}.csv"
    tablo_df.to_csv(tablo_yol, index=False, encoding="utf-8")

    rapor_yol = cikti_kok / f"SONUC_RAPORU_{args.gorev}{args.son_ek}.md"
    kolonlar = list(tablo_df.columns)
    md_satirlar = [
        "| " + " | ".join(kolonlar) + " |",
        "| " + " | ".join(["---"] * len(kolonlar)) + " |",
    ]
    for _, satir in tablo_df.iterrows():
        md_satirlar.append("| " + " | ".join(str(satir[k]) for k in kolonlar) + " |")
    with open(rapor_yol, "w", encoding="utf-8") as f:
        f.write(f"# ADNI {len(manifest)} Denek (1.5T) — Model Karşılaştırma Raporu ({args.gorev})\n\n")
        f.write("\n".join(md_satirlar) + "\n")

    print(f"\nKarsilastirma tablosu -> {tablo_yol}", flush=True)
    print(f"Sonuc raporu -> {rapor_yol}", flush=True)


if __name__ == "__main__":
    main()
