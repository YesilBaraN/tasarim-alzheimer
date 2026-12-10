# -*- coding: utf-8 -*-
"""
ortak_log.py — Tum egitim betikleri icin degismez, epoch-atlamasiz
standart terminal loglama kalibi (Windows cp1254 / ASCII guvenli, flush=True).
"""
from __future__ import annotations

import math
import sys

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass


def _f(val: float | None, fmt: str = ".3f") -> str:
    if val is None:
        return "-"
    try:
        v = float(val)
    except Exception:
        return "-"
    if not math.isfinite(v):
        return "-"
    return format(v, fmt)


def kat_basligi_yaz(
    model_adi: str,
    faz_adi: str,
    kat_no: int,
    n_tr: int,
    n_va: int,
    n_te: int = 0,
) -> None:
    print(
        f"  -- {model_adi} [{faz_adi}] | Kat {kat_no} "
        f"(Train={n_tr}, Val={n_va}, Test={n_te}) --",
        flush=True,
    )


def epoch_satiri_yaz(
    ep: int,
    toplam_ep: int,
    tr_loss: float,
    tr_m: dict,
    va_loss: float,
    va_m: dict,
    te_loss: float | None = None,
    te_m: dict | None = None,
    en_iyi: bool = False,
    sure_sn: float = 0.0,
    uc_sinif: bool = False,
) -> None:
    tr_str = (
        f"Train(L={_f(tr_loss)} Acc={_f(tr_m.get('acc'))} "
        f"F1={_f(tr_m.get('f1'))} AUC={_f(tr_m.get('auc'))})"
    )
    if uc_sinif:
        va_str = (
            f"Val(L={_f(va_loss)} Acc={_f(va_m.get('acc'))} "
            f"BF1={_f(va_m.get('bf1'))} F1={_f(va_m.get('f1'))} "
            f"BAcc={_f(va_m.get('bacc'))} AUC={_f(va_m.get('auc'))})"
        )
        if te_m is not None and te_loss is not None:
            te_str = (
                f"Test(L={_f(te_loss)} Acc={_f(te_m.get('acc'))} "
                f"F1={_f(te_m.get('f1'))} BAcc={_f(te_m.get('bacc'))} "
                f"AUC={_f(te_m.get('auc'))})"
            )
        else:
            te_str = "Test(-)"
        gap_val = float(tr_m.get("f1", 0.0)) - float(va_m.get("bf1", va_m.get("f1", 0.0)))
    else:
        va_str = (
            f"Val(L={_f(va_loss)} Acc={_f(va_m.get('acc'))} "
            f"F1={_f(va_m.get('f1'))} BAcc={_f(va_m.get('bacc'))} "
            f"AUC={_f(va_m.get('auc'))})"
        )
        if te_m is not None and te_loss is not None:
            te_str = (
                f"Test(L={_f(te_loss)} Acc={_f(te_m.get('acc'))} "
                f"F1={_f(te_m.get('f1'))} BAcc={_f(te_m.get('bacc'))} "
                f"AUC={_f(te_m.get('auc'))})"
            )
        else:
            te_str = "Test(-)"
        tr_auc = tr_m.get("auc")
        va_auc = va_m.get("auc")
        if tr_auc is not None and va_auc is not None and math.isfinite(float(tr_auc)) and math.isfinite(float(va_auc)):
            gap_val = float(tr_auc) - float(va_auc)
        else:
            gap_val = float(tr_m.get("bacc", 0.0)) - float(va_m.get("bacc", 0.0))

    isaret = " *EN IYI*" if en_iyi else ""
    print(
        f"    [Ep {ep:02d}/{toplam_ep:02d}] {tr_str} | {va_str} | {te_str} | "
        f"Gap={gap_val:+.3f}{isaret} ({sure_sn:.1f}s)",
        flush=True,
    )


def early_stop_yaz(ep: int, sabir: int, en_iyi_ep: int, en_iyi_skor: float) -> None:
    print(
        f"    >> Early Stopping (Epoch {ep}): {sabir} epoch boyunca iyilesme yok "
        f"(En iyi Epoch={en_iyi_ep}, Skor={en_iyi_skor:.4f}).",
        flush=True,
    )


def kat_ozeti_yaz(
    model_adi: str,
    faz_adi: str,
    kat_no: int,
    en_iyi_ep: int,
    va_m: dict,
    te_m: dict | None = None,
    sure_sn: float = 0.0,
    uc_sinif: bool = False,
) -> None:
    if uc_sinif:
        va_s = f"Val(BF1={_f(va_m.get('bf1'))} F1={_f(va_m.get('f1'))} BAcc={_f(va_m.get('bacc'))} AUC={_f(va_m.get('auc'))})"
    else:
        va_s = f"Val(AUC={_f(va_m.get('auc'))} BAcc={_f(va_m.get('bacc'))} F1={_f(va_m.get('f1'))})"
    te_s = (
        f"Test(AUC={_f(te_m.get('auc'))} BAcc={_f(te_m.get('bacc'))} F1={_f(te_m.get('f1'))})"
        if te_m is not None
        else "Test(-)"
    )
    print(
        f"  => {model_adi} [{faz_adi}] Kat {kat_no} Ozeti (EnIyiEp={en_iyi_ep}) | {va_s} | {te_s} ({sure_sn:.1f}s)",
        flush=True,
    )
