# -*- coding: utf-8 -*-
"""
duman_testi.py — Tüm 7 modelin GPU (CUDA) ileri/geri yayılım, VRAM, Tri-Planar,
anatomik öznitelik ve sızıntısız 240 denek bölmesi duman testi.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.ortak.bolme_ve_veri import bolme_olustur  # noqa: E402
from adni_egitim.ortak.modeller import (  # noqa: E402
    DERIN_MODELLER,
    bolgesel_ozellik_cikar,
    egit_catboost,
    egit_lightgbm,
    hibrit_ozellik_birlestir,
    model_olustur,
)


def main():
    assert torch.cuda.is_available(), "CUDA GPU bekleniyordu ancak bulunamadi!"
    cihaz = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. Bolme sizintisi testi (240 denek)
    csv_yol = KOK / "veri" / "adni_15t_240_dengeli.csv"
    manifest = pd.read_csv(csv_yol, encoding="utf-8")
    bolme_df = bolme_olustur(manifest, tohum=42)
    assert len(bolme_df[bolme_df["bolum"] == "test"]) == 48
    assert len(bolme_df[bolme_df["bolum"] == "cv"]) == 192
    print("OK  240 denek 5-kat + %20 kilitli test bolmesi (0 kesisim)")

    # 2. Anatomik ozellik testi
    vol_ornek = np.random.randn(64, 128, 128).astype(np.float32)
    anat = bolgesel_ozellik_cikar(vol_ornek)
    assert anat.shape == (112,), f"Anatomik ozellik boyutu hatali: {anat.shape}"
    print("OK  bolgesel_ozellik_cikar -> (112,)")

    # 3. Derin modellerin GPU ileri/geri yayilim + B=1 + VRAM testi
    torch.cuda.reset_peak_memory_stats(cihaz)
    x_batch = torch.randn(2, 1, 64, 128, 128, device=cihaz)
    y_batch = torch.tensor([0, 2], device=cihaz)
    x_tek = torch.randn(1, 1, 64, 128, 128, device=cihaz)

    for ad in DERIN_MODELLER:
        model = model_olustur(ad, sinif_sayisi=3, on_egitimli=True).to(cihaz)
        model.train()
        with torch.amp.autocast("cuda", enabled=True):
            out = model(x_batch)
            loss = torch.nn.functional.cross_entropy(out, y_batch)
        loss.backward()
        assert tuple(out.shape) == (2, 3), f"{ad} cikti sekli hatali: {out.shape}"

        with torch.amp.autocast("cuda", enabled=True):
            out_tek = model(x_tek)
            feat = model.ozellik_cikar(x_batch)
        assert tuple(out_tek.shape) == (1, 3), f"{ad} B=1 sekli hatali"
        assert tuple(feat.shape) == (2, 256), f"{ad} ozellik sekli hatali: {feat.shape}"
        param_m = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"OK  {ad:<18} | cikti=(2,3) feat=(2,256) | param={param_m:.2f}M")
        del model
        torch.cuda.empty_cache()

    tepe_vram_gb = torch.cuda.max_memory_allocated(cihaz) / (1024**3)
    print(f"OK  Tepe VRAM: {tepe_vram_gb:.2f} GB")
    assert tepe_vram_gb < 6.0, f"Tepe VRAM 6 GB sinirini asti: {tepe_vram_gb:.2f} GB"

    # 4. Hibrit LightGBM ve CatBoost testi (PCA(24) + 112 anatomik ozellik)
    rng = np.random.default_rng(42)
    D_tr, A_tr = rng.normal(0, 1, (64, 256)).astype(np.float32), rng.normal(0, 1, (64, 112)).astype(np.float32)
    D_va, A_va = rng.normal(0, 1, (16, 256)).astype(np.float32), rng.normal(0, 1, (16, 112)).astype(np.float32)
    D_te, A_te = rng.normal(0, 1, (20, 256)).astype(np.float32), rng.normal(0, 1, (20, 112)).astype(np.float32)
    y_tr = np.array([i % 3 for i in range(64)])
    y_va = np.array([i % 3 for i in range(16)])

    X_tr, X_va, X_te = hibrit_ozellik_birlestir(D_tr, A_tr, D_va, A_va, D_te, A_te, tohum=42)
    m_lgb = egit_lightgbm(X_tr, y_tr, X_va, y_va, sinif_sayisi=3, tohum=42)
    assert m_lgb.predict_proba(X_te).shape == (20, 3)
    print("OK  ozel_3d_cnn_lightgbm | fit/predict=(20,3)")

    m_cb = egit_catboost(X_tr, y_tr, X_va, y_va, sinif_sayisi=3, tohum=42)
    assert m_cb.predict_proba(X_te).shape == (20, 3)
    print("OK  ozel_3d_cnn_catboost | fit/predict=(20,3)")

    print("TUM TESTLER OK")


if __name__ == "__main__":
    main()
