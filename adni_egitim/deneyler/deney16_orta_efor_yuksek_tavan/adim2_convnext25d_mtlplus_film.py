# -*- coding: utf-8 -*-
r"""
adim2_convnext25d_mtlplus_film.py — Deney 16 (Yontem 2 — 2.5D Kalin-Levha + Zoom-MTL + FiLM + Multi-Head MIL):
Deney 14'un en guclu tekil modeli olan ConvNeXtTiny_25D_MIL'i 5 somut yukseltmeyle ileri tasir:
  1. 3-Kesitli Kalin Levha (Thick-Slab: 0.25*(s-1) + 0.50*s + 0.25*(s+1)): tek kesit gurultusunu bastirir.
  2. 14 Hedefli Kesit = 8 Tum-Beyin (4 koronal + 2 aksiyal + 2 sagittal) + 6 Yakinlastirilmis Bilateral MTL
     (4 koronal hipokampus kirpimi [z=14:58, x=14:82] + 2 aksiyal MTL kirpimi [y=34:78, x=14:82]) ->
     hipokampus ve entorhinal kortekste ~2.2x daha ince mekansal cozunurluk!
  3. 2-Baslikli Gated Attention MIL + Egitimde Kesit-Dropout (p=0.10): tek kesite asiri dayanmayi onler.
  4. FiLM(Age, Age^2, Sex, TIV) + Yardimci Brain-Age Basligi + GPU Tarayici-Fizigi Alan Rastgelelestirme.
  5. sMCI/pMCI icin denek-ayrik sCN/cAD agirliklarindan Sifir-Atis + Yumusak Ince-Ayar Transferi + 2-gorunumlu TTA.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

torch.set_num_threads(4)

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.ortak_d15 import (  # noqa: E402
    VARSAYILAN_BOLME_V2,
    bolme_yukle,
    dengeli_metrik_hesapla,
    ikili_metrik_hesapla,
    olasilik_satir_metrik,
    val_esik_bul,
)
from adni_egitim.deneyler.deney16_orta_efor_yuksek_tavan.ortak_d16 import (  # noqa: E402
    DengeliOrnekleyici,
    FiLMConditioner,
    IkiliYumusakKayip,
    ModelEMA,
    SiralamaDestekliKayip,
    VARSAYILAN_CIKTI_D16,
    birlesik_olasilik,
    demo_ve_yas_hazirla,
    gpu_scanner_augment_25d,
    t1_gm_csf_yukle,
    tiv_sozlugu_yukle,
    tohum_sabitle,
)

# 8 Tum-beyin + 6 Yakinlastirilmis Bilateral MTL = 14 kalin-levha kesit
COR_Y = [46, 51, 56, 61]
AX_Z = [36, 46]
SAG_X = [34, 62]
MTL_COR_Y = [46, 51, 56, 61]   # z=14:58, x=14:82 (orta hata tam simetrik!)
MTL_AX_Z = [30, 38]            # y=34:78, x=14:82


def _slab(v: np.ndarray, axis: int, idx: int) -> np.ndarray:
    """3 komsu kesitin [0.25, 0.50, 0.25] Gauss agirlikli kalin levhasi."""
    n = v.shape[axis]
    i0 = max(idx - 1, 0)
    i2 = min(idx + 1, n - 1)
    s0 = np.take(v, i0, axis=axis)
    s1 = np.take(v, idx, axis=axis)
    s2 = np.take(v, i2, axis=axis)
    return 0.25 * s0 + 0.50 * s1 + 0.25 * s2


def _hacimden_14_kesit(t1: np.ndarray, gm: np.ndarray, csf: np.ndarray, boyut: int = 144) -> np.ndarray:
    v = np.stack(
        [
            np.clip(gm, 0.0, 1.0),
            np.clip(csf, 0.0, 1.0),
            np.clip((t1 + 2.5) / 5.0, 0.0, 1.0),
        ],
        axis=0,
    ).astype(np.float32)  # (3, 96, 112, 96)

    kesitler: list[np.ndarray] = []
    # 8 Tum-beyin kalin levha
    for y in COR_Y:
        kesitler.append(_slab(v, axis=2, idx=y))          # (3, 96, 96)
    for z in AX_Z:
        kesitler.append(_slab(v, axis=1, idx=z))          # (3, 112, 96)
    for x in SAG_X:
        kesitler.append(_slab(v, axis=3, idx=x))          # (3, 96, 112)
    # 6 Yakinlastirilmis Bilateral MTL kalin levha (tam orta-hat simetrik: x=14..82)
    for y in MTL_COR_Y:
        sl = _slab(v, axis=2, idx=y)                      # (3, 96, 96)
        kesitler.append(sl[:, 14:58, 14:82])              # (3, 44, 68)
    for z in MTL_AX_Z:
        sl = _slab(v, axis=1, idx=z)                      # (3, 112, 96)
        kesitler.append(sl[:, 34:78, 14:82])              # (3, 44, 68)

    out = np.empty((14, 3, boyut, boyut), dtype=np.float16)
    for k, sl in enumerate(kesitler):
        t = torch.from_numpy(sl).unsqueeze(0)
        r = F.interpolate(t, size=(boyut, boyut), mode="bilinear", align_corners=False).squeeze(0)
        out[k] = r.numpy().astype(np.float16)
    return out


def _ram_14kesit_yukle(sids: list[str], boyut: int = 144) -> np.ndarray:
    arr = np.empty((len(sids), 14, 3, boyut, boyut), dtype=np.float16)
    for i, sid in enumerate(sids):
        t1, gm, csf = t1_gm_csf_yukle(str(sid))
        arr[i] = _hacimden_14_kesit(t1, gm, csf, boyut=boyut)
    return arr


class Kesit14FiLMDataset(Dataset):
    def __init__(
        self,
        X_ram: np.ndarray,
        demo: np.ndarray,
        age_t: np.ndarray,
        y: np.ndarray,
        egitim: bool = False,
    ):
        self.X = X_ram
        self.demo = demo.astype(np.float32)
        self.age_t = age_t.astype(np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.egitim = egitim

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        x = self.X[idx].astype(np.float32)  # (14, 3, H, W)
        if self.egitim:
            if np.random.rand() < 0.5:
                x = x[:, :, :, ::-1].copy()
                # Sagittal sol/sag (indeks 6 ve 7) yer degistirir
                x[[6, 7]] = x[[7, 6]]
            dy = int(np.random.randint(-5, 6))
            dx = int(np.random.randint(-5, 6))
            if dy != 0:
                x = np.roll(x, dy, axis=2)
            if dx != 0:
                x = np.roll(x, dx, axis=3)
        return (
            torch.from_numpy(x),
            torch.from_numpy(self.demo[idx]),
            torch.tensor(self.age_t[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long),
        )


class ConvNeXt25DMTLPlusFiLM(nn.Module):
    """
    ConvNeXt-Tiny + 14 Konumsal/Olcek Gommesi + Kesit-Dropout + 2-Baslikli Gated MIL +
    FiLM(Age, Age^2, Sex, TIV) + Yardimci Brain-Age Basligi.
    """

    def __init__(self, uc_sinif: bool = False, pretrained: bool = True):
        super().__init__()
        self.uc_sinif = uc_sinif
        w = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        base = convnext_tiny(weights=w)
        self.features = base.features
        self.avgpool = base.avgpool
        self.norm_bb = nn.LayerNorm(768)

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.kesit_proj = nn.Sequential(nn.Linear(768, 192), nn.LayerNorm(192), nn.GELU())
        self.konum_emb = nn.Parameter(torch.randn(1, 14, 192) * 0.02)

        # 2-Baslikli Gated Attention MIL (1. baslik MTL odakli, 2. baslik global atrofi odakli)
        self.att_V = nn.Sequential(nn.Linear(192, 96), nn.Tanh())
        self.att_U = nn.Sequential(nn.Linear(192, 96), nn.Sigmoid())
        self.att_w = nn.Linear(96, 2)

        # Yardimci Brain-Age basligi (yas bilgisi girmeden onceki saf MR temsilinden)
        self.age_baslik = nn.Linear(384, 1)

        # FiLM fizyolojik kosullama
        self.film = FiLMConditioner(demo_dim=4, feat_dim=384)
        self.kafa = nn.Sequential(
            nn.LayerNorm(384),
            nn.Dropout(0.35),
            nn.Linear(384, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        if uc_sinif:
            self.sinif_baslik = nn.Linear(128, 3)
            self.sira_baslik = nn.Linear(128, 2)
        else:
            self.ikili_baslik = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor, demo: torch.Tensor):
        B, K, C, H, W = x.shape
        y = x.reshape(B * K, C, H, W)
        y = (y - self.img_mean) / self.img_std
        h = self.norm_bb(self.avgpool(self.features(y)).flatten(1))
        f = self.kesit_proj(h).view(B, K, -1) + self.konum_emb  # (B, 14, 192)

        # 2-baslikli Gated Attention + egitimde rastgele kesit maskeleme (p=0.10)
        att_logits = self.att_w(self.att_V(f) * self.att_U(f)).float()  # (B, 14, 2)
        if self.training:
            drop_mask = torch.rand(B, K, 1, device=f.device) < 0.10
            # En az 1 kesit acik kalsin
            all_drop = drop_mask.all(dim=1, keepdim=True)
            drop_mask = drop_mask & (~all_drop)
            att_logits = att_logits.masked_fill(drop_mask, -1e4)
        att = torch.softmax(att_logits, dim=1).to(f.dtype)  # (B, 14, 2)

        bag1 = torch.sum(att[:, :, 0:1] * f, dim=1)  # (B, 192)
        bag2 = torch.sum(att[:, :, 1:2] * f, dim=1)  # (B, 192)
        bag = torch.cat([bag1, bag2], dim=1)         # (B, 384)

        age_pred = self.age_baslik(bag).squeeze(-1)
        bag_cond = self.film(bag, demo)
        oz = self.kafa(bag_cond)
        if self.uc_sinif:
            return (self.sinif_baslik(oz), self.sira_baslik(oz)), age_pred
        return self.ikili_baslik(oz).squeeze(-1), age_pred


@torch.no_grad()
def _tahmin_tta(model: nn.Module, loader: DataLoader, device: torch.device, uc_sinif: bool, tta: bool = True) -> np.ndarray:
    model.eval()
    probs = []
    for xb, dm, _, _ in loader:
        xb = xb.to(device, non_blocking=True)
        dm = dm.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            o1, _ = model(xb, dm)
            if tta:
                xb_f = torch.flip(xb, dims=[-1]).clone()
                xb_f[:, [6, 7]] = xb_f[:, [7, 6]]
                o2, _ = model(xb_f, dm)
                if uc_sinif:
                    p = 0.5 * (birlesik_olasilik(o1[0], o1[1]) + birlesik_olasilik(o2[0], o2[1]))
                else:
                    p1 = 0.5 * (torch.sigmoid(o1) + torch.sigmoid(o2)).unsqueeze(-1)
                    p = torch.cat([1.0 - p1, p1], dim=-1)
            else:
                if uc_sinif:
                    p = birlesik_olasilik(o1[0], o1[1])
                else:
                    p1 = torch.sigmoid(o1).unsqueeze(-1)
                    p = torch.cat([1.0 - p1, p1], dim=-1)
        probs.append(p.float().cpu().numpy())
    return np.concatenate(probs, axis=0)


def gorev_egit(
    gorev: str,
    bolme_dizini: Path,
    cikti_dizini: Path,
    tiv_map: dict[str, float],
    epochs: int = 16,
    batch_size: int = 10,
    lr: float = 3e-4,
    warmstart_gorev: str | None = None,
    tohum: int = 42,
) -> dict:
    model_adi = "ConvNeXt25D_MTLPlus_FiLM"
    ok_bayrak = cikti_dizini / f"_{gorev}_{model_adi}.ok"
    oof_yol = cikti_dizini / f"oof_convnext_mtlplus_{gorev}.npy"
    te_yol = cikti_dizini / f"test_convnext_mtlplus_{gorev}.npy"
    agirlik_dir = cikti_dizini / "agirliklar"
    agirlik_dir.mkdir(parents=True, exist_ok=True)

    cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, bolme_dizini)
    has_test = len(test_df) > 0
    uc_sinif = n_sinif == 3

    if ok_bayrak.exists() and oof_yol.exists() and (not has_test or te_yol.exists()):
        print(f"[ATLA] {gorev} / {model_adi} zaten tamam.", flush=True)
        p_oof = np.load(oof_yol)
        p_te = np.load(te_yol) if has_test else None
        return olasilik_satir_metrik(gorev, model_adi, y_cv, p_oof, y_te, p_te, n_sinif)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"\n{'='*76}\n[ADIM 2 - 2.5D] {model_adi} | gorev={gorev} | CV={len(cv_df)} Test={len(test_df)} | warmstart={warmstart_gorev}\n{'='*76}", flush=True)
    X_cv = _ram_14kesit_yukle(cv_df["Subject ID"].astype(str).tolist(), boyut=128)
    X_te = _ram_14kesit_yukle(test_df["Subject ID"].astype(str).tolist(), boyut=128) if has_test else None
    print(f"  [RAM] 14 kalin-levha kesit yuklendi ({time.time()-t0:.1f}s)", flush=True)

    p_oof = np.zeros((len(cv_df), n_sinif), dtype=np.float32)
    p_te = np.zeros((len(test_df), n_sinif), dtype=np.float32) if has_test else None
    val_kat = cv_df["val_kat"].values
    katlar = sorted(np.unique(val_kat))
    huber = nn.SmoothL1Loss()

    for kat in katlar:
        tk = time.time()
        tohum_sabitle(tohum + int(kat) * 41)
        tr_m = val_kat != kat
        va_m = val_kat == kat

        dm_tr, age_tr, tiv_mu, tiv_sd = demo_ve_yas_hazirla(cv_df.loc[tr_m], tiv_map)
        dm_va, age_va, _, _ = demo_ve_yas_hazirla(cv_df.loc[va_m], tiv_map, tiv_mu, tiv_sd)
        dm_te, age_te, _, _ = demo_ve_yas_hazirla(test_df, tiv_map, tiv_mu, tiv_sd) if has_test else (None, None, 0.0, 1.0)

        tr_ds = Kesit14FiLMDataset(X_cv[tr_m], dm_tr, age_tr, y_cv[tr_m], egitim=True)
        va_ds = Kesit14FiLMDataset(X_cv[va_m], dm_va, age_va, y_cv[va_m], egitim=False)
        te_ds = Kesit14FiLMDataset(X_te, dm_te, age_te, y_te, egitim=False) if has_test else None

        sampler = DengeliOrnekleyici(y_cv[tr_m], tohum=tohum + int(kat))
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True) if has_test else None

        model = ConvNeXt25DMTLPlusFiLM(uc_sinif=uc_sinif, pretrained=(warmstart_gorev is None)).to(device)
        if warmstart_gorev:
            ws_yol = agirlik_dir / f"{model_adi}_{warmstart_gorev}_kat{kat}.pt"
            model.load_state_dict(torch.load(ws_yol, map_location=device, weights_only=True))

        bb_params = list(model.features.parameters())
        bb_ids = {id(p) for p in bb_params}
        head_params = [p for p in model.parameters() if id(p) not in bb_ids]
        opt = torch.optim.AdamW(
            [
                {"params": bb_params, "lr": lr * 0.20, "weight_decay": 1e-4},
                {"params": head_params, "lr": lr, "weight_decay": 2e-4},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        ema = ModelEMA(model, decay=0.95)
        kayip_fn = SiralamaDestekliKayip() if uc_sinif else IkiliYumusakKayip()

        en_iyi_skor, en_iyi_ep, sabir = -1e9, 0, 0
        en_va_p, en_te_p = None, None
        sabir_limit = 5

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            n_b = 0
            for xb, dm, age_b, yb in tr_loader:
                xb = xb.to(device, non_blocking=True)
                dm = dm.to(device, non_blocking=True)
                age_b = age_b.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                xb = gpu_scanner_augment_25d(xb)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out, age_pred = model(xb, dm)
                    l_cls = kayip_fn(out[0], out[1], yb) if uc_sinif else kayip_fn(out, yb)
                    l_age = huber(age_pred, age_b)
                    loss = l_cls + 0.15 * l_age
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                ema.update(model)
                tr_loss += float(loss.item())
                n_b += 1

            sched.step()
            va_p = _tahmin_tta(ema.ema, va_loader, device, uc_sinif, tta=False)
            if uc_sinif:
                m_va = dengeli_metrik_hesapla(y_cv[va_m], va_p)
                skor = 0.5 * m_va["bf1"] + 0.5 * m_va["auc"]
                va_str = f"va_bf1={m_va['bf1']:.4f} va_auc={m_va['auc']:.4f}"
            else:
                es = val_esik_bul(y_cv[va_m], va_p[:, 1])
                m_va = ikili_metrik_hesapla(y_cv[va_m], va_p[:, 1], es)
                skor = m_va["auc"]
                va_str = f"va_f1={m_va['f1']:.4f} va_auc={m_va['auc']:.4f}"

            if skor > en_iyi_skor:
                en_iyi_skor, en_iyi_ep, sabir = skor, ep, 0
                torch.save(ema.ema.state_dict(), agirlik_dir / f"{model_adi}_{gorev}_kat{kat}.pt")
                mark = "*"
            else:
                sabir += 1
                mark = " "

            if ep == 1 or ep % 4 == 0 or mark == "*" or sabir >= sabir_limit:
                print(f"  [Kat {kat} Ep {ep:02d}/{epochs}] tr_loss={tr_loss/max(n_b,1):.4f} | {va_str} {mark}", flush=True)
            if sabir >= sabir_limit:
                break

        ema.ema.load_state_dict(torch.load(agirlik_dir / f"{model_adi}_{gorev}_kat{kat}.pt", map_location=device, weights_only=True))
        p_oof[va_m] = _tahmin_tta(ema.ema, va_loader, device, uc_sinif, tta=True)
        if has_test and te_loader is not None:
            p_te += _tahmin_tta(ema.ema, te_loader, device, uc_sinif, tta=True) / len(katlar)
        print(f"  >> [Kat {kat} BITTI] en_iyi_ep={en_iyi_ep} skor={en_iyi_skor:.4f} ({time.time()-tk:.1f}s)", flush=True)

        del model, ema, opt, sched
        torch.cuda.empty_cache()
        gc.collect()

    del X_cv, X_te
    gc.collect()
    np.save(oof_yol, p_oof)
    if has_test:
        np.save(te_yol, p_te)
    ok_bayrak.write_text("ok", encoding="utf-8")

    s = olasilik_satir_metrik(gorev, model_adi, y_cv, p_oof, y_te, p_te, n_sinif)
    te_s = f"Test F1={s['test_f1']:.4f} AUC={s['test_auc']:.4f} BAcc={s['test_bacc']:.4f}" if has_test else "Test=N/A"
    print(f"\n  ==> [{gorev}] {model_adi} | OOF F1={s['oof_f1']:.4f} AUC={s['oof_auc']:.4f} | {te_s}", flush=True)
    return s


def zeroshot_scn_to_smci(bolme_dizini: Path, cikti_dizini: Path, tiv_map: dict[str, float]) -> dict:
    model_adi = "ConvNeXt25D_MTLPlus_FiLM"
    agirlik_dir = cikti_dizini / "agirliklar"
    scn_cv, _, _, _, _ = bolme_yukle("scn_cad", bolme_dizini)
    sm_cv, sm_te, y_sm_cv, y_sm_te, _ = bolme_yukle("smci_pmci", bolme_dizini)
    assert set(scn_cv["Subject ID"].astype(str)).isdisjoint(
        set(sm_cv["Subject ID"].astype(str)) | set(sm_te["Subject ID"].astype(str))
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_cv = _ram_14kesit_yukle(sm_cv["Subject ID"].astype(str).tolist(), boyut=128)
    X_te = _ram_14kesit_yukle(sm_te["Subject ID"].astype(str).tolist(), boyut=128)
    _, _, tiv_mu, tiv_sd = demo_ve_yas_hazirla(scn_cv, tiv_map)
    dm_cv, age_cv, _, _ = demo_ve_yas_hazirla(sm_cv, tiv_map, tiv_mu, tiv_sd)
    dm_te, age_te, _, _ = demo_ve_yas_hazirla(sm_te, tiv_map, tiv_mu, tiv_sd)

    dl_cv = DataLoader(Kesit14FiLMDataset(X_cv, dm_cv, age_cv, y_sm_cv, False), batch_size=12, shuffle=False)
    dl_te = DataLoader(Kesit14FiLMDataset(X_te, dm_te, age_te, y_sm_te, False), batch_size=12, shuffle=False)

    p_cv = np.zeros((len(sm_cv), 2), dtype=np.float32)
    p_te = np.zeros((len(sm_te), 2), dtype=np.float32)
    for kat in range(5):
        m = ConvNeXt25DMTLPlusFiLM(uc_sinif=False, pretrained=False).to(device)
        m.load_state_dict(torch.load(agirlik_dir / f"{model_adi}_scn_cad_kat{kat}.pt", map_location=device, weights_only=True))
        p_cv += _tahmin_tta(m, dl_cv, device, False) / 5.0
        p_te += _tahmin_tta(m, dl_te, device, False) / 5.0
        del m
        torch.cuda.empty_cache()

    np.save(cikti_dizini / "oof_convnext_mtlplus_zeroshot_smci_pmci.npy", p_cv)
    np.save(cikti_dizini / "test_convnext_mtlplus_zeroshot_smci_pmci.npy", p_te)
    s = olasilik_satir_metrik("smci_pmci", "ConvNeXt25D_MTLPlus_FiLM_ZeroShot", y_sm_cv, p_cv, y_sm_te, p_te, 2)
    print(f"  ==> [smci_pmci] ConvNeXt25D_MTLPlus_FiLM_ZeroShot | OOF F1={s['oof_f1']:.4f} AUC={s['oof_auc']:.4f} | Test F1={s['test_f1']:.4f} AUC={s['test_auc']:.4f} BAcc={s['test_bacc']:.4f}", flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME_V2)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI_D16)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    tiv_map = tiv_sozlugu_yukle()
    sonuclar = []

    sonuclar.append(gorev_egit("scn_cad", args.bolme_dizini, args.cikti_dizini, tiv_map, epochs=12, batch_size=10, lr=2.8e-4, tohum=args.tohum))
    sonuclar.append(zeroshot_scn_to_smci(args.bolme_dizini, args.cikti_dizini, tiv_map))
    sonuclar.append(gorev_egit("smci_pmci", args.bolme_dizini, args.cikti_dizini, tiv_map, epochs=11, batch_size=10, lr=1.2e-4, warmstart_gorev="scn_cad", tohum=args.tohum))
    sonuclar.append(gorev_egit("uc_sinif", args.bolme_dizini, args.cikti_dizini, tiv_map, epochs=12, batch_size=10, lr=2.5e-4, tohum=args.tohum))

    df = pd.DataFrame(sonuclar)
    df.to_csv(args.cikti_dizini / "sonuc_adim2_convnext_mtlplus.csv", index=False)
    print("\n[TAMAM] Adim 2 (ConvNeXt25D_MTLPlus_FiLM) sonuclari:", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
