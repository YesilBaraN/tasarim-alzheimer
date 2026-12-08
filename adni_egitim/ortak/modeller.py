# -*- coding: utf-8 -*-
"""
modeller.py — ADNI 3B T1 MRI sınıflandırması için 7 model mimarisi ve anatomik+derin hibrit yardımcılar.

Modeller:
  1. temel_3d_cnn          : GroupNorm'lu 3 bloklu 3D CNN
  2. ozel_3d_cnn           : 4 kademeli 3B Rezidüel + SE3D + GroupNorm + Avg/Max havuzlama
  3. convnext_tiny         : Ön eğitimli ConvNeXt-Tiny + Tri-Planar (Axial+Coronal+Sagittal) 2.5D MIL
  4. efficientnet_b0       : Ön eğitimli EfficientNet-B0 + Tri-Planar 2.5D MIL
  5. resnet50              : Ön eğitimli ResNet-50 + Tri-Planar 2.5D MIL
  6. ozel_3d_cnn_lightgbm  : 112 anatomik bölge özelliği + PCA(24) derin öznitelik + LightGBM
  7. ozel_3d_cnn_catboost  : 112 anatomik bölge özelliği + PCA(24) derin öznitelik + CatBoost
"""
from __future__ import annotations

import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

DERIN_MODELLER = ["temel_3d_cnn", "ozel_3d_cnn", "convnext_tiny", "efficientnet_b0", "resnet50"]
HIBRIT_MODELLER = ["ozel_3d_cnn_lightgbm", "ozel_3d_cnn_catboost"]
TUM_MODELLER = DERIN_MODELLER + HIBRIT_MODELLER


def _gn(kanal: int) -> nn.GroupNorm:
    gruplar = min(8, kanal)
    while kanal % gruplar != 0 and gruplar > 1:
        gruplar -= 1
    return nn.GroupNorm(gruplar, kanal)


class SiniflandirmaBasligi(nn.Module):
    """LayerNorm tabanlı kararlı 256 nöronlu başlık + Dropout(0.4) + çıkış katmanı."""

    def __init__(self, girdi_boyut: int, sinif_sayisi: int, ara_boyut: int = 256, dropout: float = 0.4):
        super().__init__()
        self.fc1 = nn.Linear(girdi_boyut, ara_boyut)
        self.norm1 = nn.LayerNorm(ara_boyut)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ara_boyut, sinif_sayisi)

    def ozellik_cikar(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm1(self.fc1(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.ozellik_cikar(x)))


class Temel3DCNN(nn.Module):
    """GroupNorm destekli klasik 3 bloklu 3D CNN."""

    def __init__(self, sinif_sayisi: int = 3):
        super().__init__()
        self.ozellik = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, padding=1, bias=False),
            _gn(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            _gn(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, kernel_size=3, padding=1, bias=False),
            _gn(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.AdaptiveAvgPool3d((2, 2, 2)),
        )
        self.baslik = SiniflandirmaBasligi(128 * 8, sinif_sayisi, ara_boyut=256, dropout=0.4)

    def ozellik_cikar(self, x: torch.Tensor) -> torch.Tensor:
        return self.baslik.ozellik_cikar(self.ozellik(x).flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.baslik(self.ozellik(x).flatten(1))


class SE3D(nn.Module):
    """3B Squeeze-and-Excitation kanal dikkat bloğu."""

    def __init__(self, kanal: int, oran: int = 8):
        super().__init__()
        gizli = max(kanal // oran, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(kanal, gizli),
            nn.ReLU(inplace=True),
            nn.Linear(gizli, kanal),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1, 1)
        return x * w


class ResSEBlok3D(nn.Module):
    """GroupNorm'lu 3B Rezidüel Evrişim + SE3D blok yapısı."""

    def __init__(self, giris: int, cikis: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(giris, cikis, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = _gn(cikis)
        self.conv2 = nn.Conv3d(cikis, cikis, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = _gn(cikis)
        self.se = SE3D(cikis)
        self.act = nn.ReLU(inplace=True)
        self.kisayol = (
            nn.Sequential(
                nn.Conv3d(giris, cikis, kernel_size=1, stride=stride, bias=False),
                _gn(cikis),
            )
            if (stride != 1 or giris != cikis)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        out = self.se(self.gn2(self.conv2(out)))
        return self.act(out + self.kisayol(x))


class Ozel3DCNN(nn.Module):
    """GroupNorm + SE3D + Dropout3d destekli 4 kademeli özelleştirilmiş 3D CNN."""

    def __init__(self, sinif_sayisi: int = 3):
        super().__init__()
        self.kok = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
            _gn(32),
            nn.ReLU(inplace=True),
        )
        self.asama1 = ResSEBlok3D(32, 32, stride=1)
        self.asama2 = ResSEBlok3D(32, 64, stride=2)
        self.drop3d = nn.Dropout3d(0.10)
        self.asama3 = ResSEBlok3D(64, 128, stride=2)
        self.asama4 = ResSEBlok3D(128, 256, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.baslik = SiniflandirmaBasligi(512, sinif_sayisi, ara_boyut=256, dropout=0.4)

    def _govde_ozellik(self, x: torch.Tensor) -> torch.Tensor:
        h = self.kok(x)
        h = self.asama1(h)
        h = self.drop3d(self.asama2(h))
        h = self.asama3(h)
        h = self.asama4(h)
        return torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)

    def ozellik_cikar(self, x: torch.Tensor) -> torch.Tensor:
        return self.baslik.ozellik_cikar(self._govde_ozellik(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.baslik(self._govde_ozellik(x))


class DilimDikkat25DModeli(nn.Module):
    """
    Darboğazlı (64-boyut), seçici üst-aşama çözmeli ve stokastik kesit kaydırmalı
    Tri-Planar (4 Axial + 4 Coronal + 4 Sagittal = 12 üçlü kesit, 192x192) 2.5D MIL mimarisi.
    """

    def __init__(
        self,
        omurga_adi: str,
        sinif_sayisi: int = 3,
        on_egitimli: bool = True,
        dilim_sayisi: int = 12,
        giris_boyut: int = 192,
    ):
        super().__init__()
        self.omurga_adi = omurga_adi
        self.dilim_sayisi = dilim_sayisi
        self.giris_boyut = giris_boyut
        self.k_duzlem = max(1, dilim_sayisi // 3)
        toplam_k = self.k_duzlem * 3

        self.govde, ozellik_boyut = self._omurga_yukle(omurga_adi, on_egitimli)
        self.ozellik_boyut = ozellik_boyut

        darbogaz = 256
        self.kesit_proj = nn.Sequential(
            nn.Linear(ozellik_boyut, darbogaz),
            nn.LayerNorm(darbogaz),
            nn.GELU(),
        )
        self.konum_emb = nn.Parameter(torch.zeros(1, toplam_k, darbogaz))
        nn.init.trunc_normal_(self.konum_emb, std=0.02)

        att_gizli = 64
        self.duzlem_att_V = nn.ModuleList([nn.Sequential(nn.Linear(darbogaz, att_gizli), nn.Tanh()) for _ in range(3)])
        self.duzlem_att_U = nn.ModuleList([nn.Sequential(nn.Linear(darbogaz, att_gizli), nn.Sigmoid()) for _ in range(3)])
        self.duzlem_att_w = nn.ModuleList([nn.Linear(att_gizli, 1) for _ in range(3)])

        self.duzlem_birlestir = nn.Sequential(
            nn.Linear(3 * darbogaz, darbogaz),
            nn.LayerNorm(darbogaz),
            nn.GELU(),
            nn.Dropout(0.25),
        )

        self.baslik = SiniflandirmaBasligi(darbogaz, sinif_sayisi, ara_boyut=darbogaz, dropout=0.35)

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def _omurga_yukle(omurga_adi: str, on_egitimli: bool) -> tuple[nn.Module, int]:
        if omurga_adi == "convnext_tiny":
            w = models.ConvNeXt_Tiny_Weights.DEFAULT if on_egitimli else None
            net = models.convnext_tiny(weights=w)
            oz_boyut = net.classifier[2].in_features
            net.classifier = nn.Identity()
            govde = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
            return govde, oz_boyut
        if omurga_adi == "efficientnet_b0":
            w = models.EfficientNet_B0_Weights.DEFAULT if on_egitimli else None
            net = models.efficientnet_b0(weights=w)
            oz_boyut = net.classifier[1].in_features
            govde = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
            return govde, oz_boyut
        if omurga_adi == "resnet50":
            w = models.ResNet50_Weights.DEFAULT if on_egitimli else None
            net = models.resnet50(weights=w)
            oz_boyut = net.fc.in_features
            net.fc = nn.Identity()
            return net, oz_boyut
        raise ValueError(f"Bilinmeyen 2.5D omurga: {omurga_adi}")

    def govde_ac(self, seviye: str = "ust_asama") -> None:
        """Omurganın alt aşamalarını dondurur; 'ust_asama' ile son iki aşamayı açar."""
        for p in self.govde.parameters():
            p.requires_grad = False
        if seviye == "donuk":
            return
        if seviye == "ust_asama":
            if self.omurga_adi in ("convnext_tiny", "efficientnet_b0"):
                for blok in self.govde[0][5:]:
                    for p in blok.parameters():
                        p.requires_grad = True
            elif self.omurga_adi == "resnet50":
                for katman in (self.govde.layer3, self.govde.layer4):
                    for p in katman.parameters():
                        p.requires_grad = True
            return
        raise ValueError(f"Bilinmeyen govde_ac seviyesi: {seviye}")

    def govde_dondur(self, dondur: bool = True) -> None:
        self.govde_ac("donuk" if dondur else "ust_asama")

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for mod in self.govde.modules():
                params = list(mod.parameters(recurse=False))
                if params and not any(p.requires_grad for p in params):
                    mod.eval()
        return self

    def parametre_gruplari(self, lr: float) -> list[dict]:
        govde_params = [p for p in self.govde.parameters() if p.requires_grad]
        kafa_params = (
            list(self.kesit_proj.parameters())
            + [self.konum_emb]
            + list(self.duzlem_att_V.parameters())
            + list(self.duzlem_att_U.parameters())
            + list(self.duzlem_att_w.parameters())
            + list(self.duzlem_birlestir.parameters())
            + list(self.baslik.parameters())
        )
        gruplar = [{"params": kafa_params, "lr": lr}]
        if govde_params:
            gruplar.append({"params": govde_params, "lr": lr * 0.20})
        return gruplar

    def _indeksler(self, bas: float, bit: float, boyut: int, k: int, cihaz: torch.device) -> torch.Tensor:
        idx = torch.linspace(int(boyut * bas), int(boyut * bit), steps=k, device=cihaz).round().long()
        if self.training:
            idx = idx + torch.randint(-1, 2, idx.shape, device=cihaz)
        return idx.clamp(1, boyut - 2)

    def _triplanar_dilimler(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 1, D, H, W) -> 4 Axial + 4 Coronal + 4 Sagittal üçlü kesit -> (B * 12, 3, S, S)."""
        b, _, d, h, w = x.shape
        k = self.k_duzlem
        parcalar = []

        for z in self._indeksler(0.30, 0.70, d, k, x.device):
            sl = x[:, 0, z - 1 : z + 2, :, :]
            parcalar.append(F.interpolate(sl, size=(self.giris_boyut, self.giris_boyut), mode="bilinear", align_corners=False))

        for y in self._indeksler(0.34, 0.66, h, k, x.device):
            sl = x[:, 0, :, y - 1 : y + 2, :].permute(0, 2, 1, 3)
            parcalar.append(F.interpolate(sl, size=(self.giris_boyut, self.giris_boyut), mode="bilinear", align_corners=False))

        for xi in self._indeksler(0.30, 0.70, w, k, x.device):
            sl = x[:, 0, :, :, xi - 1 : xi + 2].permute(0, 3, 1, 2)
            parcalar.append(F.interpolate(sl, size=(self.giris_boyut, self.giris_boyut), mode="bilinear", align_corners=False))

        yigin = torch.stack(parcalar, dim=1)
        self._son_k = yigin.size(1)
        yigin = yigin.view(b * self._son_k, 3, self.giris_boyut, self.giris_boyut)
        yigin = torch.clamp((yigin + 2.5) / 5.5, 0.0, 1.0)
        return (yigin - self.img_mean) / self.img_std

    def _havuz_ozellik(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        k = self.k_duzlem
        dilimler = self._triplanar_dilimler(x)
        f = self.kesit_proj(self.govde(dilimler).view(b, self._son_k, -1)) + self.konum_emb

        duzlem_vektorleri = []
        for idx in range(3):
            f_d = f[:, idx * k : (idx + 1) * k, :]
            a = torch.softmax(self.duzlem_att_w[idx](self.duzlem_att_V[idx](f_d) * self.duzlem_att_U[idx](f_d)), dim=1)
            duzlem_vektorleri.append(torch.sum(a * f_d, dim=1))

        birlesik = torch.cat(duzlem_vektorleri, dim=1)
        return self.duzlem_birlestir(birlesik)

    def ozellik_cikar(self, x: torch.Tensor) -> torch.Tensor:
        return self.baslik.ozellik_cikar(self._havuz_ozellik(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.baslik(self._havuz_ozellik(x))


def bolgesel_ozellik_cikar(vol_np: np.ndarray) -> np.ndarray:
    """
    (D, H, W) beyin hacminden global + 3x3x3 stereotaktik alt-bölge doku oranları
    (BOS/atrofi < -0.6, gri cevher [-0.6, 0.4), beyaz cevher >= 0.4) ve ortalama yoğunlukları
    (toplam 28 * 4 = 112 anatomik öznitelik) çıkarır.
    """
    d, h, w = vol_np.shape
    oz = []

    def _bolge_ist(bölge: np.ndarray):
        m = bölge != 0.0
        n = int(m.sum())
        if n < 10:
            return [0.0, 0.0, 0.0, 0.0]
        v = bölge[m]
        csf = float(np.mean(v < -0.6))
        gm = float(np.mean((v >= -0.6) & (v < 0.4)))
        wm = float(np.mean(v >= 0.4))
        ort = float(np.mean(v))
        return [csf, gm, wm, ort]

    oz.extend(_bolge_ist(vol_np))
    zs = np.linspace(0, d, 4, dtype=int)
    ys = np.linspace(0, h, 4, dtype=int)
    xs = np.linspace(0, w, 4, dtype=int)
    for iz in range(3):
        for iy in range(3):
            for ix in range(3):
                oz.extend(_bolge_ist(vol_np[zs[iz] : zs[iz + 1], ys[iy] : ys[iy + 1], xs[ix] : xs[ix + 1]]))
    return np.array(oz, dtype=np.float32)


def model_olustur(ad: str, sinif_sayisi: int = 3, on_egitimli: bool = True, dilim_sayisi: int = 12) -> nn.Module:
    if ad == "temel_3d_cnn":
        return Temel3DCNN(sinif_sayisi=sinif_sayisi)
    if ad == "ozel_3d_cnn":
        return Ozel3DCNN(sinif_sayisi=sinif_sayisi)
    if ad in ("convnext_tiny", "efficientnet_b0", "resnet50"):
        return DilimDikkat25DModeli(
            omurga_adi=ad,
            sinif_sayisi=sinif_sayisi,
            on_egitimli=on_egitimli,
            dilim_sayisi=dilim_sayisi,
        )
    raise ValueError(f"Desteklenmeyen derin model: {ad}")


def hibrit_ozellik_birlestir(
    D_tr: np.ndarray,
    A_tr: np.ndarray,
    D_va: np.ndarray,
    A_va: np.ndarray,
    D_te: np.ndarray,
    A_te: np.ndarray,
    tohum: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Yalnızca eğitim katında fit edilen PCA(24) + StandardScaler ile derin ve anatomik öznitelikleri birleştirir."""
    n_bilesen = max(2, min(24, D_tr.shape[0] - 1, D_tr.shape[1]))
    d_scaler = StandardScaler()
    pca = PCA(n_components=n_bilesen, random_state=tohum)

    D_tr_p = pca.fit_transform(d_scaler.fit_transform(D_tr))
    D_va_p = pca.transform(d_scaler.transform(D_va))
    D_te_p = pca.transform(d_scaler.transform(D_te))

    X_tr = np.hstack([A_tr, D_tr_p])
    X_va = np.hstack([A_va, D_va_p])
    X_te = np.hstack([A_te, D_te_p])

    tum_scaler = StandardScaler()
    return tum_scaler.fit_transform(X_tr), tum_scaler.transform(X_va), tum_scaler.transform(X_te)


def egit_lightgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    sinif_sayisi: int,
    tohum: int = 42,
):
    import lightgbm as lgb

    clf = lgb.LGBMClassifier(
        objective="multiclass" if sinif_sayisi > 2 else "binary",
        num_class=sinif_sayisi if sinif_sayisi > 2 else 1,
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=7,
        min_child_samples=5,
        min_data_in_bin=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=tohum,
        verbose=-1,
    )
    clf.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    return clf


def egit_catboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    sinif_sayisi: int,
    tohum: int = 42,
):
    from catboost import CatBoostClassifier

    clf = CatBoostClassifier(
        loss_function="MultiClass" if sinif_sayisi > 2 else "Logloss",
        iterations=500,
        learning_rate=0.035,
        depth=4,
        l2_leaf_reg=6.0,
        auto_class_weights="Balanced",
        random_seed=tohum,
        verbose=False,
        allow_writing_files=False,
    )
    clf.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=35, verbose=False)
    return clf
