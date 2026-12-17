"""
Deneysel değerlendirme betiği.

- CrackForest veri seti: 001-040 parametre ayarlama, 041-118 test kümesi
- 5 yöntemin karşılaştırması (Kesinlik, Duyarlılık, F1, IoU, süre)
- Hasar oranı doğruluğu (tahmin vs. gerçek ızgara hasar oranı)
- Önerilen yöntem için ablasyon çalışması
- Gürültü / aydınlatma dayanıklılık testi
- Rapor için tüm figürler -> figures/, tablolar -> results/

Çalıştırma:  python evaluate.py
"""
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crack_detector import (METHODS, Params, evaluate, measure_damage, overlay,
                            damage_heatmap, method_blackhat, postprocess, preprocess)
from dataset import load_cfd
from skimage.filters import apply_hysteresis_threshold, threshold_otsu

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "axes.axisbelow": True})

P = Params()
DATA = load_cfd()
TEST = [d for d in DATA if int(d[0]) > 40]
print(f"Toplam {len(DATA)} görüntü, test kümesi {len(TEST)} görüntü")


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1) Yöntem karşılaştırması
# ---------------------------------------------------------------------------
rows, preds = [], {}
for mname, fn in METHODS.items():
    t0 = time.perf_counter()
    for name, img, gt in TEST:
        pred = fn(img, P)
        preds[(mname, name)] = pred
        m = evaluate(pred, gt)
        rows.append({"Yöntem": mname, "Görüntü": name, **m})
    dt = (time.perf_counter() - t0) / len(TEST) * 1000
    for r in rows:
        if r["Yöntem"] == mname:
            r["ms"] = dt

df = pd.DataFrame(rows)
summary = df.groupby("Yöntem", sort=False)[["precision", "recall", "f1", "iou", "ms"]].mean()
summary.to_csv(os.path.join(RES, "yontem_karsilastirma.csv"), float_format="%.4f")
df.to_csv(os.path.join(RES, "goruntu_bazli_sonuclar.csv"), index=False, float_format="%.4f")
print(summary.round(3))

# Çubuk grafik
fig, ax = plt.subplots(figsize=(9, 4))
metrics = ["precision", "recall", "f1"]
labels = ["Kesinlik", "Duyarlılık", "F1-skoru"]
x = np.arange(len(metrics))
w = 0.16
for i, (mname, r) in enumerate(summary.iterrows()):
    bars = ax.bar(x + (i - 2) * w, r[metrics], w - 0.02, color=COLORS[i], label=mname)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                f"{b.get_height():.2f}", ha="center", fontsize=7, color="#333")
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Değer (0-1)")
ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
ax.set_title("Test kümesinde (78 görüntü) yöntemlerin başarımı")
save(fig, "05_yontem_metrikleri.png")

# Görsel karşılaştırma ızgarası
samples = ["044", "062", "088", "110"]
samples = [s for s in samples if any(d[0] == s for d in TEST)]
cols = ["Orijinal", "Gerçek (GT)"] + list(METHODS.keys())
fig, axes = plt.subplots(len(samples), len(cols), figsize=(2.3 * len(cols), 1.75 * len(samples)))
for r_, s in enumerate(samples):
    name, img, gt = next(d for d in TEST if d[0] == s)
    panels = [rgb(img), gt] + [preds[(m, s)] for m in METHODS]
    for c_, pnl in enumerate(panels):
        a = axes[r_, c_]
        a.imshow(pnl, cmap="gray")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        if r_ == 0:
            a.set_title(cols[c_].replace(" (Önerilen)", "\n(Önerilen)"), fontsize=8)
        if c_ >= 2:
            f1 = evaluate(pnl, gt)["f1"]
            a.text(5, 310, f"F1={f1:.2f}", color="yellow", fontsize=7,
                   bbox=dict(facecolor="black", alpha=0.6, pad=1, lw=0))
save(fig, "04_yontem_gorsel_karsilastirma.png")

# ---------------------------------------------------------------------------
# 2) Önerilen yöntemin adım adım çıktıları
# ---------------------------------------------------------------------------
name, img, gt = next(d for d in TEST if d[0] == "062")
mask, st = method_blackhat(img, P, return_steps=True)
steps = [(rgb(img), "1) Orijinal"), (st["gray"], "2) Gri seviye"),
         (st["clahe"], "3) CLAHE"), (st["smooth"], "4) Median + Bilateral"),
         (st["blackhat"], "5) Black-hat dönüşümü"), (st["strong"], "6) Güçlü çekirdekler"),
         (st["raw"], "7) Histerezis eşikleme"), (mask, "8) Morfoloji + bileşen filtresi"),
         (rgb(overlay(img, cv2.dilate(mask, np.ones((2, 2))))), "9) Sonuç (bindirme)")]
fig, axes = plt.subplots(3, 3, figsize=(11, 7.6))
for a, (im, t) in zip(axes.ravel(), steps):
    a.imshow(im, cmap="gray"); a.set_title(t, fontsize=10)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
save(fig, "02_onerilen_yontem_adimlar.png")

# Histogram: gri vs CLAHE
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
for a, (im, t, c) in zip(axes, [(st["gray"], "Gri seviye", COLORS[0]), (st["clahe"], "CLAHE sonrası", COLORS[1])]):
    a.hist(im.ravel(), bins=128, color=c)
    a.set_title(f"{t} histogramı"); a.set_xlabel("Piksel yoğunluğu"); a.set_ylabel("Piksel sayısı")
save(fig, "03_histogram_clahe.png")

# ---------------------------------------------------------------------------
# 3) Hasar oranı doğruluğu
# ---------------------------------------------------------------------------
dm = []
for name, img, gt in TEST:
    pr = measure_damage(preds[("Black-hat + Histerezis (Önerilen)", name)], P)
    gr = measure_damage(gt, P)
    dm.append({"Görüntü": name, "GT_izgara_%": gr.grid_damage_pct, "Tahmin_izgara_%": pr.grid_damage_pct,
               "GT_uzunluk_px": gr.crack_length_px, "Tahmin_uzunluk_px": pr.crack_length_px,
               "Tahmin_piksel_%": pr.damage_ratio_pct, "Tip": pr.crack_type, "Seviye": pr.severity,
               "GT_Tip": gr.crack_type, "GT_Seviye": gr.severity,
               "Ort_genislik_px": pr.mean_width_px, "Max_genislik_px": pr.max_width_px})
dmf = pd.DataFrame(dm)
dmf.to_csv(os.path.join(RES, "hasar_orani_sonuclari.csv"), index=False, float_format="%.3f")
mae = (dmf["GT_izgara_%"] - dmf["Tahmin_izgara_%"]).abs().mean()
r_corr = np.corrcoef(dmf["GT_izgara_%"], dmf["Tahmin_izgara_%"])[0, 1]
len_err = ((dmf["Tahmin_uzunluk_px"] - dmf["GT_uzunluk_px"]).abs() / dmf["GT_uzunluk_px"]).mean() * 100
len_r = np.corrcoef(dmf["GT_uzunluk_px"], dmf["Tahmin_uzunluk_px"])[0, 1]
with open(os.path.join(RES, "hasar_orani_ozet.txt"), "w") as f:
    f.write(f"Izgara hasar orani MAE (yuzde puan): {mae:.3f}\n")
    f.write(f"Izgara hasar orani Pearson r: {r_corr:.3f}\n")
    f.write(f"Catlak uzunlugu ort. bagil hata (%): {len_err:.2f}\n")
    f.write(f"Catlak uzunlugu Pearson r: {len_r:.3f}\n")
    f.write(f"Seviye uyumu (tahmin=GT) %: {(dmf['Seviye']==dmf['GT_Seviye']).mean()*100:.1f}\n")
    f.write(f"Tip uyumu (tahmin=GT) %: {(dmf['Tip']==dmf['GT_Tip']).mean()*100:.1f}\n")
    f.write("Seviye karisiklik matrisi (satir=GT, sutun=tahmin):\n" + pd.crosstab(dmf['GT_Seviye'], dmf['Seviye']).to_string() + "\n")
    f.write("Seviye dagilimi:\n" + dmf["Seviye"].value_counts().to_string() + "\n")
    f.write("Tip dagilimi:\n" + dmf["Tip"].value_counts().to_string() + "\n")
print(f"Hasar MAE={mae:.2f} r={r_corr:.3f}  uzunluk hata=%{len_err:.1f} r={len_r:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for a, (gx, py, t, u) in zip(axes, [("GT_izgara_%", "Tahmin_izgara_%", f"Izgara hasar oranı (r = {r_corr:.2f})", "%"),
                                    ("GT_uzunluk_px", "Tahmin_uzunluk_px", f"Çatlak uzunluğu (r = {len_r:.2f})", "px")]):
    a.scatter(dmf[gx], dmf[py], s=22, color=COLORS[0], edgecolor="white", linewidth=0.8)
    lim = max(dmf[gx].max(), dmf[py].max()) * 1.05
    a.plot([0, lim], [0, lim], color="#999", lw=1.2, ls="--", label="İdeal (y = x)")
    a.set_xlim(0, lim); a.set_ylim(0, lim)
    a.set_xlabel(f"Gerçek ({u})"); a.set_ylabel(f"Tahmin ({u})"); a.set_title(t)
    a.legend(frameon=False, fontsize=8)
save(fig, "07_hasar_orani_dogrulugu.png")

# Hasar raporu örnekleri: bindirme + ısı haritası
fig, axes = plt.subplots(3, 3, figsize=(12, 7.2))
for r_, s in enumerate(["049", "088", "110"]):
    name, img, gt = next(d for d in TEST if d[0] == s)
    mk = preds[("Black-hat + Histerezis (Önerilen)", s)]
    rep = measure_damage(mk, P)
    axes[r_, 0].imshow(rgb(img)); axes[r_, 1].imshow(rgb(overlay(img, cv2.dilate(mk, np.ones((2, 2))))))
    axes[r_, 2].imshow(rgb(damage_heatmap(img, mk, P.grid)))
    for a in axes[r_]:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    axes[r_, 0].set_ylabel(f"Görüntü {s}")
    axes[r_, 1].set_xlabel(f"Piksel hasar: %{rep.damage_ratio_pct:.2f}   Uzunluk: {rep.crack_length_px:.0f} px", fontsize=8)
    axes[r_, 2].set_xlabel(f"Izgara hasar: %{rep.grid_damage_pct:.1f}   Seviye: {rep.severity}   Tip: {rep.crack_type}", fontsize=8)
axes[0, 0].set_title("Orijinal"); axes[0, 1].set_title("Tespit edilen çatlaklar"); axes[0, 2].set_title("Hasar yoğunluk haritası")
save(fig, "06_hasar_raporu_ornekleri.png")

# ---------------------------------------------------------------------------
# 4) Ablasyon çalışması (önerilen yöntem)
# ---------------------------------------------------------------------------
def variant(img, clahe=True, denoise=True, hyst=True, post=True):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x = cv2.createCLAHE(P.clahe_clip, (P.clahe_tile, P.clahe_tile)).apply(gray) if clahe else gray
    if denoise:
        x = cv2.bilateralFilter(cv2.medianBlur(x, P.median_ksize), P.bilateral_d, P.bilateral_sigma, P.bilateral_sigma)
    bh = cv2.morphologyEx(x, cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P.blackhat_ksize,) * 2)).astype(np.float32)
    t = threshold_otsu(bh)
    th = apply_hysteresis_threshold(bh, t * P.hyst_low, t * P.hyst_high) if hyst else bh > t
    th = th.astype(np.uint8) * 255
    return postprocess(th, P) if post else th

abl = {"Tam model": {}, "CLAHE yok": {"clahe": False}, "Gürültü giderme yok": {"denoise": False},
       "Histerezis yerine tek Otsu eşiği": {"hyst": False}, "Son işleme (morfoloji+filtre) yok": {"post": False}}
ab_rows = []
for k, kw in abl.items():
    ms = [evaluate(variant(img, **kw), gt) for _, img, gt in TEST]
    ab_rows.append({"Yapılandırma": k, **{m: np.mean([x[m] for x in ms]) for m in ["precision", "recall", "f1", "iou"]}})
abdf = pd.DataFrame(ab_rows)
abdf.to_csv(os.path.join(RES, "ablasyon.csv"), index=False, float_format="%.4f")
print(abdf.round(3))

# ---------------------------------------------------------------------------
# 5) Dayanıklılık testi: gürültü ve gölge
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)

def add_noise(img, sigma):
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)

def add_shadow(img, strength):
    h, w = img.shape[:2]
    grad = np.tile(np.linspace(1.0, 1.0 - strength, w, dtype=np.float32), (h, 1))[..., None]
    return np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)

sub = TEST[::3]
rob = []
for kind, levels, fn in [("Gauss gürültüsü (σ)", [0, 10, 20, 30], add_noise),
                         ("Gölge gradyanı (güç)", [0, 0.3, 0.5, 0.7], add_shadow)]:
    for lv in levels:
        for mname, mfn in METHODS.items():
            f1 = np.mean([evaluate(mfn(fn(img, lv) if lv else img, P), gt)["f1"] for _, img, gt in sub])
            rob.append({"Bozulma": kind, "Seviye": lv, "Yöntem": mname, "F1": f1})
robdf = pd.DataFrame(rob)
robdf.to_csv(os.path.join(RES, "dayaniklilik.csv"), index=False, float_format="%.4f")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a, kind in zip(axes, robdf["Bozulma"].unique()):
    d = robdf[robdf["Bozulma"] == kind]
    for i, m in enumerate(METHODS):
        dd = d[d["Yöntem"] == m]
        a.plot(dd["Seviye"], dd["F1"], marker="o", ms=6, lw=2, color=COLORS[i], label=m)
    a.set_title(kind); a.set_xlabel("Bozulma seviyesi"); a.set_ylim(0, 1)
axes[0].set_ylabel("F1-skoru")
axes[1].legend(fontsize=8, frameon=False, loc="lower left")
save(fig, "08_dayaniklilik.png")

# Bozulma örnek görselleri
name, img, gt = next(d for d in TEST if d[0] == "062")
fig, axes = plt.subplots(2, 3, figsize=(11, 5))
for c_, (im, t) in enumerate([(img, "Orijinal"), (add_noise(img, 30), "Gauss gürültüsü σ=30"),
                              (add_shadow(img, 0.7), "Gölge gradyanı 0.7")]):
    axes[0, c_].imshow(rgb(im)); axes[0, c_].set_title(t)
    mk = method_blackhat(im, P)
    axes[1, c_].imshow(rgb(overlay(im, cv2.dilate(mk, np.ones((2, 2))))))
    axes[1, c_].set_title(f"Önerilen yöntem, F1={evaluate(mk, gt)['f1']:.2f}", fontsize=9)
for a in axes.ravel():
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
save(fig, "09_bozulma_ornekleri.png")

# Veri seti örnekleri
fig, axes = plt.subplots(2, 4, figsize=(12, 4.2))
for c_, s in enumerate(["003", "021", "057", "096"]):
    name, img, gt = next(d for d in DATA if d[0] == s)
    axes[0, c_].imshow(rgb(img)); axes[0, c_].set_title(f"Görüntü {s}", fontsize=9)
    axes[1, c_].imshow(gt, cmap="gray"); axes[1, c_].set_title("Etiket (GT)", fontsize=9)
for a in axes.ravel():
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
save(fig, "01_veri_seti_ornekleri.png")
print("Bitti. Figürler:", sorted(os.listdir(FIG)))
