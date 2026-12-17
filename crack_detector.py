"""
Görüntü İşleme Yöntemleriyle Yol Yüzeylerindeki Çatlakların Tespiti
ve Hasar Oranının Hesaplanması

Çekirdek kütüphane: ön işleme, beş farklı çatlak tespit yöntemi,
morfolojik son işleme, hasar ölçümü ve başarım metrikleri.

Bağımlılıklar: opencv-python, numpy, scikit-image, scipy
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize
from skimage.filters import apply_hysteresis_threshold, threshold_otsu, sato

# ---------------------------------------------------------------------------
# Parametreler
# ---------------------------------------------------------------------------


@dataclass
class Params:
    clahe_clip: float = 2.0          # CLAHE kontrast sınırı
    clahe_tile: int = 8              # CLAHE bölge (tile) sayısı
    median_ksize: int = 5            # Median blur çekirdek boyutu
    bilateral_d: int = 9             # Bilateral filtre komşuluk çapı
    bilateral_sigma: float = 50.0    # Bilateral filtre sigma (renk/uzay)
    blackhat_ksize: int = 11         # Black-hat yapısal eleman boyutu
    hyst_low: float = 1.3            # Histerezis alt eşik  = Otsu * hyst_low
    hyst_high: float = 3.0           # Histerezis üst eşik  = Otsu * hyst_high
    sato_low: float = 1.5            # Sato yanıtı için histerezis katsayıları
    sato_high: float = 3.0
    adaptive_block: int = 31         # Adaptif eşikleme blok boyutu
    adaptive_C: int = 6              # Adaptif eşikleme sabiti
    canny_low: int = 30              # Canny alt eşik
    canny_high: int = 90             # Canny üst eşik
    min_area: int = 60               # Bileşen için minimum alan (piksel)
    min_length: float = 35.0         # Bileşen için minimum ana eksen uzunluğu
    min_elongation: float = 3.0      # Uzunluk / genişlik oranı alt sınırı
    grid: int = 32                   # Izgara bazlı hasar için hücre boyutu (px)


# ---------------------------------------------------------------------------
# 1) Ön işleme
# ---------------------------------------------------------------------------


def preprocess(img_bgr: np.ndarray, p: Params) -> dict:
    """Gri seviye -> CLAHE -> gürültü giderme. Ara adımları döndürür."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    clahe = cv2.createCLAHE(clipLimit=p.clahe_clip,
                            tileGridSize=(p.clahe_tile, p.clahe_tile))
    enhanced = clahe.apply(gray)
    median = cv2.medianBlur(enhanced, p.median_ksize)
    smooth = cv2.bilateralFilter(median, p.bilateral_d,
                                 p.bilateral_sigma, p.bilateral_sigma)
    return {"gray": gray, "clahe": enhanced, "median": median, "smooth": smooth}


# ---------------------------------------------------------------------------
# 2) Son işleme: morfoloji + bileşen filtreleme
# ---------------------------------------------------------------------------


def filter_components(mask: np.ndarray, p: Params) -> np.ndarray:
    """Küçük ve yuvarlak (çatlağa benzemeyen) bileşenleri eler.

    Çatlaklar ince ve uzun yapılardır; asfalt dokusundaki taş/çukur
    gürültüsü ise küçük ve kompakttır. Her bağlı bileşen için alan,
    ana eksen uzunluğu ve uzama oranı hesaplanır.
    """
    lab = label(mask > 0, connectivity=2)
    out = np.zeros(mask.shape, np.uint8)
    for r in regionprops(lab):
        if r.area < p.min_area:
            continue
        major = r.axis_major_length
        minor = max(r.axis_minor_length, 1.0)
        if major < p.min_length:
            continue
        if major / minor < p.min_elongation and r.area < 8 * p.min_area:
            # Kompakt bileşen: büyük ağ (timsah) çatlakları hariç ele
            continue
        out[lab == r.label] = 255
    return out


def postprocess(mask: np.ndarray, p: Params) -> np.ndarray:
    """Açma (gürültü) + kapama (kopuk çatlakları birleştirme) + filtreleme."""
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return filter_components(closed, p)


# ---------------------------------------------------------------------------
# 3) Çatlak tespit yöntemleri
# ---------------------------------------------------------------------------


def method_otsu(img_bgr, p: Params, return_steps=False):
    """Y1: Global Otsu eşikleme (çatlaklar koyu olduğundan ters ikili)."""
    pre = preprocess(img_bgr, p)
    _, th = cv2.threshold(pre["smooth"], 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = postprocess(th, p)
    return (mask, {**pre, "raw": th}) if return_steps else mask


def method_adaptive(img_bgr, p: Params, return_steps=False):
    """Y2: Adaptif Gauss eşikleme (yerel aydınlatma farklarına dayanıklı)."""
    pre = preprocess(img_bgr, p)
    th = cv2.adaptiveThreshold(pre["smooth"], 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, p.adaptive_block, p.adaptive_C)
    mask = postprocess(th, p)
    return (mask, {**pre, "raw": th}) if return_steps else mask


def method_canny(img_bgr, p: Params, return_steps=False):
    """Y3: Canny kenar algılama + kapama ile kenar çiftlerini doldurma."""
    pre = preprocess(img_bgr, p)
    edges = cv2.Canny(pre["smooth"], p.canny_low, p.canny_high)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    filled = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
    mask = filter_components(filled, p)
    return (mask, {**pre, "raw": edges}) if return_steps else mask


def method_sato(img_bgr, p: Params, return_steps=False):
    """Y4: Hessian tabanlı sırt (ridge) filtresi - Sato.

    Hessian matrisinin özdeğerleri ile çizgisel (tüp benzeri) koyu
    yapıları birden çok ölçekte (sigma = 1, 2, 3) vurgular.
    """
    pre = preprocess(img_bgr, p)
    resp = sato(pre["median"].astype(np.float32) / 255.0,
                sigmas=[1, 2, 3], black_ridges=True)
    t = threshold_otsu(resp)
    th = apply_hysteresis_threshold(resp, t * p.sato_low, t * p.sato_high)
    th = th.astype(np.uint8) * 255
    mask = postprocess(th, p)
    vis = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return (mask, {**pre, "sato": vis, "raw": th}) if return_steps else mask


def method_blackhat(img_bgr, p: Params, return_steps=False):
    """Y5 (Önerilen): Black-hat dönüşümü + histerezis eşikleme + bileşen analizi.

    Black-hat = Kapama(I) - I. Yapısal elemandan dar olan koyu yapıları
    (çatlakları) parlak olarak öne çıkarır, düzensiz aydınlatmayı bastırır.
    Histerezis eşikleme (Canny'deki çift eşik mantığı): güçlü pikseller
    çekirdek olur, zayıf pikseller yalnızca güçlü bir piksele bağlıysa
    çatlağa eklenir. Böylece çatlağın sürekliliği korunurken izole doku
    gürültüsü elenir.
    """
    pre = preprocess(img_bgr, p)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                   (p.blackhat_ksize, p.blackhat_ksize))
    bh = cv2.morphologyEx(pre["smooth"], cv2.MORPH_BLACKHAT, se).astype(np.float32)
    t = threshold_otsu(bh)
    th = apply_hysteresis_threshold(bh, t * p.hyst_low, t * p.hyst_high)
    th = th.astype(np.uint8) * 255
    mask = postprocess(th, p)
    vis = cv2.normalize(bh, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    strong = ((bh > t * p.hyst_high) * 255).astype(np.uint8)
    return (mask, {**pre, "blackhat": vis, "strong": strong, "raw": th}) if return_steps else mask


METHODS = {
    "Otsu Eşikleme": method_otsu,
    "Adaptif Eşikleme": method_adaptive,
    "Canny Kenar": method_canny,
    "Sato Sırt Filtresi": method_sato,
    "Black-hat + Histerezis (Önerilen)": method_blackhat,
}


# ---------------------------------------------------------------------------
# 4) Hasar ölçümü
# ---------------------------------------------------------------------------


@dataclass
class DamageReport:
    crack_pixels: int
    total_pixels: int
    damage_ratio_pct: float        # Piksel bazlı hasar oranı (%)
    grid_damage_pct: float         # Izgara (alan) bazlı hasar oranı (%)
    crack_length_px: float         # İskelet uzunluğu
    mean_width_px: float           # Ortalama genişlik = alan / uzunluk
    max_width_px: float            # 2 * max(mesafe dönüşümü) iskelet üzerinde
    n_cracks: int                  # Çatlak (bileşen) sayısı
    crack_type: str
    severity: str
    length_mm: float | None = None
    mean_width_mm: float | None = None

    def as_dict(self):
        return asdict(self)


def classify_type(mask: np.ndarray, skel: np.ndarray) -> str:
    """Basit çatlak tipi sınıflandırması.

    - Ağ / timsah sırtı: çatlaklar kapalı çokgenler oluşturur; maskede
      kapalı delik (iç kontur) sayısı ile anlaşılır.
    - Diğerleri: iskelet piksellerinin temel bileşen analizi (PCA) ile
      baskın yön bulunur.
    """
    if skel.sum() == 0:
        return "Çatlak yok"
    m = (mask > 0).astype(np.uint8)
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hier is not None:
        for c, h in zip(cnts, hier[0]):
            if h[3] != -1 and cv2.contourArea(c) > 400:   # yeterince büyük iç kontur
                holes += 1
    if holes >= 2:
        return "Ağ / Timsah sırtı"
    ys, xs = np.nonzero(skel)
    cov = np.cov(np.vstack([xs, ys]).astype(np.float64))
    evals, evecs = np.linalg.eigh(cov)
    v = evecs[:, -1]
    angle = abs(np.degrees(np.arctan2(v[1], v[0])))
    angle = min(angle, 180 - angle)
    anisotropy = 1 - evals[0] / max(evals[-1], 1e-9)
    if anisotropy < 0.6:
        return "Çok yönlü"
    if angle < 30:
        return "Yatay (enine)"
    if angle > 60:
        return "Dikey (boyuna)"
    return "Çapraz"


def classify_severity(grid_pct: float, crack_type: str) -> str:
    """Hasar seviyesi: ızgara bazlı alan yoğunluğu + çatlak tipi.

    Kaplama yönetim sistemlerindeki (ör. PCI) "yoğunluk" kavramına benzer
    şekilde, çatlaktan etkilenen yüzey alanının oranı kullanılır. Ağ/timsah
    sırtı çatlakları yapısal bozulmayı gösterdiğinden doğrudan ağır sayılır.
    """
    if grid_pct == 0:
        return "Hasarsız"
    if crack_type.startswith("Ağ") or grid_pct >= 30:
        return "Ağır"
    if grid_pct >= 15:
        return "Orta"
    return "Hafif"


def measure_damage(mask: np.ndarray, p: Params, mm_per_px: float | None = None) -> DamageReport:
    m = (mask > 0)
    total = m.size
    crack_px = int(m.sum())
    skel = skeletonize(m)
    length = float(skel.sum())
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    max_w = float(2 * dist[skel].max()) if length > 0 else 0.0
    mean_w = crack_px / length if length > 0 else 0.0

    g = p.grid
    h, w = m.shape
    cells = damaged = 0
    for y in range(0, h, g):
        for x in range(0, w, g):
            cells += 1
            damaged += bool(skel[y:y + g, x:x + g].any())
    ratio = 100.0 * crack_px / total
    grid_pct = 100.0 * damaged / cells
    ctype = classify_type(m, skel)
    rep = DamageReport(
        crack_pixels=crack_px, total_pixels=total,
        damage_ratio_pct=round(ratio, 3),
        grid_damage_pct=round(grid_pct, 2),
        crack_length_px=length, mean_width_px=round(mean_w, 2),
        max_width_px=round(max_w, 2),
        n_cracks=int(label(m, connectivity=2).max()),
        crack_type=ctype,
        severity=classify_severity(grid_pct, ctype),
    )
    if mm_per_px:
        rep.length_mm = round(length * mm_per_px, 1)
        rep.mean_width_mm = round(mean_w * mm_per_px, 2)
    return rep


# ---------------------------------------------------------------------------
# 5) Başarım metrikleri
# ---------------------------------------------------------------------------


def evaluate(pred: np.ndarray, gt: np.ndarray, tol: int = 2) -> dict:
    """Kesinlik, duyarlılık, F1 ve IoU.

    Çatlak etiketleri 1-2 piksel inceliğinde olduğundan literatürde
    (CrackForest, Shi vd. 2016) tolerans tabanlı eşleştirme kullanılır:
    tahmin pikseli, GT'ye `tol` piksel mesafedeyse doğru kabul edilir.
    """
    pred = pred > 0
    gt = gt > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
    pr_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    tp_p = (pred & gt_d).sum()
    tp_r = (gt & pr_d).sum()
    precision = tp_p / pred.sum() if pred.sum() else 0.0
    recall = tp_r / gt.sum() if gt.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    inter = (pred & gt).sum()
    union = (pred | gt).sum()
    iou = inter / union if union else 0.0
    return {"precision": float(precision), "recall": float(recall),
            "f1": float(f1), "iou": float(iou)}


# ---------------------------------------------------------------------------
# 6) Görselleştirme
# ---------------------------------------------------------------------------


def overlay(img_bgr: np.ndarray, mask: np.ndarray, color=(0, 0, 255), alpha=0.6):
    out = img_bgr.copy()
    m = mask > 0
    out[m] = (alpha * np.array(color) + (1 - alpha) * out[m]).astype(np.uint8)
    return out


def damage_heatmap(img_bgr: np.ndarray, mask: np.ndarray, grid: int = 32):
    """Her ızgara hücresindeki çatlak yoğunluğunu renkli ısı haritası olarak çizer."""
    h, w = mask.shape
    dens = np.zeros((h, w), np.float32)
    for y in range(0, h, grid):
        for x in range(0, w, grid):
            dens[y:y + grid, x:x + grid] = (mask[y:y + grid, x:x + grid] > 0).mean()
    norm = np.clip(dens / max(dens.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    out = cv2.addWeighted(img_bgr, 0.55, heat, 0.45, 0)
    out[dens == 0] = img_bgr[dens == 0]
    for y in range(0, h, grid):
        cv2.line(out, (0, y), (w, y), (255, 255, 255), 1)
    for x in range(0, w, grid):
        cv2.line(out, (x, 0), (x, h), (255, 255, 255), 1)
    return out
