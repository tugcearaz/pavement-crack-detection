"""
Tek görüntü / klasör için çatlak tespiti ve hasar raporu.

Kullanım:
    python detect.py yol.jpg
    python detect.py klasor/ --method sato --mm-per-px 0.5 --out cikti/

Her görüntü için:  <isim>_maske.png, <isim>_bindirme.png, <isim>_isi.png,
<isim>_panel.png ve tüm görüntülerin özetini içeren rapor.csv / rapor.json üretir.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from crack_detector import (Params, measure_damage, overlay, damage_heatmap,
                            method_adaptive, method_blackhat, method_canny,
                            method_otsu, method_sato)

METHOD_MAP = {"blackhat": method_blackhat, "sato": method_sato,
              "adaptive": method_adaptive, "canny": method_canny, "otsu": method_otsu}


def put_text(img, lines):
    """Bilgi satırlarını yarı saydam koyu bir kutu üzerine yazar."""
    out = img.copy()
    h = 22 * len(lines) + 10
    w = max(cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for ln in lines) + 16
    box = out[0:h, 0:w].copy()
    cv2.rectangle(box, (0, 0), (w, h), (0, 0, 0), -1)
    out[0:h, 0:w] = cv2.addWeighted(out[0:h, 0:w], 0.35, box, 0.65, 0)
    for i, ln in enumerate(lines):
        cv2.putText(out, ln, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def tr2ascii(s):
    return s.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))


def main():
    ap = argparse.ArgumentParser(description="Yol yüzeyi çatlak tespiti ve hasar oranı")
    ap.add_argument("input", help="Görüntü dosyası veya klasör")
    ap.add_argument("--method", default="blackhat", choices=METHOD_MAP)
    ap.add_argument("--out", default="cikti")
    ap.add_argument("--mm-per-px", type=float, default=None,
                    help="Ölçek (mm/piksel). Verilirse uzunluk/genişlik mm olarak da raporlanır")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.input, "*.*"))) if os.path.isdir(args.input) else [args.input]
    files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif"))]
    os.makedirs(args.out, exist_ok=True)
    p = Params()
    fn = METHOD_MAP[args.method]
    reports = []
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print("Okunamadı:", f)
            continue
        name = os.path.splitext(os.path.basename(f))[0]
        mask = fn(img, p)
        rep = measure_damage(mask, p, args.mm_per_px)
        ov = overlay(img, cv2.dilate(mask, np.ones((2, 2), np.uint8)))
        heat = damage_heatmap(img, mask, p.grid)
        info = [f"Hasar orani (piksel): %{rep.damage_ratio_pct:.2f}",
                f"Hasar orani (izgara): %{rep.grid_damage_pct:.1f}",
                f"Uzunluk: {rep.crack_length_px:.0f} px  Ort. genislik: {rep.mean_width_px:.1f} px",
                f"Tip: {tr2ascii(rep.crack_type)}  Seviye: {tr2ascii(rep.severity)}"]
        panel = np.hstack([img, put_text(ov, info), heat])
        cv2.imwrite(os.path.join(args.out, f"{name}_maske.png"), mask)
        cv2.imwrite(os.path.join(args.out, f"{name}_bindirme.png"), ov)
        cv2.imwrite(os.path.join(args.out, f"{name}_isi.png"), heat)
        cv2.imwrite(os.path.join(args.out, f"{name}_panel.png"), panel)
        d = {"goruntu": os.path.basename(f), **rep.as_dict()}
        reports.append(d)
        print(f"{name}: hasar %{rep.damage_ratio_pct:.2f} | ızgara %{rep.grid_damage_pct:.1f} | "
              f"{rep.crack_type} | {rep.severity}")

    with open(os.path.join(args.out, "rapor.json"), "w", encoding="utf-8") as fh:
        json.dump(reports, fh, ensure_ascii=False, indent=2)
    if reports:
        import csv
        with open(os.path.join(args.out, "rapor.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(reports[0].keys()))
            w.writeheader()
            w.writerows(reports)
    print(f"{len(reports)} görüntü işlendi -> {args.out}/")


if __name__ == "__main__":
    main()
