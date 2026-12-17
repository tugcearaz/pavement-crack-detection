"""CrackForest (CFD) veri seti yükleyicisi."""
import glob, os
import cv2, numpy as np, scipy.io as sio

ROOT = os.path.join(os.path.dirname(__file__), "data")

def load_cfd(root=ROOT):
    """(isim, BGR görüntü, GT maske) üçlülerini döndürür."""
    out = []
    for gtf in sorted(glob.glob(os.path.join(root, "groundTruth", "*.mat"))):
        name = os.path.splitext(os.path.basename(gtf))[0]
        img = cv2.imread(os.path.join(root, "image", name + ".jpg"))
        seg = sio.loadmat(gtf)["groundTruth"][0, 0]["Segmentation"]
        out.append((name, img, ((seg == 2) * 255).astype(np.uint8)))
    return out
