"""Hand-crafted leaf-image features for Task B (no deep learning).

Pipeline per image:
  1. resize (longest side 256 px)
  2. leaf segmentation: Otsu threshold on saturation, largest
     connected component, filled to its convex hull so lesions are kept;
     then lightness normalization (Lab L percentile stretch, hue preserved)
  3. features inside the leaf mask:
       - HSV color histograms (16 H + 8 S + 8 V) and Lab mean/std     (38)
       - GLCM texture: 6 properties x 2 distances, angle-averaged      (12)
       - uniform LBP histograms, (P=8,R=1) and (P=16,R=2)              (28)
       - lesion statistics: fraction of non-green leaf pixels, number
         and mean size of lesion blobs, lesion H/S/V means, leaf area  (7)
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

MAX_SIDE = 256
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {path}")
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def normalize_lightness(rgb):
    """Lighting normalization that keeps hue: stretch the Lab L channel to its
    2nd-98th percentiles. (Gray-world white balance was tried first but shifts
    leaf-dominated images towards purple, corrupting the hue features.)"""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lo, hi = np.percentile(lab[..., 0], [2, 98])
    lab[..., 0] = np.clip((lab[..., 0] - lo) * 255.0 / max(hi - lo, 1.0), 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def segment_leaf(rgb):
    """Binary leaf mask (bool). Falls back to the whole image if segmentation fails."""
    # Saturation separates leaf tissue (green *and* brown/yellow lesions) from
    # neutral backgrounds; computed on the original colors.
    sat = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1], (5, 5), 0)
    _, m = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    lab, n = ndi.label(m > 0)
    if n == 0:
        return np.ones(m.shape, bool)
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
    comp = (lab == (np.argmax(sizes) + 1)).astype(np.uint8)
    # convex hull of the leaf region recovers pale, low-saturation lesions that
    # Otsu on saturation misses at the leaf margin
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(cnts))
    mask = np.zeros_like(comp)
    cv2.fillPoly(mask, [hull], 1)
    mask = mask.astype(bool)
    if mask.mean() < 0.05:  # implausibly small leaf -> use full frame
        return np.ones(m.shape, bool)
    return mask


def color_features(rgb, mask):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[mask].astype(np.float32)
    hh = np.histogram(hsv[:, 0], bins=16, range=(0, 180))[0]
    hs = np.histogram(hsv[:, 1], bins=8, range=(0, 256))[0]
    hv = np.histogram(hsv[:, 2], bins=8, range=(0, 256))[0]
    hist = np.concatenate([hh, hs, hv]).astype(np.float32) / max(mask.sum(), 1)
    return np.concatenate([hist, lab.mean(0), lab.std(0)])


def texture_features(rgb, mask):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(mask)
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    cmask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    q = (crop // 8).astype(np.uint8)  # 32 gray levels
    q = np.where(cmask, q, 0)
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=False).astype(np.float64)
    glcm[0, :, :, :] = 0  # drop pairs involving background level 0
    glcm[:, 0, :, :] = 0
    glcm /= glcm.sum(axis=(0, 1), keepdims=True) + 1e-12
    g = np.concatenate([graycoprops(glcm, p).mean(1) for p in GLCM_PROPS])
    lbps = []
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(crop, P, R, method="uniform")[cmask]
        h = np.histogram(lbp, bins=P + 2, range=(0, P + 2))[0].astype(np.float32)
        lbps.append(h / max(h.sum(), 1))
    return np.concatenate([g] + lbps)


def lesion_features(rgb, mask):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 30) & (h <= 90) & (s > 40)
    lesion = mask & ~green
    frac = lesion.sum() / max(mask.sum(), 1)
    lab, n = ndi.label(cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_OPEN,
                                        np.ones((3, 3), np.uint8)))
    mean_size = (lab > 0).sum() / n / max(mask.sum(), 1) if n else 0.0
    if lesion.any():
        lh, ls, lv = h[lesion].mean() / 180, s[lesion].mean() / 255, v[lesion].mean() / 255
    else:
        lh = ls = lv = 0.0
    return np.array([frac, np.log1p(n), mean_size, lh, ls, lv, mask.mean()], np.float32)


def feature_names():
    names = [f"hue_{i}" for i in range(16)] + [f"sat_{i}" for i in range(8)] + \
            [f"val_{i}" for i in range(8)] + ["L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std"]
    names += [f"glcm_{p}_d{d}" for p in GLCM_PROPS for d in (1, 3)]
    names += [f"lbp8_{i}" for i in range(10)] + [f"lbp16_{i}" for i in range(18)]
    names += ["lesion_frac", "lesion_count_log", "lesion_mean_size", "lesion_h", "lesion_s",
              "lesion_v", "leaf_area_frac"]
    return names


def extract(path):
    raw = load(path)
    mask = segment_leaf(raw)
    rgb = normalize_lightness(raw)
    return np.concatenate([color_features(rgb, mask), texture_features(rgb, mask),
                           lesion_features(rgb, mask)]).astype(np.float32)
