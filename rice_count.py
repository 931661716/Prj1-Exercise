"""
Rice grain counter - one fixed pipeline for every input image.

Usage:   python rice_count.py <image_path>
Output:  prints the number of rice grains; saves intermediate images to
         output/<image_name>/ (for the report).

Pipeline (same parameters for all images, nothing is tuned by the user):
  1. Grayscale
  2. Median filter 5x5                  -> removes salt & pepper (impulse) noise
  3. Automatic FFT notch filter         -> removes periodic (sinusoidal) noise
  4. White top-hat, ellipse 41x41       -> removes uneven background (additive)
  5. Local gain normalisation           -> equalises contrast (multiplicative)
  6. Otsu threshold                     -> automatic binarisation
  7. Morphology: opening 3x3 + fill holes
  8. Label, drop specks, split touching grains (distance transform + watershed)
  9. Count
"""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

# ---------------------------- fixed parameters ----------------------------
MEDIAN_K = 5            # median kernel (px)
NOTCH_SCORE = 3.0       # spike = log|F| exceeds local median by > 3.0
NOTCH_MED_WIN = 15      # window of the local median in the spectrum
NOTCH_MIN_R = 5         # never touch the lowest frequencies (DC / illumination)
NOTCH_SIGMA = 3.0       # Gaussian notch radius (frequency bins)
NOTCH_ENERGY = 0.10     # spike must also hold >= 10% of the strongest non-DC peak
TOPHAT_K = 41           # > grain width (~15 px) so grains vanish in the opening
GAIN_K = 61             # window for the local max (must always contain a grain)
GAIN_SIGMA = 10         # light smoothing of the local max (avoid blocky edges)
GAIN_FLOOR = 8.0        # avoid amplifying pure-noise regions
OPEN_K = 3              # small opening to remove leftover specks
MIN_AREA_RATIO = 0.15   # objects smaller than 15% of median grain area = noise
SPLIT_RATIO = 1.5       # blobs > 1.5x median area are treated as touching grains
# --------------------------------------------------------------------------


def imread_unicode(path):
    """cv2.imread fails on non-ASCII paths on Windows -> decode from bytes."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return img


def imwrite_unicode(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)


def to_u8(x):
    x = x.astype(np.float64)
    x = (x - x.min()) / (x.max() - x.min() + 1e-9) * 255
    return x.astype(np.uint8)


def fft_notch(gray):
    """Detect isolated spikes in the magnitude spectrum and suppress them.
    Periodic noise = a few very sharp peaks; normal image content = a smooth
    spectrum. If no spike is found, the image is returned unchanged."""
    g = gray.astype(np.float64)
    F = np.fft.fftshift(np.fft.fft2(g))
    logmag = np.log1p(np.abs(F))
    local_med = ndi.median_filter(logmag, NOTCH_MED_WIN)
    h, w = g.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - h // 2, xx - w // 2)
    mag = np.abs(F)
    strong = mag > NOTCH_ENERGY * mag[r > NOTCH_MIN_R].max()
    spikes = ((logmag - local_med) > NOTCH_SCORE) & (r > NOTCH_MIN_R) & strong

    n, _, _, centers = cv2.connectedComponentsWithStats(spikes.astype(np.uint8))
    H = np.ones_like(g)
    for cx, cy in centers[1:]:
        H *= 1 - np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * NOTCH_SIGMA ** 2))
    out = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))
    spectrum_vis = to_u8(logmag)
    filtered_vis = to_u8(np.log1p(np.abs(F * H)))
    return np.clip(out, 0, 255).astype(np.uint8), n - 1, spectrum_vis, filtered_vis


def count_rice(path, save_dir=None):
    steps = {}
    img = imread_unicode(path)

    # 1. grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    steps["1_gray"] = gray

    # 2. median filter (impulse noise)
    med = cv2.medianBlur(gray, MEDIAN_K)
    steps["2_median"] = med

    # 3. periodic noise removal in frequency domain
    den, n_spikes, spec, spec_f = fft_notch(med)
    steps["3a_spectrum"] = spec
    steps["3b_spectrum_notched"] = spec_f
    steps["3c_notch"] = den

    # 4. white top-hat: image - opening -> flat (zero) background
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TOPHAT_K, TOPHAT_K))
    background = cv2.morphologyEx(den, cv2.MORPH_OPEN, se)
    tophat = cv2.subtract(den, background)
    steps["4a_background"] = background
    steps["4b_tophat"] = to_u8(tophat)

    # 5. local gain normalisation: divide by smoothed local maximum
    th = tophat.astype(np.float64)
    local_max = cv2.dilate(th, np.ones((GAIN_K, GAIN_K), np.uint8))
    local_max = cv2.GaussianBlur(local_max, (0, 0), GAIN_SIGMA)
    norm = th / np.maximum(local_max, GAIN_FLOOR)
    norm_u8 = np.clip(norm * 255, 0, 255).astype(np.uint8)
    steps["5_normalised"] = norm_u8

    # 6. Otsu threshold
    otsu_t, binary = cv2.threshold(norm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    steps["6_otsu"] = binary

    # 7. morphology: opening removes specks, then fill holes inside grains
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_K, OPEN_K))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    filled = ndi.binary_fill_holes(opened > 0).astype(np.uint8) * 255
    steps["7_morph"] = filled

    # 8a. label + remove tiny objects (relative to typical grain size)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    median_area = np.median(areas) if len(areas) else 0
    keep = np.zeros(n, bool)
    keep[1:] = areas >= MIN_AREA_RATIO * median_area
    clean = keep[labels].astype(np.uint8) * 255
    steps["8a_clean"] = clean

    # 8b. split touching grains with distance transform + watershed
    #     (only inside blobs that are clearly bigger than a single grain)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    median_area = np.median(areas) if len(areas) else 0
    final_labels = np.zeros_like(labels)
    next_id = 1
    n_split = 0
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        mask = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        if a > SPLIT_RATIO * median_area:
            mask_p = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, 0)
            dist = cv2.distanceTransform(mask_p, cv2.DIST_L2, 5)
            # markers = cores of grains (strong distance peaks)
            _, core = cv2.threshold(dist, 0.6 * dist.max(), 1, cv2.THRESH_BINARY)
            nm, markers = cv2.connectedComponents(core.astype(np.uint8))
            if nm - 1 >= 2:
                markers = markers + 1
                markers[(mask_p == 1) & (core == 0)] = 0
                ws = cv2.watershed(cv2.cvtColor(mask_p * 255, cv2.COLOR_GRAY2BGR),
                                   markers.astype(np.int32))
                ws = ws[1:-1, 1:-1]
                for m in range(2, nm + 1):
                    sub = (ws == m) & (mask == 1)
                    if sub.any():
                        final_labels[y:y + h, x:x + w][sub] = next_id
                        next_id += 1
                n_split += 1
                continue
        final_labels[y:y + h, x:x + w][mask == 1] = next_id
        next_id += 1
    count = next_id - 1

    # visualisation of the result
    vis = img.copy()
    rng = np.random.default_rng(0)
    colors = rng.integers(60, 255, (count + 1, 3))
    overlay = vis.copy()
    for lid in range(1, count + 1):
        overlay[final_labels == lid] = colors[lid]
    vis = cv2.addWeighted(vis, 0.45, overlay, 0.55, 0)
    for lid in range(1, count + 1):
        ys, xs = np.nonzero(final_labels == lid)
        cv2.putText(vis, str(lid), (int(xs.mean()) - 6, int(ys.mean()) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, f"Count: {count}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2, cv2.LINE_AA)
    steps["9_result"] = vis

    info = dict(count=count, fft_spikes=n_spikes, otsu=otsu_t,
                median_area=float(median_area), blobs_split=n_split)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for name, im in steps.items():
            imwrite_unicode(os.path.join(save_dir, name + ".png"), im)
    return count, info


def main():
    if len(sys.argv) != 2:
        print("Usage: python rice_count.py <image_path>")
        sys.exit(1)
    path = sys.argv[1]
    stem = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", stem)
    try:
        count, info = count_rice(path, out_dir)
    except OSError as e:  # missing file, or not a readable image
        sys.exit(f"Error: {e}")
    print(f"{os.path.basename(path)}: {count} rice grains")
    print(f"  details: {info}")
    print(f"  intermediate images saved to: {out_dir}")


if __name__ == "__main__":
    main()
