"""
Generate the report figures from the pipeline in rice_count.py.
Run once after rice_count.py:  python make_figures.py
Figures are written to figures/.
"""
import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rice_count as rc

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "output")
os.makedirs(FIG, exist_ok=True)

IMAGES = {
    "1_wIXlvBeAFtNVgJd49VObgQ": "Ảnh gốc",
    "1_wIXlvBeAFtNVgJd49VObgQ.png_Salt_Pepper_Noise1": "Ảnh S&P",
    "1_wIXlvBeAFtNVgJd49VObgQ_sinus": "Ảnh sinus",
    "1_zd6ypc20QAIFMzrbCmJRMg": "Ảnh tối",
}
SHORT = {"Ảnh gốc": "goc", "Ảnh S&P": "sp", "Ảnh sinus": "sinus", "Ảnh tối": "toi"}


def load(path, color=False):
    return cv2.imdecode(np.fromfile(path, np.uint8),
                        cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)


def show(ax, im, title):
    if im.ndim == 3:
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save(fig, name):
    fig.tight_layout(h_pad=2.0)
    fig.savefig(os.path.join(FIG, name), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# run the pipeline on every image so output/ is up to date
paths = {}
for f in sorted(glob.glob(os.path.join(HERE, "Proj1.2", "*.png"))):
    stem = os.path.splitext(os.path.basename(f))[0]
    paths[stem] = f
    rc.count_rice(f, os.path.join(OUT, stem))

# Hình 1 - input images
fig, axs = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, (stem, label) in zip(axs, IMAGES.items()):
    show(ax, load(paths[stem], True), label)
save(fig, "hinh1_anh_dau_vao.png")

# Hình 2..5 - intermediate steps per image
steps = [("1_gray", "1. Ảnh xám"), ("2_median", "2. Trung vị 5×5"),
         ("3c_notch", "3. Notch FFT"), ("4b_tophat", "4. Top-hat 41×41"),
         ("5_normalised", "5. Chuẩn hoá độ lợi"), ("6_otsu", "6. Otsu"),
         ("8a_clean", "7–8. Hình thái học + lọc"), ("9_result", "9. Kết quả")]
for stem, label in IMAGES.items():
    fig, axs = plt.subplots(2, 4, figsize=(14, 7.4))
    for ax, (fn, title) in zip(axs.ravel(), steps):
        show(ax, load(os.path.join(OUT, stem, fn + ".png"), fn == "9_result"), title)
    fig.suptitle(f"Các bước trung gian – {label}", fontsize=13)
    save(fig, f"cac_buoc_{SHORT[label]}.png")

# FFT figure - sinus image
s = "1_wIXlvBeAFtNVgJd49VObgQ_sinus"
fig, axs = plt.subplots(1, 4, figsize=(14, 3.8))
show(axs[0], load(os.path.join(OUT, s, "2_median.png")), "Trước lọc (sau trung vị)")
show(axs[1], load(os.path.join(OUT, s, "3a_spectrum.png")), "Phổ log|F|: đỉnh tại (±8, 0)")
show(axs[2], load(os.path.join(OUT, s, "3b_spectrum_notched.png")), "Phổ sau notch")
show(axs[3], load(os.path.join(OUT, s, "3c_notch.png")), "Sau lọc notch")
for ax in axs[1:3]:  # zoom into the centre so the spikes are visible
    ax.set_xlim(230 - 40, 230 + 40)
    ax.set_ylim(230 + 40, 230 - 40)
save(fig, "fft_notch_sinus.png")

# Without notch vs with notch - Otsu result on the sinus image
orig_notch = rc.fft_notch
rc.fft_notch = lambda g: (g, 0, g, g)
c_off, _ = rc.count_rice(paths[s], os.path.join(OUT, "_ablation_no_notch"))
rc.fft_notch = orig_notch
fig, axs = plt.subplots(1, 2, figsize=(8, 4.2))
show(axs[0], load(os.path.join(OUT, "_ablation_no_notch", "6_otsu.png")), f"Không notch: {c_off} hạt")
show(axs[1], load(os.path.join(OUT, s, "6_otsu.png")), "Có notch: 98 hạt")
save(fig, "sinus_co_va_khong_notch.png")

# Final results 2x2
fig, axs = plt.subplots(2, 2, figsize=(9, 9.4))
for ax, (stem, label) in zip(axs.ravel(), IMAGES.items()):
    show(ax, load(os.path.join(OUT, stem, "9_result.png"), True), label)
save(fig, "ket_qua_4_anh.png")

# Dark image - missed grains circled (compared with the clean image's mask).
# A grain counts as missed when the final mask covers (almost) none of it.
clean = load(os.path.join(OUT, "1_wIXlvBeAFtNVgJd49VObgQ", "8a_clean.png")) > 0
dark = load(os.path.join(OUT, "1_zd6ypc20QAIFMzrbCmJRMg", "8a_clean.png")) > 0
n, lab, st, cen = cv2.connectedComponentsWithStats(clean.astype(np.uint8))
dark_raw = load(paths["1_zd6ypc20QAIFMzrbCmJRMg"])
stretched = cv2.cvtColor(np.clip(dark_raw.astype(int) * 40, 0, 255).astype(np.uint8),
                         cv2.COLOR_GRAY2BGR)
result = load(os.path.join(OUT, "1_zd6ypc20QAIFMzrbCmJRMg", "9_result.png"), True)
missed = [i for i in range(1, n) if dark[lab == i].mean() < 0.05]
for i in missed:
    for im in (stretched, result):
        cv2.circle(im, tuple(int(v) for v in cen[i]), 24, (0, 0, 255), 2)
print("missed grains:", [tuple(int(v) for v in cen[i]) for i in missed])
fig, axs = plt.subplots(1, 2, figsize=(12, 3.4))
show(axs[0], stretched[:190], f"Ảnh tối, độ sáng ×40 (vòng đỏ: {len(missed)} hạt bị thiếu)")
show(axs[1], result[:190], "Kết quả trên cùng vùng")
save(fig, "anh_toi_hat_thieu.png")
