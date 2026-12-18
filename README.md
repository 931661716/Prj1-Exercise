# Rice Grain Counting with OpenCV

Counts the rice grains in an image using classical image processing. One fixed pipeline, with the same parameters for every image, handles uneven lighting, salt-and-pepper noise, periodic stripes and very low contrast.

Computer Vision course exercise (Project 1.2).

![Final results on the four input images](figures/ket_qua_4_anh.png)

## Results

All four images show the same scene, which has 98 grains. Grains cut off by the image border are counted, except slivers smaller than 15% of a typical grain.

| Image in `Proj1.2/` | Problem | Counted | Expected |
| --- | --- | --- | --- |
| `1_wIXlvBeAFtNVgJd49VObgQ.png` | Uneven lighting | 98 | 98 |
| `1_wIXlvBeAFtNVgJd49VObgQ.png_Salt_Pepper_Noise1.png` | Salt-and-pepper noise | 98 | 98 |
| `1_wIXlvBeAFtNVgJd49VObgQ_sinus.png` | Sinusoidal stripes | 98 | 98 |
| `1_zd6ypc20QAIFMzrbCmJRMg.png` | Very dark, uneven contrast | 93 | 98 |

## Installation

Requires Python 3 (developed with 3.11).

```
pip install -r requirements.txt
```

## Usage

```
python rice_count.py Proj1.2/1_wIXlvBeAFtNVgJd49VObgQ.png
```

The image path is the only argument. The program prints the count and saves every intermediate step to `output/<image_name>/`.

To regenerate the images in `figures/`:

```
python make_figures.py
```

## Pipeline

1. Convert to grayscale.
2. Median filter, 5×5: removes salt-and-pepper noise.
3. Automatic FFT notch filter: detects and removes periodic stripes, and does nothing if there are none.
4. White top-hat, 41×41 ellipse: removes the uneven background.
5. Local gain normalisation, 61×61 window: evens out the contrast.
6. Otsu threshold: separates grains from background automatically.
7. Opening, 3×3, and hole filling: cleans up the mask.
8. Area filter and watershed: drops specks and splits touching grains.
9. Count the remaining regions.

![Intermediate steps on the striped image](figures/cac_buoc_sinus.png)

## Known limitations

- **Dark image:** five grains are missed. Four very faint ones stay below the Otsu threshold after step 5. One at the left border breaks into two pieces, and both are dropped by the area filter.
- **Tuning:** the parameters were chosen using these four images and have not been tested on others.
- **Touching grains:** splitting assumes most grains stand alone, so densely packed grains may be miscounted.
