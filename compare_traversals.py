import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
import scipy.fftpack as fft
from scipy.signal import convolve2d
from hilbertcurve.hilbertcurve import HilbertCurve

IMAGE_PATHS = [ r"misc\misc\5.1.09.tiff", 
               r"misc\misc\5.1.10.tiff", 
               r"misc\misc\5.1.11.tiff", 
               r"misc\misc\5.1.12.tiff", 
               r"misc\misc\5.1.13.tiff", 
               r"misc\misc\5.1.14.tiff", 
               r"misc\misc\5.2.08.tiff", 
               r"misc\misc\5.2.09.tiff", 
               r"misc\misc\5.2.10.tiff", 
               r"misc\misc\5.3.01.tiff", 
               r"misc\misc\5.3.02.tiff", 
               r"misc\misc\7.1.01.tiff", 
               r"misc\misc\7.1.02.tiff", 
               r"misc\misc\7.1.03.tiff", 
               r"misc\misc\7.1.04.tiff", 
               r"misc\misc\7.1.05.tiff", 
               r"misc\misc\7.1.06.tiff", 
               r"misc\misc\7.1.07.tiff", 
               r"misc\misc\7.1.08.tiff", 
               r"misc\misc\7.1.09.tiff", 
               r"misc\misc\7.1.10.tiff", 
               r"misc\misc\7.2.01.tiff", 
               r"misc\misc\boat.512.tiff", 
               r"misc\misc\gray21.512.tiff", 
               r"misc\misc\ruler.512.tiff", ]

IMAGE_SIZE = 256

starting_coefficients = 1000
watermark_length = 8000
ALPHA = 0.8

GAUSSIAN_BLUR_RADIUS = 0.3
CROP_RATIO = 0.9
DIRECTIONAL_BLUR_LENGTH = 9
JPEG_QUALITY = 75

N_SEED_SAMPLES = 1



def dct2(x):
    return fft.dct(fft.dct(x.T, norm="ortho").T, norm="ortho")

def inverse_dct2(x):
    return fft.idct(fft.idct(x.T, norm="ortho").T, norm="ortho")


def zigzag_indices(n): #Like Jpeg
    indices = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            for y in range(s, -1, -1):
                x = s - y
                if x < n and y < n:
                    indices.append((y, x))
        else:
            for x in range(s, -1, -1):
                y = s - x
                if x < n and y < n:
                    indices.append((y, x))
    return indices

def hilbert_indices(n):
    order = int(np.log2(n))
    hilbert = HilbertCurve(order, 2)
    return [(y, x) for x, y in
            (hilbert.point_from_distance(d)
             for d in range(hilbert.max_h + 1))]

zigzag_traversal = zigzag_indices(IMAGE_SIZE)
hilbert_traversal = hilbert_indices(IMAGE_SIZE)


def select_coeffs_magnitude(dct_coefficients, traversal, start_coefficients, watermark_length, min_threshold=1e-3):
    #Cox's method
    candidates = []
    for coordinate in traversal[start_coefficients:]:
        magnitude = abs(dct_coefficients[coordinate])
        if magnitude > min_threshold:
            candidates.append((coordinate, magnitude))

    candidates.sort(key=lambda pair: pair[1], reverse=True)

    top_coordinates = []
    for coordinate, _ in candidates[:watermark_length]:
        top_coordinates.append(coordinate)

    return top_coordinates

def select_coeffs_traversal(dct_coefficients, traversal, start_coefficients, watermark_length):
    return traversal[start_coefficients:start_coefficients+watermark_length]

def embed(dct_coefficients, coordinates, watermark_signal):
    embedded_coefficients = dct_coefficients.copy()
    for i, (row, column) in enumerate(coordinates):
        embedded_coefficients[row, column] = dct_coefficients[row, column] * (1 + ALPHA * watermark_signal[i]) #embed the bit 
    return embedded_coefficients

EPS = 1e-6

def detect(image, dct_orig, coordinates, watermark_signal):
    dct_test = dct2(image)
    detection_correlation = 0.0
    watermark_length = len(coordinates)
    for i, (row, column) in enumerate(coordinates):
        residual = (dct_test[row, column] - dct_orig[row, column]) / (dct_orig[row, column] + EPS)
        detection_correlation += residual * watermark_signal[i]
    return detection_correlation / watermark_length


def apply_gaussian_blur(img):
    return np.asarray(
        Image.fromarray(np.clip(img,0,255).astype(np.uint8))
        .filter(ImageFilter.GaussianBlur(GAUSSIAN_BLUR_RADIUS)),
        dtype=np.float32
    )

def apply_center_crop(img):
    h, w = img.shape
    ch, cw = int(h * CROP_RATIO), int(w * CROP_RATIO)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    cropped = img[y0:y0+ch, x0:x0+cw]
    resized = Image.fromarray(
        np.clip(cropped,0,255).astype(np.uint8)
    ).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    return np.asarray(resized, dtype=np.float32)

def apply_directional_blur(img):
    k = np.zeros((DIRECTIONAL_BLUR_LENGTH, DIRECTIONAL_BLUR_LENGTH))
    k[DIRECTIONAL_BLUR_LENGTH//2, :] = 1
    k /= k.sum()
    return convolve2d(img, k, mode="same", boundary="symm")

def apply_jpeg_compression(img):
    import io
    pil_img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    pil_img.save(buffer, format='JPEG', quality=JPEG_QUALITY)
    buffer.seek(0)
    compressed_img = Image.open(buffer).convert('L').copy()
    return np.asarray(compressed_img, dtype=np.float32)

results = {k: [] for k in [
    "cox_nowmark","hilbert_nowmark","zigzag_nowmark",
    "cox_nowmark_blur","hilbert_nowmark_blur","zigzag_nowmark_blur",
    "cox_nowmark_crop","hilbert_nowmark_crop","zigzag_nowmark_crop",
    "cox_nowmark_dir","hilbert_nowmark_dir","zigzag_nowmark_dir",
    "cox_nowmark_jpeg","hilbert_nowmark_jpeg","zigzag_nowmark_jpeg",
    "cox_orig","hilbert_orig","zigzag_orig",
    "cox_blur","hilbert_blur","zigzag_blur",
    "cox_crop","hilbert_crop","zigzag_crop",
    "cox_dir","hilbert_dir","zigzag_dir",
    "cox_jpeg","hilbert_jpeg","zigzag_jpeg",
]}

for path in IMAGE_PATHS:
    image = Image.open(path).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE))
    image_array = np.asarray(image, dtype=np.float32)
    dct_coefficients = dct2(image_array)

    coordinates_cox = select_coeffs_magnitude(dct_coefficients, zigzag_traversal, starting_coefficients, watermark_length)
    coordinates_hilbert = select_coeffs_traversal(dct_coefficients, hilbert_traversal, starting_coefficients, watermark_length)
    coordinates_zigzag  = select_coeffs_traversal(dct_coefficients, zigzag_traversal, starting_coefficients, watermark_length)

    for seed in range(N_SEED_SAMPLES):
        np.random.seed(seed)
        watermark_signal = np.random.normal(0, 1, watermark_length)

        #unwatermarked
        results["cox_nowmark"].append(detect(image_array, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_nowmark"].append(detect(image_array, dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_nowmark"].append(detect(image_array, dct_coefficients, coordinates_zigzag, watermark_signal))

        blur_image = apply_gaussian_blur(image_array)
        crop_image = apply_center_crop(image_array)
        dir_image  = apply_directional_blur(image_array)
        jpeg_image = apply_jpeg_compression(image_array)

        results["cox_nowmark_blur"].append(detect(blur_image, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_nowmark_blur"].append(detect(blur_image, dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_nowmark_blur"].append(detect(blur_image, dct_coefficients, coordinates_zigzag, watermark_signal))

        results["cox_nowmark_crop"].append(detect(crop_image, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_nowmark_crop"].append(detect(crop_image, dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_nowmark_crop"].append(detect(crop_image, dct_coefficients, coordinates_zigzag, watermark_signal))

        results["cox_nowmark_dir"].append(detect(dir_image, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_nowmark_dir"].append(detect(dir_image, dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_nowmark_dir"].append(detect(dir_image, dct_coefficients, coordinates_zigzag, watermark_signal))

        results["cox_nowmark_jpeg"].append(detect(jpeg_image, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_nowmark_jpeg"].append(detect(jpeg_image, dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_nowmark_jpeg"].append(detect(jpeg_image, dct_coefficients, coordinates_zigzag, watermark_signal))

        image_cox = inverse_dct2(embed(dct_coefficients, coordinates_cox, watermark_signal))
        image_hilbert = inverse_dct2(embed(dct_coefficients, coordinates_hilbert, watermark_signal))
        image_zigzag = inverse_dct2(embed(dct_coefficients, coordinates_zigzag,  watermark_signal))

        results["cox_orig"].append(detect(image_cox, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_orig"].append(detect(image_hilbert, dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_orig"].append(detect(image_zigzag, dct_coefficients, coordinates_zigzag, watermark_signal))

        #watermarked image
        wm_blur = apply_gaussian_blur(image_cox)
        wm_crop = apply_center_crop(image_cox)
        wm_dir  = apply_directional_blur(image_cox)
        wm_jpeg = apply_jpeg_compression(image_cox)

        results["cox_blur"].append(detect(wm_blur, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_blur"].append(detect(apply_gaussian_blur(image_hilbert), dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_blur"].append(detect(apply_gaussian_blur(image_zigzag), dct_coefficients, coordinates_zigzag, watermark_signal))

        results["cox_crop"].append(detect(wm_crop, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_crop"].append(detect(apply_center_crop(image_hilbert), dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_crop"].append(detect(apply_center_crop(image_zigzag), dct_coefficients, coordinates_zigzag, watermark_signal))

        results["cox_dir"].append(detect(wm_dir, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_dir"].append(detect(apply_directional_blur(image_hilbert), dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_dir"].append(detect(apply_directional_blur(image_zigzag), dct_coefficients, coordinates_zigzag, watermark_signal))

        results["cox_jpeg"].append(detect(wm_jpeg, dct_coefficients, coordinates_cox, watermark_signal))
        results["hilbert_jpeg"].append(detect(apply_jpeg_compression(image_hilbert), dct_coefficients, coordinates_hilbert, watermark_signal))
        results["zigzag_jpeg"].append(detect(apply_jpeg_compression(image_zigzag), dct_coefficients, coordinates_zigzag, watermark_signal))


print("Generating results tables...")

detectors = ['cox', 'hilbert', 'zigzag']
detector_names = {'cox': 'Cox', 'hilbert': 'Hilbert', 'zigzag': 'Zig-zag'}
attack_names = {'blur': 'Blur', 'crop': 'Crop', 'dir': 'Directional Blur', 'jpeg': 'JPEG'}

# Create figure with two subplots
fig = plt.figure(figsize=(14, 10))
fig.suptitle('DCT Based Watermark Detecton', fontsize=16, fontweight='bold')

# Table 1: Unwatermarked Image (False Positive)
ax1 = plt.subplot(2, 1, 1)
ax1.axis('tight')
ax1.axis('off')

unwatermarked_data = []
# Add original unwatermarked
for detector in detectors:
    key = f"{detector}_nowmark"
    scores = results[key]
    if len(scores) > 0:
        unwatermarked_data.append([
            'Original',
            detector_names[detector],
            f"{np.mean(scores):.6f}",
            f"{np.std(scores):.6f}",
            f"{np.min(scores):.6f}",
            f"{np.max(scores):.6f}",
        ])
# Add attacked unwatermarked
for attack_tag in ['blur', 'crop', 'dir', 'jpeg']:
    for detector in detectors:
        key = f"{detector}_nowmark_{attack_tag}"
        scores = results[key]
        if len(scores) > 0:
            unwatermarked_data.append([
                attack_names[attack_tag],
                detector_names[detector],
                f"{np.mean(scores):.6f}",
                f"{np.std(scores):.6f}",
                f"{np.min(scores):.6f}",
                f"{np.max(scores):.6f}",
            ])

table1 = ax1.table(cellText=unwatermarked_data,
                  colLabels=['Attack', 'Detector', 'Mean', 'Std', 'Min', 'Max'],
                  cellLoc='center',
                  loc='center',
                  bbox=[0, 0, 1, 1])
table1.auto_set_font_size(False)
table1.set_fontsize(9)
table1.scale(1, 2)
for i in range(len(unwatermarked_data) + 1):
    if i == 0:
        table1[(i, 0)].set_facecolor('#40466e')
        table1[(i, 0)].set_text_props(weight='bold', color='white')
        for j in range(1, 6):
            table1[(i, j)].set_facecolor('#40466e')
            table1[(i, j)].set_text_props(weight='bold', color='white')
    else:
        for j in range(6):
            if i % 2 == 0:
                table1[(i, j)].set_facecolor('#f0f0f0')
ax1.set_title('Unwatermarked', fontsize=12, fontweight='bold', pad=20)

# Table 2: Watermarked Images (True Positive)
ax2 = plt.subplot(2, 1, 2)
ax2.axis('tight')
ax2.axis('off')

watermarked_data = []

# Original watermarked
for detector in detectors:
    key = f"{detector}_orig"
    scores = results[key]
    if len(scores) > 0:
        watermarked_data.append([
            'Original',
            detector_names[detector],
            f"{np.mean(scores):.6f}",
            f"{np.std(scores):.6f}",
            f"{np.min(scores):.6f}",
            f"{np.max(scores):.6f}",
        ])

# Watermarked with attacks
for attack_tag in ['blur', 'crop', 'dir', 'jpeg']:
    for detector in detectors:
        key = f"{detector}_{attack_tag}"
        scores = results[key]
        if len(scores) > 0:
            watermarked_data.append([
                f"{attack_names[attack_tag]}",
                detector_names[detector],
                f"{np.mean(scores):.6f}",
                f"{np.std(scores):.6f}",
                f"{np.min(scores):.6f}",
                f"{np.max(scores):.6f}",
            ])

table2 = ax2.table(cellText=watermarked_data,
                  colLabels=['Condition', 'Detector', 'Mean', 'Std', 'Min', 'Max'],
                  cellLoc='center',
                  loc='center',
                  bbox=[0, 0, 1, 1])
table2.auto_set_font_size(False)
table2.set_fontsize(9)
table2.scale(1, 2)
for i in range(len(watermarked_data) + 1):
    if i == 0:
        table2[(i, 0)].set_facecolor('#40466e')
        table2[(i, 0)].set_text_props(weight='bold', color='white')
        for j in range(1, 6):
            table2[(i, j)].set_facecolor('#40466e')
            table2[(i, j)].set_text_props(weight='bold', color='white')
    else:
        for j in range(6):
            if i % 2 == 0:
                table2[(i, j)].set_facecolor('#f0f0f0')
ax2.set_title('Watermarked', fontsize=12, fontweight='bold', pad=20)

meta_text = (
    f"sample per image: {N_SEED_SAMPLES}  |  ALPHA: {ALPHA}  |  Blur radius: {GAUSSIAN_BLUR_RADIUS}  "
    f"|  Crop ratio: {CROP_RATIO}  |  Dir blur length: {DIRECTIONAL_BLUR_LENGTH}  |  JPEG quality: {JPEG_QUALITY}"
)
fig.text(0.5, 0.02, meta_text, ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.subplots_adjust(bottom=0.08)
plt.show()
