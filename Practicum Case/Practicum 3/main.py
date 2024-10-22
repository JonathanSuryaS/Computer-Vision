# Libraries 
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Process Image
## Load Image
img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 3/flowers.jpg')

## Resize image
scale_percent = 75
height, width = int(img.shape[0] * scale_percent/100), int(img.shape[1] * scale_percent/100)
dim = (width, height)
resized_img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)

## Convert BGR to GRAY
gray_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)
# cv2.imshow('Original Image', resized_img)
# cv2.imshow('Gray Converted Image', gray_img)
#cv2.waitKey(0)

### Dummy
gray_img_bgr = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
res = cv2.hconcat([resized_img, gray_img_bgr])
#cv2.imshow('Original & Gray Converted image (side by side)', res)
#cv2.waitKey(0)


# Simple Tresholding
# Macam - macam thresholding: binary, binary_inv, trunc, tozero, tozero_inv, otsu, triangle
_, bin_treshold = cv2.threshold(gray_img, 100, 255, cv2.THRESH_BINARY)
_, bin_inv_threshold = cv2.threshold(gray_img, 100, 255, cv2.THRESH_BINARY_INV)
_, trunc_threshold = cv2.threshold(gray_img, 100, 255, cv2.THRESH_TRUNC)
_, to_zero_threshold = cv2.threshold(gray_img, 100, 255, cv2.THRESH_TOZERO)
_, to_zer_inv_threshold = cv2.threshold(gray_img, 100, 255, cv2.THRESH_TOZERO_INV)
_, otsu_threshold = cv2.threshold(gray_img, 100, 255, cv2.THRESH_OTSU)
_, triangle_threshold = cv2.threshold(gray_img, 100, 255, cv2.THRESH_TRIANGLE)

res_image = [
    gray_img, bin_treshold, bin_inv_threshold,
    trunc_threshold, to_zero_threshold, to_zer_inv_threshold,
    otsu_threshold, triangle_threshold
]

res_desc = [
    'Grayscale', 'BINARY', 'BINARY_INV',
    'TRUNC', 'TO_ZERO', 'TO_ZERO_INV',
    'OTSU', 'TRIANGLE' 
]

plt.figure(1, figsize = (9,  9))
for i, (image, desc) in enumerate(zip(res_image, res_desc)):
    plt.subplot(3, 3, (i + 1))
    plt.imshow(image, cmap='gray')
    plt.title(desc)
    plt.xticks([])
    plt.yticks([])
plt.show()


# Filtering
averaging = cv2.blur(img, (11, 11))
gaussian_blur = cv2.GaussianBlur(img, (11, 11), 5.0)
median_blur = cv2.medianBlur(img, 11)
bilateral_filter = cv2.bilateralFilter(img, 5, 150, 150)

result_image = [
    img, averaging, gaussian_blur,
    median_blur, bilateral_filter 
]

result_desc = [
    'Original', 'AVERAGING', 'GAUSSIAN',
    'MEDIAN', 'BILATERAL'
]

plt.figure(1, figsize=(9, 9))
for i, (image, desc) in enumerate(zip(result_image, result_desc)):
    plt.subplot(3, 3, (i+1))
    plt.imshow(image)
    plt.title(desc)
    plt.xticks([])
    plt.yticks([])
plt.show()