# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Preprocess image
## load image
image = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 5/chessboard.jpg')
## Preprocess Image
### Convert to Grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray_image = np.float32(gray_image)

# Harris Corner
## Corner detetion
harris_result = cv2.cornerHarris(gray_image, 2, 5, 0.04)
## without subpix
without_subpix = image.copy()
without_subpix[harris_result > 0.01*harris_result.max()] = [0, 0, 255]

## Without subpix
_, thresh = cv2.threshold(harris_result, 0.01*harris_result.max(), 255, 0)
thresh = np.uint8(thresh)
_, _, _, corner_centroid = cv2.connectedComponentsWithStats(thresh)
corner_centroid = np.float32(corner_centroid)

criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.001)

enhanced_corner = cv2.cornerSubPix(gray_image, corner_centroid, (2, 2), (-1, -1), criteria)
enhanced_corner = np.int16(enhanced_corner)
with_subpix = image.copy()
for corner in enhanced_corner:
    with_subpix[corner[1], corner[0]] = [0, 255, 0]
cv2.imshow('With subpix', with_subpix)
cv2.waitKey(0)