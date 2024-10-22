# Libraries
import os 
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Process image
## load image
img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 5/chessboard.jpg')
## Convert to Grayscale
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
## Typecast format
gray_img = np.float32(gray_img)


# Harris corner detection
## Corner Detection
harris_result = cv2.cornerHarris(gray_img, 2, 5, 0.04)
## Without subpix
without_subpix = img.copy()
without_subpix[harris_result > 0.01*harris_result.max()] = [0, 0, 255]
### Plot
#cv2.imshow('Without Subpix', without_subpix)
#cv2.waitKey(0)
#cv2.destroyAllWindows('q')


## With subpix
## Threshold
_, thresh = cv2.threshold(harris_result, 0.01*harris_result.max(), 255, 0)
thresh = np.uint8(thresh)
## Corner centroid
_, _, _, corner_centroid = cv2.connectedComponentsWithStats(thresh)
corner_centroid = np.float32(corner_centroid)
## Criteria
criteria = (cv2.TermCriteria_MAX_ITER + cv2.TermCriteria_EPS, 100, 0.001)
## Enhanced corner
enhanced_corner = cv2.cornerSubPix(gray_img, corner_centroid, (2, 2), (-1, -1), criteria)
enhanced_corner = np.int16(enhanced_corner)
## subpix
with_subpix = img.copy()
for corner in enhanced_corner:
    corner_x = corner[0]
    corner_y = corner[1]
    with_subpix[corner_y, corner_x] = [0, 255, 0]
#cv2.imshow('With Subpix', with_subpix)
#cv2.waitKey(0)
#cv2.destroyAllWindows('q')


PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 5/images'
for i, file in enumerate(os.listdir(PATH)):
    # load image
    image = cv2.imread(PATH + '/' + file)

    # FAST
    fast = cv2.FastFeatureDetector_create()
    keypoints = fast.detect(image, None)
    fast_result = image.copy()
    cv2.drawKeypoints(image, keypoints, fast_result, color = [0, 0, 255])
    fast_result = cv2.cvtColor(fast_result, cv2.COLOR_BGR2RGB)

    # ORB
    orb = cv2.ORB_create()
    keypoints = orb.detect(image, None)
    orb_result = image.copy()
    cv2.drawKeypoints(image, keypoints, orb_result, color = [255, 0, 0])
    orb_result = cv2.cvtColor(orb_result, cv2.COLOR_BGR2RGB)

    # Plot
    plt.figure(1, (7, 7))
    plt.subplot(len(os.listdir(PATH)), 2, i*2 + 1)
    plt.imshow(fast_result)
    plt.title('FAST')
    plt.xticks([])
    plt.yticks([])

    plt.subplot(len(os.listdir(PATH)), 2, i*2+2)
    plt.imshow(orb_result)
    plt.title("ORB")
    plt.xticks([])
    plt.yticks([])
plt.show()















# jawaban kalo stuck

# ## Detecting corner
# harris_result = cv2.cornerHarris(gray_img, 2, 5, 0.04)
# ## Without subpix
# without_subpix = img.copy()
# without_subpix[harris_result > 0.01*harris_result.max()] = [0, 0, 255]


# # Handling miss corner detected
# _, thresh = cv2.threshold(harris_result, 0.01*harris_result.max(), 255, 0)
# thresh = np.uint8(thresh)
# _, _, _, corner_centroid = cv2.connectedComponentsWithStats(thresh)
# corner_centroid = np.float32(corner_centroid)
# criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.01)
# enhanced_corner = cv2.cornerSubPix(gray_img, corner_centroid, (2, 2), (-1, -1), criteria)
# enhanced_corner = np.int16(enhanced_corner)

# # Plotting with subpix
# with_subpix = img.copy()
# for corner in enhanced_corner:
#     corner_x = corner[0]
#     corner_y = corner[1]
#     with_subpix[corner_y, corner_x] = [0, 0, 255]
# res = cv2.hconcat([without_subpix, with_subpix])
# cv2.imshow('Harris Result without subpix & with subpix', res)
# cv2.waitKey(0)
# cv2.destroyAllWindows('q')