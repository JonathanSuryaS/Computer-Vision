# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load Image & Process Image
## Load Target Image
TARGET_IMG = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 2/target/snacks_target.jpg')
### RGB format
RGB_IMG = cv2.cvtColor(TARGET_IMG, cv2.COLOR_BGR2RGB)
## Preprocess image
### Convert to Grayscale
GRAY_TARGET = cv2.cvtColor(TARGET_IMG, cv2.COLOR_BGR2GRAY)
### Apply Median blue
GRAY_TARGET = cv2.medianBlur(GRAY_TARGET, 3)
### Histogram equalization
GRAY_TARGET = cv2.equalizeHist(GRAY_TARGET)

## Load Scene Image
PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 2/assets'
ASSET = []
for image in os.listdir(PATH):
    print(image)
    img = cv2.imread(PATH + '/' + image)
    ASSET.append(img)


# Keypoint detector & descriptor
detector = cv2.SIFT_create()
## TARGET keypoint & descriptor
TARGET_KEYPOINT, TARGET_DESCRIPTOR = detector.detectAndCompute(TARGET_IMG, None)
TARGET_DESCRIPTOR = np.float32(TARGET_DESCRIPTOR)
best_match = 0

# Main Code
for image in ASSET:
    # Preprocessing image
    ## Convert to Grayscale
    GRAY_ASSET = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ## Apply median blue
    GRAY_ASSET = cv2.medianBlur(GRAY_ASSET, 3)
    ## Histogram equalization
    GRAY_ASSET = cv2.equalizeHist(GRAY_ASSET)

    # Keypoint detection & descriptor in ASSET
    ASSET_KEYPOINT, ASSET_DESCRIPTOR = detector.detectAndCompute(GRAY_ASSET, None)
    ASSET_DESCRIPTOR = np.float32(ASSET_DESCRIPTOR)

    # Feature Matching
    KD_TREE = 0
    INDEX_PARAMS = dict(algorithm = KD_TREE)
    SEARCH_PARAMS = dict(checks = 50)
    flann = cv2.FlannBasedMatcher(INDEX_PARAMS, SEARCH_PARAMS)
    matches = flann.knnMatch(TARGET_DESCRIPTOR, ASSET_DESCRIPTOR, 2)
    
    valid_matches = []

    for i in range(len(matches)):
        valid_matches.append([0, 0])
    
    current_match = 0

    # Lowe's ratio
    for i, (FB, SB) in enumerate(matches):
        if FB.distance < 0.7 * SB.distance:
            valid_matches[i] = [1, 0]
            current_match += 1
    if current_match > best_match:
        best_match = current_match
        RGB_ASSET = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        best_match_data = {
            'image': RGB_ASSET,
            'keypoint': ASSET_KEYPOINT,
            'descriptor': ASSET_DESCRIPTOR,
            'matches': matches,
            'matches_mask': valid_matches
        }

result = cv2.drawMatchesKnn(
    RGB_IMG,
    TARGET_KEYPOINT,
    best_match_data['image'],
    best_match_data['keypoint'],
    best_match_data['matches'],
    None,
    matchesMask=best_match_data['matches_mask'],
    matchColor=[255, 0, 0],
    singlePointColor=[0, 255, 0]
)
plt.figure()
plt.imshow(result)
plt.title('Matching image')
plt.show()