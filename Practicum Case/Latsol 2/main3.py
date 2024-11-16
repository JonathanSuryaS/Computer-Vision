# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Define PATH (asset)
PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 2/assets'

# Process Data
## load target image
target = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 2/target/snacks_target.jpg')
### Preprocess target image
#### RGB format
rgb_target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
#### Convert to Grayscale
gray_target = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
#### Apply median blur
gray_target = cv2.medianBlur(gray_target, 3)
#### Equalize Hist
gray_target = cv2.equalizeHist(gray_target)

## Load asset image
asset = []
for file in os.listdir(PATH):
    image = cv2.imread(PATH + '/' + file)
    asset.append(image)

# Detector & Descriptor
## Define detector & descriptor 
detector = cv2.SIFT_create()
## target keypoint, descriptor
target_keypoint, target_descriptor = detector.detectAndCompute(gray_target, None)
target_descriptor = np.float32(target_descriptor)

# best match
best_match = 0

# Main code
for image in asset:
    # Preprocessing asset image
    ## Convert to grayscale
    asset = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ## Apply median blur
    asset = cv2.medianBlur(asset, 3)
    ## Histogram equalization
    asset = cv2.equalizeHist(asset)

    # Asset keypoint & descriptor
    asset_keypoint, asset_descriptor = detector.detectAndCompute(asset, None)
    asset_descriptor = np.float32(asset_descriptor)

    # Feature Matching
    INDEX_KD_TREE = 0
    INDEX_PARAMS = dict(algorithm = INDEX_KD_TREE)
    SEARCH_PARAMS = dict(checks = 50)
    flann = cv2.FlannBasedMatcher(INDEX_PARAMS, SEARCH_PARAMS)
    matches = flann.knnMatch(target_descriptor, asset_descriptor, 2)

    # Current match
    current_match = 0

    valid_match = [[0, 0] for i in range(len(matches))]

    # Lowe's ratio
    for i,  (FB, SB) in enumerate(matches):
        if FB.distance < 0.7 * SB.distance:
            valid_match[i] = [1, 0]
            current_match += 1
    
    if best_match < current_match:
        best_match = current_match
        rgb_asset = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        best_match_data = {
            'image': rgb_asset,
            'keypoint': asset_keypoint,
            'descriptor': asset_descriptor,
            'matches': matches,
            'matches_mask': valid_match
        }

result = cv2.drawMatchesKnn(
    rgb_target,
    target_keypoint,
    best_match_data['image'],
    best_match_data['keypoint'],
    best_match_data['matches'],
    None,
    matchesMask=best_match_data['matches_mask'],
    matchColor=[0, 0, 255],
    singlePointColor=[0, 255, 0]
)

plt.title('Best Image match')
plt.imshow(result)
plt.show()