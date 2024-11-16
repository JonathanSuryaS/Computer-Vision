# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Define PATH
PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 1/Dataset'

# Process Image
## Load Object image
object = cv2.imread(PATH+'/'+'Object.jpg')
### Object preprocessing
#### RGB Format
rgb_object = cv2.cvtColor(object, cv2.COLOR_BGR2RGB)
#### Convert to Grayscale
gray_object = cv2.cvtColor(rgb_object, cv2.COLOR_BGR2GRAY)
#### Apply median blue
gray_object = cv2.medianBlur(gray_object, 3)
#### Histogram equalize
gray_object = cv2.equalizeHist(gray_object)
## Load Asset Image
asset = []
for file in os.listdir(PATH + '/' + 'Data'):
    image = cv2.imread(PATH + '/' + 'Data' + '/' + file)
    asset.append(image)

# Detector & Descriptor
## Define Detector & Descriptor -> AKAZE
detector = cv2.AKAZE_create()
## Define object keypoint & descriptor
object_keypoint, object_descriptor = detector.detectAndCompute(gray_object, None)
object_descriptor = np.float32(object_descriptor)
best_match = 0

# Main code
for image in asset:
    # Preprocess image
    ## Convert to grayscale
    rgb_asset = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    asset = cv2.cvtColor(rgb_asset, cv2.COLOR_BGR2GRAY)
    ## Apply median blue
    asset = cv2.medianBlur(asset, 3)
    ## Histogram equalize
    asset = cv2.equalizeHist(asset)

    # asset keypoint & descriptor
    asset_keypoint, asset_descriptor = detector.detectAndCompute(asset, None)
    asset_descriptor = np.float32(asset_descriptor)

    # current match
    current_match = 0

    # Feature Matching
    INDEX_KD_TREE = 0
    INDEX_PARAMS = dict(algorithm = INDEX_KD_TREE)
    SEARCH_PARAMS = dict(checks = 50)
    flann = cv2.FlannBasedMatcher(INDEX_PARAMS, SEARCH_PARAMS)
    matches = flann.knnMatch(object_descriptor, asset_descriptor, 2)

    valid_matches = [[0, 0] for i in range(len(matches))]

    for i, (FB, SB) in enumerate(matches):
        if FB.distance < 0.7 * SB.distance:
            valid_matches[i] = [1, 0]
            current_match += 1
    
    if best_match < current_match:
        best_match = current_match
        best_match_data = {
            'image': rgb_asset,
            'keypoint': asset_keypoint,
            'descriptor': asset_descriptor,
            'matches': matches,
            'matches_mask': valid_matches
        }

result = cv2.drawMatchesKnn(
    rgb_object,
    object_keypoint,
    best_match_data['image'],
    best_match_data['keypoint'],
    best_match_data['matches'],
    None, 
    matchesMask = best_match_data['matches_mask'],
    matchColor=[255, 0, 0],
    singlePointColor=[0, 0, 255]
)

plt.title('Best Matched Figure')
plt.imshow(result)
plt.show()