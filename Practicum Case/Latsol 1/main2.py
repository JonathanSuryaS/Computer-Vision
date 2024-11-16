# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load Image
## Target Image
### Load target image
TARGET_IMAGE = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 1/Dataset/Object.jpg')
### Process target image
#### RGB IMAGE
RGB_IMAGE = cv2.cvtColor(TARGET_IMAGE, cv2.COLOR_BGR2RGB)
#### GrayScale Image
GRAY_IMG = cv2.cvtColor(TARGET_IMAGE, cv2.COLOR_BGR2GRAY)
#### Apply median blue
GRAY_IMG = cv2.medianBlur(GRAY_IMG, 3)
#### Equalize Histogram
GRAY_IMG = cv2.equalizeHist(GRAY_IMG)
## Asset image
### Load asset image
asset = []
PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 1/Dataset/Data'
for path in os.listdir(PATH):
    #print(path)
    image = cv2.imread(PATH + '/'+ path)
    asset.append(image)


# Detector & Descriptor
## Create detector & descriptor
detector = cv2.AKAZE_create()
## TARGET keypoint & descriptor
TARGET_KEYPOINT, TARGET_DESCRIPTOR = detector.detectAndCompute(GRAY_IMG, None)
TARGET_DESCRIPTOR = np.float32(TARGET_DESCRIPTOR)

best_match = 0

# Main Code
for IMAGE in asset:
    # Process asset image
    ## Convert to Graycscale
    OBJECT = cv2.cvtColor(IMAGE, cv2.COLOR_BGR2GRAY)
    ## Apply median blue
    OBJECT = cv2.medianBlur(OBJECT, 3)
    ## Apply Histogram equalization
    OBJECT = cv2.equalizeHist(OBJECT)


    # Object keypoint and descriptor
    OBJECT_KEYPOINT, OBJECT_DESCRIPTOR = detector.detectAndCompute(OBJECT, None)
    OBJECT_DESCRIPTOR = np.float32(OBJECT_DESCRIPTOR)

    # Feature Matching
    KD_TREE = 0
    INDEX_PARAMS = dict(algorithm = KD_TREE)
    SEARCH_PARAMS = dict(checks = 50)
    flann = cv2.FlannBasedMatcher(INDEX_PARAMS, SEARCH_PARAMS)
    matches = flann.knnMatch(TARGET_DESCRIPTOR, OBJECT_DESCRIPTOR, 2)
    
    valid_matches = []

    for i in range(len(matches)):
        valid_matches.append([0, 0])

    # current match
    current_match = 0

    # Lowe's ratio
    for i, (FB, SB) in enumerate(matches):
        if FB.distance < 0.7*SB.distance:
           valid_matches[i] = [1, 0]
           current_match += 1
    if best_match < current_match:
        best_match = current_match
        RGB_ASSET = cv2.cvtColor(IMAGE, cv2.COLOR_BGR2RGB)
        best_match_data = {
            'image': RGB_ASSET,
            'keypoint': OBJECT_KEYPOINT,
            'descriptor': OBJECT_DESCRIPTOR,
            'matches': matches,
            'matches_mask': valid_matches
        } 

result = cv2.drawMatchesKnn(
    RGB_IMAGE,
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

