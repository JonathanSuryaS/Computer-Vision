# Libraries
import cv2
import matplotlib.pyplot as plt

# jadi untuk image matching, dipastikan memiliki 2 image (image, image scene)
# Process Image
## Load Image
img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 6/kitkat.png')
scene_img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 6/kitkat_scene.jpg')
## Resize Image to 75 scale percent
scale_percent = 75
img_height, img_width = int(img.shape[0] * scale_percent/100), int(img.shape[1]*scale_percent/100)
scene_height, scene_width = int(scene_img.shape[0] * scale_percent/100), int(scene_img.shape[1]*scale_percent/100)
dim_img = (img_width, img_height)
dim_scene = (scene_width, scene_height)
resized_img = cv2.resize(img, dim_img, interpolation=cv2.INTER_AREA)
resized_scene = cv2.resize(scene_img, dim_scene, interpolation=cv2.INTER_AREA)
## Convert to Grayscale
gray_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)
gray_scene_img = cv2.cvtColor(resized_scene, cv2.COLOR_BGR2GRAY)

result_img = [
    resized_img, gray_img,
    resized_scene, gray_scene_img
]

result_desc = [
    'Original Image', 'GrayScale Image',
    'Original Scene', 'GrayScale Scene'
]

plt.figure(figsize = (18, 8))
# for i, (image, desc) in enumerate(zip(result_img, result_desc)):
#     plt.subplot(2, 2, (i + 1))
    
#     # Display original images in their natural color (RGB)
#     if len(image.shape) == 3:  # Check if the image is colored (3 channels)
#         plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB
#     else:
#         plt.imshow(image, cmap='gray')  # Use grayscale colormap for grayscale images
        
#     plt.title(desc)
#     plt.xticks([])
#     plt.yticks([])

#plt.show()

# Feature Detector and Descriptor
sift = cv2.SIFT_create()
keypoint_kitkat, descriptor_kitkat = sift.detectAndCompute(gray_img, None)
keypoint_kitkat_scene, descriptor_kitkat_scene  = sift.detectAndCompute(gray_scene_img, None)

# Create Matcher
KD_TREE = 0
INDEX_PARAMS = dict(algorithm = KD_TREE)
SEARCH_PARAMS = dict(checks = 50)
Flann = cv2.FlannBasedMatcher(INDEX_PARAMS, SEARCH_PARAMS)

# Match images and building mask
matches = Flann.knnMatch(descriptor_kitkat, descriptor_kitkat_scene, k = 2)
valid_matches = []
for i in range(len(matches)):
    valid_matches.append([0, 0])

for idx, (FB, SB) in enumerate(matches):
    if FB.distance < 0.7 * SB.distance:
        valid_matches[idx] = [1, 0]

# Draw Result
img_res = cv2.drawMatchesKnn(
    gray_img,
    keypoint_kitkat,
    gray_scene_img,
    keypoint_kitkat_scene,
    matches, None,
    matchesMask=valid_matches
)

plt.imshow(img_res)
plt.show()