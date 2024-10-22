# Libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt

# load image
img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 2/flowers.jpg')

# Resize image
scale_percent = 75
## Width
width = int(img.shape[1] * scale_percent/100)
## Height
height = int(img.shape[0] * scale_percent/100)
dim =  (width, height)
## Transformation
resized_img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)


# Convert BGR to GRAY
gray_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)
# cv2.imshow('Original', resized_img)
# cv2.imshow('Gray Converted', gray_img)
# cv2.waitKey(0)
gray_img_bgr = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
concatenated_image = cv2.hconcat([resized_img, gray_img_bgr])
#cv2.imshow('Original and Gray converted image',concatenated_image)
#cv2.waitKey(0)



# MATPLOTLIB TEMPLATE
# plt.figure(figsize=(10, 5))

# # Display original image
# plt.subplot(1, 2, 1)
# plt.imshow(cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB))
# plt.title('Original')

# # Display grayscale image
# plt.subplot(1, 2, 2)
# plt.imshow(gray_img, cmap='gray')
# plt.title('Grayscale')

# plt.show()



# Intensity Plotting
## Count pixels for each intensity
h = resized_img.shape[0]
w = resized_img.shape[1]
gray_counter = np.zeros(256, dtype=int)

for i in range(h):
    for j in range(w):
        gray_counter[gray_img[i][j]] += 1

## Plotting
plt.figure(1)
plt.plot(gray_counter, 'g', label = 'flowers')
plt.legend(loc = 'upper right')
plt.ylabel('Quantity')
plt.xlabel('Intensity')
#plt.show()



# Histogram Equalization
## Applly Histogram equalization
h = resized_img.shape[0]
w = resized_img.shape[1]
equ = cv2.equalizeHist(gray_img)
equ_counter = np.zeros(256, dtype=int)
for i in range(h):
    for j in range(w):
        equ_counter[equ[i][j]] += 1

## Plotting
plt.figure(1, figsize= (18, 5))

### Before
plt.subplot(1, 2, 1)
plt.plot(gray_counter, 'g', label = 'Before')
plt.legend(loc = 'upper right')
plt.xlabel('Intensity')
plt.ylabel('Quantity')
plt.title('Before')
plt.legend()

### After
plt.subplot(1, 2, 2)
plt.plot(equ_counter, 'g', label = 'After')
plt.legend(loc = 'upper left')
plt.xlabel('Intensity')
plt.ylabel('Quantity')
plt.title('After')
plt.legend()
#plt.show()


res = np.hstack((gray_img, equ))
cv2.imshow('Result side by side',res)
cv2.waitKey(0)