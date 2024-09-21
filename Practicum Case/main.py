#import libraries -> 3.11.3
import cv2
import numpy as np
import matplotlib.pyplot as plt

#Load image
img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/brightsoul.jpg')

#Resize Image

scale_percent = 90/100

h = int(img.shape[0] * scale_percent)
w = int(img.shape[1] * scale_percent)
dim = (w, h)
img = cv2.resize(img, dim, cv2.INTER_AREA)


#tipe warna -> BGR (Blue, Green, Red)
#Blue = 0 - 255
#Green = 0 - 255
#Red = 0 - 255

#Convert BGR -> Grayscale
#Dari yg awalnya 3 intensitas menjadi 1 intensitas, abu - abu (0 - 255)
#Hitam - putih

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# cv2.imshow('Original', img)
# cv2.imshow('Gray color', gray)
# cv2.waitKey(0)

#print(img.shape[0])
#Shape 0: Height
#Shape 1: Width



intensity_count = np.zeros(256, dtype=int)
#256 -> index 0 - 255

for i in range(h):
    for j in range(w):
        intensity_count[gray[i][j]] += 1


equ = cv2.equalizeHist(gray)

equ_count = np.zeros(256, dtype=int)

for i in range(h):
    for j in range(w):
        intensity_count[equ[i][j]] += 1



plt.figure(figsize = (16, 9))

plt.subplot(1, 2, 1)
plt.plot(intensity_count, 'g', label = 'Before')
plt.xlabel('Intesity')
plt.ylabel('Quantity')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(intensity_count, 'r', label = 'After')
plt.xlabel('Intesity')
plt.ylabel('Quantity')
plt.legend()

plt.show()

combine = np.hstack((gray, equ))
cv2.imshow('Image Combination', combine)
cv2.waitKey(0)