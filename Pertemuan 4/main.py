import cv2 
import numpy as np
import matplotlib.pyplot as plt


img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 4/star_rail.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
plt.imshow(gray, 'gray')
#plt.show()

#Laplacian
laplacian = cv2.Laplacian(gray, cv2.CV_64F)
plt.imshow(laplacian, 'gray')
plt.show()