import cv2 
import numpy as np
import matplotlib.pyplot as plt


img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 4/star_rail.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
plt.imshow(gray, 'gray')
#plt.show()

#Laplacian
laplacian = cv2.Laplacian(gray, cv2.CV_64F)
plt.title('Laplacian')
#plt.imshow(laplacian, 'Accent')
#plt.show()

# Sobel -> Ada 2
# Sobel X
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, 3)
# tulis 1 untuk melakukan pengecekan horizonta
# tulis 0 karena tidak ingin melakukan pengecekan vertikal
# tulis 3 -> Kernel size, Matriks 3 x 3
# Sobel Y
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, 3)

#plt.figure(figsize = (16, 9))
#plt.subplot(1, 2, 1)
#plt.imshow(sobel_x, 'gray')
#plt.subplot(1, 2, 2)
#plt.imshow(sobel_y, 'gray')
#plt.show()



#Canny
canny = cv2.Canny(gray, 100, 200)
plt.imshow(canny, 'gray')
plt.show()