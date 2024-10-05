# Python -> 3.11.3
# Library
import cv2
import matplotlib.pyplot as plt
import numpy as np

image = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/lena.jpg')

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

#cv2.imshow('Gray Image', gray_image)
#cv2.waitKey(0)

# Image Transformation
_, binary_image = cv2.threshold(gray_image, 100, 255, cv2.THRESH_BINARY)

_, inv_binary_image = cv2.threshold(gray_image, 100, 255, cv2.THRESH_BINARY_INV)

_, trunc_image = cv2.threshold(gray_image, 100, 255, cv2.THRESH_TRUNC)

_, tozero_image = cv2.threshold(gray_image, 100, 255, cv2.THRESH_TOZERO)

_, tozeroinv_image = cv2.threshold(gray_image, 100, 255, cv2.THRESH_TOZERO_INV)

_, otsu_image = cv2.threshold(gray_image, 100, 255, cv2.THRESH_OTSU)


result_image = [gray_image,binary_image, inv_binary_image, trunc_image, tozero_image, tozeroinv_image, otsu_image]
result_desc = ['GrayImage' ,'Binary Image', 'Inverse Binary Image',
'Trunc Image', 'To Zero', 'To Zero Inv', 'Otsu']

plt.figure(1, (8, 8))
for i, (imgs, descs) in enumerate(zip(result_image, result_desc)):
    plt.subplot(3, 3, (i+1))
    plt.imshow(imgs, 'gray')
    plt.title(descs)
    plt.xticks([])
    plt.yticks([])
#plt.show()


#RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
blur_image = cv2.blur(rgb_image, (11, 11))
gaussian_img = cv2.GaussianBlur(rgb_image, (11, 11), 5.0)
bilateral_img = cv2.bilateralFilter(rgb_image, 5, 150, 150)
median_img = cv2.medianBlur(rgb_image, 11)

result_blur_img = [blur_image, gaussian_img, bilateral_img, median_img]
result_blur_desc = ['Blur Image', 'Gaussian Blur', 'Bilateral Filter', 'Median Image']


plt.figure(1, (8, 8))
for i, (imgs, descs) in enumerate(zip(result_blur_img, result_blur_desc)):
    plt.subplot(3, 3, (i+1))
    plt.imshow(imgs, 'gray')
    plt.title(descs)
    plt.xticks([])
    plt.yticks([])
plt.show()



#Manual Blurring
def manual_mean(img, ksize):
    sub = ksize - 1
    npimg = np.array(img)
    for i in range(npimg.shape[0] - sub):
        for j in range(npimg.shape[1] - sub):
            arr = np.array(npimg[i:(i+ksize), j:(j+ksize)]).flatten()
            mean = np.mean(arr)
            npimg[i+ksize//2, j+ksize//2] = mean
    return npimg

def manual_median(img, ksize):
    sub = ksize - 1
    npimg = np.array(img)
    for i in range(npimg.shape[0] - sub):
        for j in range(npimg.shape[1] - sub):
            arr = np.array(npimg[i:(i+ksize), j:(j+ksize)]).flatten()
            mean = np.median(arr)
            npimg[i+ksize//2, j+ksize//2] = mean
    return npimg    

result_manual_mean = manual_mean(gray_image, 10)
result_manual_median = manual_median(gray_image, 10)

result_manual = [result_manual_mean, result_manual_median]
result_manual_desc = ['Manual mean', 'Manual Median']
plt.figure(1, figsize = (8, 8))

for i, (imgs, descs) in enumerate (zip(result_manual, result_manual_desc)):
    plt.subplot(1, 3, (i+1))
    plt.imshow(imgs, 'gray')
    plt.title(descs)
    plt.xticks([])
    plt.yticks([])
plt.show()
