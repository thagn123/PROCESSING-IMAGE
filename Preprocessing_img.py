import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img = cv.imread('volleyball.jpg')
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# Label các blob với Connected Components.
_, thresh = cv.threshold(gray, 127, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
num_labels, labels = cv.connectedComponents(thresh)
lable_hue = np.uint8(179*labels/np.max(labels))
blank_ch = 255 * np.ones_like(lable_hue)
label_img = cv.merge([lable_hue, blank_ch, blank_ch])
label_img = cv.cvtColor(label_img, cv.COLOR_HSV2BGR)
label_img[lable_hue == 0] = 0
# Tìm contour, vẽ contour lên ảnh.

thresh_img = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 2)
egdes = cv.Canny(gray, 80, 255)
contour, _ = cv.findContours(egdes, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)


# for cnt in contour:
#     area = cv.contourArea(cnt)
#     if area <500:
#         cv.drawContours(img, cnt, -1, (255, 255, 0), 2)
#         x, y, w, h = cv.boundingRect(cnt)
#         cv.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)


for cnt in contour:
    (x, y), radius = cv.minEnclosingCircle(cnt)
    center = (int(x), int(y))
    radius = int(radius)
    cv.circle(img, center, radius, (255, 0, 0), 3)

    hull = cv.convexHull(cnt)
    cv.drawContours(img, [hull], 0, (255, 0, 255), 2)
    

plt.subplot(121)
plt.imshow(img, cmap='gray')
plt.show()







cv.waitKey(0)
cv.destroyAllWindows()