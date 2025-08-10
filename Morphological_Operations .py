import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

img = cv.imread("tesla.jpg")
# cv.imshow("HGDF", img)
#31️⃣	Áp threshold cố định (127) cho ảnh grayscale.
plt.subplot(251)
gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
_, thresh = cv.threshold(gray_img, 127, 200, cv.THRESH_BINARY)
plt.imshow(thresh, cmap='gray')
plt.title("Thresh")

# 32️⃣	Áp Otsu threshold tự động.
plt.subplot(252)
_, thresh_otsu = cv.threshold(gray_img, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU)
plt.imshow(thresh_otsu, cmap='gray')
plt.title("OTSU")
#33️⃣	Áp Adaptive Threshold.
plt.subplot(253)
thresh_adaptive = cv.adaptiveThreshold(gray_img, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,  cv.THRESH_BINARY,11, 2)
plt.imshow(thresh_adaptive, cmap='gray')
plt.title("ADAPTIVE")
# 34️⃣	Thực hiện Erosion với kernel 3x3.
kernel = np.ones((3, 3), np.uint8 )
ero = cv.erode(thresh, kernel=kernel, iterations=3)
plt.subplot(254)
plt.imshow(ero, cmap='gray')
plt.title("EROSION")

# 35️⃣	Thực hiện Dilation với kernel 3x3.
plt.subplot(255)
dilation = cv.dilate(ero, kernel, iterations=3)
plt.imshow(dilation, cmap='gray')
plt.title("DILATION")

# 36️⃣	Thực hiện Opening (Erosion + Dilation).
# 37️⃣	Thực hiện Closing (Dilation + Erosion).

plt.subplot(256)
opening = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel, iterations=3)
plt.imshow(opening, cmap='gray')
plt.title("OPENING")

plt.subplot(257)
closing = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel, iterations=3)
plt.imshow(closing, cmap='gray')
plt.title("CLOSING")
# 38️⃣	Tính Morphological Gradient.
plt.subplot(257)
gradient = cv.morphologyEx(thresh, cv.MORPH_GRADIENT, kernel=kernel)
plt.imshow(gradient, cmap='gray')
plt.title("GRADIENT")
# 39️⃣	Áp Top-Hat transformation.
# 40️⃣	Áp Black-Hat transformation.
plt.subplot(258)
top_hat = cv.morphologyEx(thresh, cv.MORPH_TOPHAT, kernel)
black_hat = cv.morphologyEx(thresh, cv.MORPH_BLACKHAT, kernel)
plt.imshow(top_hat, cmap='gray')
plt.title("TOP_HAT")
plt.subplot(259)
plt.imshow(black_hat, cmap='gray')
plt.title("BLACK HAT")
plt.subplot(2,5,10)
plt.imshow(gray_img, cmap='gray')
plt.title("GRAY")
plt.show()
if cv.waitKey(0) & 0xFF == ord('q'):
    cv.destroyAllWindows()