import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img  = cv.imread("vien_bi.jpg")
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
cv.imshow("grAY", gray)
blured = cv.GaussianBlur(gray, (5, 5), 0)
gray = cv.subtract(gray, blured)
cv.imshow("GRAY_SUBTRACT", gray)

edges = cv.Canny(gray, 10, 50)
cv.imshow("CANNY", edges)


kernel = np.ones((3, 3), np.uint8)
dilated = cv.dilate(edges, kernel, iterations=2)
closed = cv.morphologyEx(dilated, cv.MORPH_CLOSE, kernel, iterations=2)
cv.imshow("DILATED", dilated)
cv.imshow("CLOSED", closed)

_, thresh = cv.threshold(gray, 80, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
cv.imshow("THRESH", thresh)
# Tìm contours
contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

# Vẽ contours
result = img.copy()
cv.drawContours(result, contours, -1, (0, 255, 0), -1)
cv.imshow("RESULT",result)



cv.waitKey()
cv.destroyAllWindows()

