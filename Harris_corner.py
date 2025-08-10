import cv2 as cv
import numpy as np

img = cv.imread("objects_corner.jpg")
grayscale = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

blurred = cv.GaussianBlur(grayscale, (5,5), 0)
edges = cv.Canny(blurred, 50, 150)

edges = np.float32(edges)
dst = cv.cornerHarris(edges, blockSize=2, ksize=3, k=0.04)
dst = cv.dilate(dst, None)
img[dst>0.01*dst.max()] = (255, 0, 255)

#Shi_Toma Corner
corners = cv.goodFeaturesToTrack(grayscale
                                 , maxCorners= 100, qualityLevel= 0.01, minDistance=10)
corners = np.int0(corners)
for corner in corners:
    x, y = corner.ravel()
    cv.circle(img, (x, y), 5, (255, 255, 0), 2)
cv.imshow("IMG", img)
cv.waitKey(0)
cv.destroyAllWindows()

