import cv2 as cv

import numpy as np
import cvlib as c
from cvlib.object_detection import draw_bbox

img = cv.imread('balloon.jpg')
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

box, label, count = c.detect_common_objects(img)
output = draw_bbox(img, box, label, count)

cv.imshow("Object Detection", output)
cv.waitKey()
cv.destroyAllWindows()