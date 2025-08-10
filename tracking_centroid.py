import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([169, 100, 100])
upper_red2 = np.array([179, 255, 255])

def closing(frame):
    kernel = np.ones((3, 3), np.uint8)
    frame = cv.morphologyEx(frame, cv.MORPH_CLOSE, kernel, iterations=2)
    return frame


cap = cv.VideoCapture(0)
while(1):
    ret, frame = cap.read()
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask1 = cv.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv.inRange(hsv, lower_red2, upper_red2)
    mask = cv.bitwise_or(mask1, mask2)
    cv.imshow("Frame__", mask)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
    _, thresh = cv.threshold(mask, 0.7*255, 255, 0)
    thresh = closing(thresh)
    cv.imshow("KKK", thresh)
    contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv.contourArea)
        x, y, w, h = cv.boundingRect(largest_contour)
        cv.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 0), 2)
    else:
        print("⚠️ Không tìm thấy contour nào.")
    
    M = cv.moments(largest_contour)
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
    cv.circle(frame, (cx, cy), 5, (255, 255, 50), -1)
    cv.putText(frame, "Vat_do", (x, y-15), cv.FONT_HERSHEY_PLAIN, 1, (255, 255, 100), 1)
    cv.imshow("Frame", frame)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv.drawContours(mask, [largest_contour], -1, 255, -1)  

    frame_4 = cv.bitwise_and(frame, frame, mask=mask)
    cv.imshow("Contour Masked Object", frame_4)



cap.release()
cv.destroyAllWindows()