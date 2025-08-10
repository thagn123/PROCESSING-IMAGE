import cv2 as cv
import numpy as np

def closing(frame):
    kernel = np.ones((3, 3), np.uint8)
    frame = cv.morphologyEx(frame, cv.MORPH_CLOSE, kernel, iterations=2)
    return frame

def tracking_point (frame):
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([179, 255, 255])

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask1 = cv.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv.inRange(hsv, lower_red2, upper_red2)
    mask = cv.bitwise_or(mask1, mask2)

    _, thresh = cv.threshold(mask, 0.7*255, 255, 0)
    thresh = closing(thresh)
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
    list_id = []
    for cnt in contours:
        if cv.contourArea(cnt)> 300:
            M = cv.moments(cnt)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            list_id.append([cx, cy])
    return list_id
dem = 0
cap = cv.VideoCapture(0)
while(1):
    ret, frame = cap.read()
    h, w = frame.shape[:2]
    center_h = int(h//2)
    cv.line(frame, (0, center_h), (w, center_h), (255, 0, 255), 2)
    list_id = 0
    list_id = tracking_point(frame)
    print(list_id)
    for i in list_id:
        if i[1] <= center_h+5 and i[1] >= center_h-5:
            dem = dem + 1

    cv.putText(frame, f"DEM: {dem}", (50, 100), cv.FONT_HERSHEY_PLAIN, 1, (255, 0, 255), 1)

    cv.imshow("FRAme", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv.destroyAllWindows()
