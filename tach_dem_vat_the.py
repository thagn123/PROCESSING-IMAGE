import cv2

cap = cv2.VideoCapture(0)  # hoặc 0 nếu dùng webcam

fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    fgmask = fgbg.apply(frame)

    cv2.imshow('Original', frame)
    cv2.imshow('MOG2 Foreground Mask', fgmask)

    if cv2.waitKey(30) & 0xFF == 27:  # ESC để dừng
        break

cap.release()
cv2.destroyAllWindows()
