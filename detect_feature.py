import cv2

cap = cv2.VideoCapture(0)  # Hoặc đường dẫn video

# Đọc frame đầu
ret, frame = cap.read()

# Tạo MultiTracker
multi_tracker = cv2.legacy.MultiTracker_create()

# Chọn nhiều ROI (nhấn Enter sau khi chọn 1 ROI, ESC để kết thúc)
bboxes = cv2.selectROIs("Multi-Object Tracking", frame, showCrosshair=True)
cv2.destroyWindow("Multi-Object Tracking")

# Thêm từng tracker vào MultiTracker
for bbox in bboxes:
    tracker = cv2.TrackerCSRT_create()  # hoặc TrackerKCF_create()
    multi_tracker.add(tracker, frame, tuple(bbox))
    tracker = cv2.legacy.TrackerCSRT_create()


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    success, boxes = multi_tracker.update(frame)

    for i, newbox in enumerate(boxes):
        x, y, w, h = [int(v) for v in newbox]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"Obj {i+1}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow('Multi-Object Tracking', frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
