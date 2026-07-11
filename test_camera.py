import cv2

cap = cv2.VideoCapture("http://10.35.231.213:4747/video")

if cap.isOpened():
    print("✅ DroidCam connected successfully")
    ret, frame = cap.read()
    if ret:
        cv2.imshow("DroidCam Test", frame)
        cv2.waitKey(3000)
else:
    print("❌ Could not connect — check that DroidCam app is open on your phone")

cap.release()
cv2.destroyAllWindows()