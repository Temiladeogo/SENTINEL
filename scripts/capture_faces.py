"""Capture face images for training the recognizer."""

import argparse
import time
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="Person name/label")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()

    out_dir = Path("data/faces") / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    saved = 0

    print(f"Capturing {args.count} images for '{args.label}'. Press 's' to save, 'q' to quit.")

    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        display = frame.copy()
        for x, y, w, h in faces:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(display, f"Saved: {saved}/{args.count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Capture Faces", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s") and len(faces) > 0:
            x, y, w, h = faces[0]
            face_img = gray[y : y + h, x : x + w]
            path = out_dir / f"{args.label}_{saved:03d}.jpg"
            cv2.imwrite(str(path), face_img)
            saved += 1
            time.sleep(0.2)

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} images to {out_dir}")


if __name__ == "__main__":
    main()
