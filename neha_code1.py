import cv2

def main():
    # Initialize video capture (0 = default webcam)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("❌ Cannot open camera")
        return

    fgbg = cv2.createBackgroundSubtractorMOG2(
        history=200,
        varThreshold=50,
        detectShadows=True
    )

    print("✅ Camera opened successfully!")
    print("Press 'q' to quit the window")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame")
            break

        fgmask = fgbg.apply(frame)
        fgmask = cv2.medianBlur(fgmask, 5)

        cv2.imshow('Original Frame', frame)
        cv2.imshow('Foreground Mask', fgmask)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Program ended.")

if __name__ == "__main__":   # ✅ Make sure these underscores are double!
    main()
