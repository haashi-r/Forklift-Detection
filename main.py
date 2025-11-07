# realtime_yolo_webcam_local.py

import cv2
from ultralytics import YOLO

# Load your trained model
model = YOLO("best.pt")  # Adjust path if needed

# Open the webcam (0 is default)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("🔍 Press 'q' to quit...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Run YOLO prediction
    results = model.predict(source=frame, conf=0.3, stream=True)

    # Plot boxes and labels on frame
    for r in results:
        annotated_frame = r.plot()

        # Display the frame
        cv2.imshow("YOLOv8 Webcam Inference", annotated_frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
