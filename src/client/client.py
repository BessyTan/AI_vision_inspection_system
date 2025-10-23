import cv2
import requests

SERVER_URL = "http://localhost:8000/predict"

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    _, buffer = cv2.imencode(".jpg", frame)
    response = requests.post(SERVER_URL, files={"file": ("frame.jpg", buffer.tobytes(), "image/jpeg")})
    prediction = response.json()["prediction"]

    color = (0, 255, 0) if prediction == "No Defect" else (0, 0, 255)
    cv2.putText(frame, prediction, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("AI Vision Client", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
