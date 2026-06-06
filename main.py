import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# ── PyAutoGUI settings ───────────────────────────────────────────────
pyautogui.FAILSAFE = True          # move mouse to corner to abort
pyautogui.PAUSE = 0                # no built-in pause between calls
screen_w, screen_h = pyautogui.size()

# ── MediaPipe Tasks API setup ────────────────────────────────────────
BaseOptions       = mp.tasks.BaseOptions
FaceLandmarker    = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOpts = mp.tasks.vision.FaceLandmarkerOptions
RunningMode       = mp.tasks.vision.RunningMode

MODEL_PATH = "face_landmarker.task"

options = FaceLandmarkerOpts(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
)

# ── Landmark Indices ─────────────────────────────────────────────────
# Iris centres (available with the face_landmarker model)
LEFT_IRIS  = 468
RIGHT_IRIS = 473

# Eye contour points used for Eye‑Aspect‑Ratio (EAR)
LEFT_UPPER  = 159;  LEFT_LOWER  = 145
LEFT_INNER  = 133;  LEFT_OUTER  = 33

RIGHT_UPPER = 386;  RIGHT_LOWER = 374
RIGHT_INNER = 362;  RIGHT_OUTER = 263

# Full eye contour indices (for bounding-box calculation)
LEFT_EYE_CONTOUR  = [33, 7, 163, 144, 145, 153, 154, 155, 133,
                     246, 161, 160, 159, 158, 157, 173]
RIGHT_EYE_CONTOUR = [263, 249, 390, 373, 374, 380, 381, 382, 362,
                     466, 388, 387, 386, 385, 384, 398]

# ── Tunable parameters ───────────────────────────────────────────────
SMOOTHING       = 6        # higher = smoother but slower cursor
BLINK_THRESHOLD = 0.20     # EAR below this counts as a blink
COOLDOWN        = 0.8      # seconds between allowed clicks
SENSITIVITY     = 2.5      # how much eye movement is amplified
DETECT_WIDTH    = 640      # resize input to this width for faster detection

# ── State variables ──────────────────────────────────────────────────
prev_x, prev_y     = screen_w / 2, screen_h / 2
left_click_time     = 0.0
right_click_time    = 0.0


def get_ear(landmarks, upper_idx, lower_idx, inner_idx, outer_idx,
            img_w, img_h):
    """Return the Eye Aspect Ratio (vertical / horizontal)."""
    u = np.array([landmarks[upper_idx].x * img_w,
                  landmarks[upper_idx].y * img_h])
    l = np.array([landmarks[lower_idx].x * img_w,
                  landmarks[lower_idx].y * img_h])
    i = np.array([landmarks[inner_idx].x * img_w,
                  landmarks[inner_idx].y * img_h])
    o = np.array([landmarks[outer_idx].x * img_w,
                  landmarks[outer_idx].y * img_h])

    vert  = np.linalg.norm(u - l)
    horiz = np.linalg.norm(i - o)
    return vert / horiz if horiz != 0 else 0.0


def get_iris_relative_position(landmarks, iris_idx, contour_indices):
    """
    Return (rx, ry) in [0, 1] representing where the iris centre
    sits inside the eye-socket bounding box.

    0.0 = left / top edge of the eye
    0.5 = centre of the eye
    1.0 = right / bottom edge of the eye

    Because this is *relative* to the eye socket, head movement is
    cancelled out — only the iris direction matters.
    """
    xs = [landmarks[i].x for i in contour_indices]
    ys = [landmarks[i].y for i in contour_indices]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    eye_w = x_max - x_min
    eye_h = y_max - y_min

    if eye_w == 0 or eye_h == 0:
        return 0.5, 0.5

    iris_x = landmarks[iris_idx].x
    iris_y = landmarks[iris_idx].y

    rx = (iris_x - x_min) / eye_w
    ry = (iris_y - y_min) / eye_h

    return np.clip(rx, 0.0, 1.0), np.clip(ry, 0.0, 1.0)


def main():
    global prev_x, prev_y, left_click_time, right_click_time

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Eyeball Cursor started!")
    print("  • Look around with your EYES to move the cursor")
    print("  • Head movement is ignored — only gaze matters")
    print("  • Blink LEFT  eye → Left Click")
    print("  • Blink RIGHT eye → Right Click")
    print("  • Press 'q' to quit")

    frame_count = 0

    with FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = cap.read()
            if not success:
                break

            # Flip horizontally for natural (selfie) view
            frame = cv2.flip(frame, 1)
            img_h, img_w, _ = frame.shape

            # Convert BGR → RGB. Optionally downscale for faster detection
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            proc_rgb = rgb_frame
            if img_w > DETECT_WIDTH:
                scale = DETECT_WIDTH / img_w
                proc_h = int(img_h * scale)
                proc_rgb = cv2.resize(rgb_frame, (DETECT_WIDTH, proc_h))

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=proc_rgb)

            # Monotonically increasing timestamp in ms
            timestamp_ms = int(frame_count * 1000 / 30)   # assume ~30 fps
            frame_count += 1

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]  # first face

                # ── CURSOR MOVEMENT (full-frame mapping, higher sensitivity) ─
                # Use iris normalized coordinates across the whole camera
                # frame so the cursor can reach the full screen area. This
                # produces a more sensitive mapping and uses the visible
                # coordinates from the camera directly.

                # Raw iris normalized positions (0..1) from the model
                iris_l_x = landmarks[LEFT_IRIS].x
                iris_l_y = landmarks[LEFT_IRIS].y
                iris_r_x = landmarks[RIGHT_IRIS].x
                iris_r_y = landmarks[RIGHT_IRIS].y

                # Average both irises for stability
                iris_x = (iris_l_x + iris_r_x) / 2.0
                iris_y = (iris_l_y + iris_r_y) / 2.0

                # Debug text: show normalized iris position
                cv2.putText(frame, f"Iris: ({iris_x:.2f}, {iris_y:.2f})",
                            (10, img_h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)

                # Amplify offset from centre with sensitivity so small eye
                # movements translate to larger cursor movement on screen.
                offset_x = (iris_x - 0.5) * SENSITIVITY
                offset_y = (iris_y - 0.5) * SENSITIVITY

                target_x = (0.5 + offset_x) * screen_w
                target_y = (0.5 + offset_y) * screen_h

                # Clamp to screen bounds
                target_x = float(np.clip(target_x, 0, screen_w - 1))
                target_y = float(np.clip(target_y, 0, screen_h - 1))

                # Adaptive smoothing: reduce smoothing when movement is large
                dx = abs(target_x - prev_x)
                dy = abs(target_y - prev_y)
                movement_mag = max(dx, dy)

                # If movement is large, respond faster (smaller smoothing divisor)
                adaptive_smooth = SMOOTHING
                if movement_mag > 80:
                    adaptive_smooth = max(2, SMOOTHING // 2)
                elif movement_mag > 30:
                    adaptive_smooth = max(3, int(SMOOTHING // 1.5))

                smooth_x = prev_x + (target_x - prev_x) / adaptive_smooth
                smooth_y = prev_y + (target_y - prev_y) / adaptive_smooth

                try:
                    pyautogui.moveTo(smooth_x, smooth_y)
                except pyautogui.FailSafeException:
                    pass

                prev_x, prev_y = smooth_x, smooth_y

                # ── BLINK DETECTION ──────────────────────────────
                now = time.time()

                left_ear  = get_ear(landmarks,
                                    LEFT_UPPER,  LEFT_LOWER,
                                    LEFT_INNER,  LEFT_OUTER,
                                    img_w, img_h)
                right_ear = get_ear(landmarks,
                                    RIGHT_UPPER, RIGHT_LOWER,
                                    RIGHT_INNER, RIGHT_OUTER,
                                    img_w, img_h)

                # Debug text
                cv2.putText(frame, f"L EAR: {left_ear:.2f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 200, 0), 2)
                cv2.putText(frame, f"R EAR: {right_ear:.2f}",
                            (img_w - 180, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 200, 0), 2)

                # Left blink  →  left click  (only if right eye is open)
                if (left_ear < BLINK_THRESHOLD
                        and right_ear > BLINK_THRESHOLD
                        and now - left_click_time > COOLDOWN):
                    pyautogui.click(button='left')
                    print("Left Click!")
                    cv2.putText(frame, "LEFT CLICK", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,
                                (0, 0, 255), 3)
                    left_click_time = now

                # Right blink →  right click (only if left eye is open)
                elif (right_ear < BLINK_THRESHOLD
                      and left_ear > BLINK_THRESHOLD
                      and now - right_click_time > COOLDOWN):
                    pyautogui.click(button='right')
                    print("Right Click!")
                    cv2.putText(frame, "RIGHT CLICK",
                                (img_w - 250, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1,
                                (0, 0, 255), 3)
                    right_click_time = now

            # Show the feed
            cv2.imshow("Eyeball Cursor", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Eyeball Cursor stopped.")


if __name__ == "__main__":
    main()
