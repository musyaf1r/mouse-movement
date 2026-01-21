import sys
import io
import cv2
import mediapipe as mp
import time
import pyautogui

# Force UTF-8 encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# PyAutoGUI setup
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0
screen_width, screen_height = pyautogui.size()

# Initialize MediaPipe Hand Tracking
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Initialize webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# FPS counter
prev_time = 0

# Settings
show_landmarks = True
show_connections = True
show_finger_status = True
show_hud = True
fullscreen = True

# Window
window_name = 'Hand Tracking Premium'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

finger_names_id = ['Jempol', 'Telunjuk', 'Tengah', 'Manis', 'Kelingking']

print("=" * 60)
print("HAND TRACKING PREMIUM - Updated Mouse Control")
print("=" * 60)
print("Kontrol:")
print("  Q / ESC - Keluar")
print("  F - Toggle Fullscreen")
print("  H - Toggle HUD")
print("  L - Toggle Landmarks")
print("  C - Toggle Connections")
print("  S - Toggle Finger Status")
print("=" * 60)

def count_fingers(hand_landmarks, handedness):
    fingers = []
    landmarks = hand_landmarks.landmark
    
    # Thumb
    if handedness == "Right":
        fingers.append(1 if landmarks[4].x < landmarks[3].x else 0)
    else:
        fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)
    
    # Other fingers
    for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        fingers.append(1 if landmarks[tip].y < landmarks[pip].y else 0)
    
    return fingers

def draw_hand_info(frame, hand_landmarks, handedness, hand_id, w, h):
    fingers = count_fingers(hand_landmarks, handedness)
    finger_count = sum(fingers)
    
    wrist = hand_landmarks.landmark[0]
    x_pos = int(wrist.x * w)
    y_pos = int(wrist.y * h)
    
    panel_width = 280
    panel_height = 200
    panel_x = x_pos - 50
    panel_y = y_pos - 240
    
    if panel_x < 0: panel_x = 10
    if panel_x + panel_width > w: panel_x = w - panel_width - 10
    if panel_y < 0: panel_y = 10
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 255, 255), 2)
    
    y_offset = panel_y + 30
    hand_color = (0, 255, 0) if handedness == "Right" else (255, 100, 255)
    cv2.putText(frame, f'HAND #{hand_id} - {handedness.upper()}', (panel_x + 8, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hand_color, 2)
    
    y_offset += 35
    cv2.putText(frame, f'Fingers Up: {finger_count}', (panel_x + 8, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    if show_finger_status:
        y_offset += 30
        for i, (name_id, status) in enumerate(zip(finger_names_id, fingers)):
            color = (0, 255, 0) if status == 1 else (0, 0, 255)
            status_text = "UP" if status == 1 else "DOWN"
            cv2.putText(frame, f'{name_id}: {status_text}', (panel_x + 8, y_offset + (i * 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return frame, finger_count

# Smoothing variables
prev_x, prev_y = screen_width // 2, screen_height // 2

# Action indicator
current_action = ""
action_start_time = 0
ACTION_DISPLAY_DURATION = 1.2

with mp_hands.Hands(
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=2) as hands:
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Tidak dapat membaca frame dari webcam")
            break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        right_hand = None
        left_hand = None
        current_action = ""
        triggered = False
        
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handedness.classification[0].label
                fingers = count_fingers(hand_landmarks, label)
                finger_count = sum(fingers)
                
                if show_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks,
                        mp_hands.HAND_CONNECTIONS if show_connections else None,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style())
                
                if label == "Right":
                    right_hand = {"landmarks": hand_landmarks, "count": finger_count}
                elif label == "Left":
                    left_hand = {"landmarks": hand_landmarks, "count": finger_count}
        
        # === MOUSE CONTROL LOGIC (Updated) ===
        if right_hand:
            count = right_hand["count"]
            if count == 5:
                # Gerak kursor
                tip = right_hand["landmarks"].landmark[8]
                x_raw = tip.x * screen_width
                y_raw = tip.y * screen_height
                
                dx = (x_raw - prev_x) * 1.5
                dy = (y_raw - prev_y) * 1.5
                new_x = max(0, min(screen_width - 1, prev_x + dx))
                new_y = max(0, min(screen_height - 1, prev_y + dy))
                
                pyautogui.moveTo(new_x, new_y, duration=0.05)
                prev_x, prev_y = new_x, new_y
                current_action = "🖱️ Moving Cursor"
                triggered = True
                
            elif count == 1:
                # Klik kiri saat hanya 1 jari terangkat
                pyautogui.click()
                current_action = "👆 LEFT CLICK"
                triggered = True
                time.sleep(0.3)
                
            elif count == 2:
                # Scroll down (2x speed)
                pyautogui.scroll(-4)
                current_action = "⬇️ SCROLL DOWN"
                triggered = True
                time.sleep(0.15)
        
        if left_hand and left_hand["count"] == 2:
            # Scroll up (2x speed)
            pyautogui.scroll(4)
            current_action = "⬆️ SCROLL UP"
            triggered = True
            time.sleep(0.15)
        
        if triggered:
            action_start_time = curr_time
        
        # === INDICATOR AKSI ===
        if curr_time - action_start_time < ACTION_DISPLAY_DURATION:
            text_size = cv2.getTextSize(current_action, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
            text_x = w - text_size[0] - 20
            text_y = 50
            cv2.rectangle(frame, (text_x - 10, 10), (w - 10, 70), (0, 0, 0), -1)
            cv2.rectangle(frame, (text_x - 10, 10), (w - 10, 70), (0, 255, 255), 2)
            cv2.putText(frame, current_action, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        # === HUD ===
        if show_hud:
            hud_w, hud_h = 450, 180
            cv2.rectangle(frame, (0, 0), (hud_w, hud_h), (0, 0, 0), -1)
            cv2.rectangle(frame, (0, 0), (hud_w, hud_h), (0, 255, 255), 3)
            cv2.putText(frame, 'HAND MOUSE CONTROL', (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(frame, f'FPS: {int(fps)}', (12, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            num_hands = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
            cv2.putText(frame, f'Hands: {num_hands}', (12, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            features = f"L:{show_landmarks} C:{show_connections} S:{show_finger_status}"
            cv2.putText(frame, features, (12, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        # Bottom bar
        bar_h = 70
        cv2.rectangle(frame, (0, h - bar_h), (w, h), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, h - bar_h), (w, h), (0, 255, 255), 2)
        cv2.putText(frame, "Q/ESC: Quit | F: Fullscreen | H: HUD | L/C/S: Toggle", (12, h - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow(window_name, frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('f'):
            fullscreen = not fullscreen
            if fullscreen:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                print("✓ Fullscreen: ON")
            else:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 1280, 720)
                print("✓ Fullscreen: OFF")
        elif key == ord('h'):
            show_hud = not show_hud
            print(f"✓ HUD: {'ON' if show_hud else 'OFF'}")
        elif key == ord('l'):
            show_landmarks = not show_landmarks
            print(f"✓ Landmarks: {'ON' if show_landmarks else 'OFF'}")
        elif key == ord('c'):
            show_connections = not show_connections
            print(f"✓ Connections: {'ON' if show_connections else 'OFF'}")
        elif key == ord('s'):
            show_finger_status = not show_finger_status
            print(f"✓ Finger Status: {'ON' if show_finger_status else 'OFF'}")

cap.release()
cv2.destroyAllWindows()
print("\n✓ Program selesai!")