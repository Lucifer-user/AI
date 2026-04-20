import cv2
import numpy as np
import pyautogui
import time
from core_knn import CustomKNN

knn = CustomKNN(k=3)
if not knn.load_model():
    print("Chưa có file data! Chạy data_collector.py trước.")
    exit()

cap = cv2.VideoCapture(0)
trajectory = []
last_action_time = 0
cooldown = 1.0 # Thời gian nghỉ giữa các lần chuyển Slide
feedback_text = ""
feedback_expiry = 0
lost_frames = 0
MAX_LOST_FRAMES = 5 # Cho phép mất dấu 5 khung hình trước khi xóa vết

print("=== BỘ ĐIỀU KHIỂN SLIDE SIÊU NHẠY (OPTIMIZED) ===")
print("Hướng dẫn: Xòe tay và vuốt (không cần nắm tay quá vội, hệ thống sẽ tự nhận diện).")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    h_frame, w_frame = frame.shape[:2]
    
    # 1. XỬ LÝ MÀU DA & LỌC NHIỄU
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    hand_in_frame = False
    
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) > 8000:
            hand_in_frame = True
            lost_frames = 0 # Reset đếm mất dấu
            
            # TÌM TÂM LÒNG BÀN TAY (Distance Transform)
            x, y, w, h = cv2.boundingRect(cnt)
            dist_transform = cv2.distanceTransform(mask[y:y+h, x:x+w], cv2.DIST_L2, 5)
            _, max_val, _, max_loc = cv2.minMaxLoc(dist_transform)
            cx, cy = max_loc[0] + x, max_loc[1] + y
            palm_radius = int(max_val)

            # KIỂM TRA XÒE TAY (Landmarks skeletal)
            hull = cv2.convexHull(cnt, returnPoints=False)
            defects = cv2.convexityDefects(cnt, hull)
            fingers = 0
            if defects is not None:
                for i in range(defects.shape[0]):
                    s,e,f,d = defects[i,0]
                    far = tuple(cnt[f][0])
                    if d > 12000: fingers += 1
            
            is_open_hand = fingers >= 2
            
            # CHỈ TRACKING KHI XÒE TAY
            if is_open_hand:
                trajectory.append((cx, cy))
                if len(trajectory) > 30: trajectory.pop(0)
                # Vẽ khung xương ảo
                cv2.circle(frame, (cx, cy), palm_radius, (255, 0, 255), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
            
            # TỰ ĐỘNG TRIGGER KHI ĐANG VUỐT MÀ NẮM TAY (HOẶC VUỐT ĐỦ XA)
            current_time = time.time()
            if len(trajectory) >= 7 and (current_time - last_action_time) > cooldown:
                dx = trajectory[-1][0] - trajectory[0][0]
                dy = trajectory[-1][1] - trajectory[0][1]
                
                # TRIGGER KHI: Vuốt đủ xa (>100) VÀ (Nắm tay lại HOẶC Vuốt cực xa >200)
                if abs(dx) > 100 and abs(dx) > abs(dy) * 1.5:
                    if not is_open_hand or abs(dx) > 220:
                        prediction = knn.predict([dx, dy])
                        if prediction == "Left":
                            feedback_text = "LUI SLIDE (<<)"
                            pyautogui.press('left')
                        elif prediction == "Right":
                            feedback_text = "TIEN SLIDE (>>)"
                            pyautogui.press('right')
                        
                        last_action_time = current_time
                        feedback_expiry = current_time + 0.8
                        trajectory.clear()

    # XỬ LÝ KHI MẤT DẤU BÀN TAY
    if not hand_in_frame:
        lost_frames += 1
        if lost_frames > MAX_LOST_FRAMES:
            trajectory.clear() # Chỉ xóa khi thực sự mất dấu lâu

    # HIỂN THỊ FEEDBACK & TIẾN TRÌNH VUỐT
    if time.time() < feedback_expiry:
        cv2.putText(frame, feedback_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
    
    # Vẽ thanh tiến trình quét (Visual Progress)
    if len(trajectory) >= 2:
        dx_current = abs(trajectory[-1][0] - trajectory[0][0])
        bar_width = int(min(dx_current, 200) * 2) 
        cv2.rectangle(frame, (w_frame//2 - 200, 20), (w_frame//2 - 200 + bar_width, 40), (255, 255, 0), -1)
        cv2.rectangle(frame, (w_frame//2 - 200, 20), (w_frame//2 + 200, 40), (200, 200, 200), 2)

    for i in range(1, len(trajectory)):
        cv2.line(frame, trajectory[i-1], trajectory[i], (255, 255, 0), 3)

    cv2.imshow("Optimized Sensitive Controller", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release(); cv2.destroyAllWindows()