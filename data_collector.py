import cv2
import numpy as np
from core_knn import CustomKNN

cap = cv2.VideoCapture(0)
trajectory = [] 
X_data = []     
y_data = []     

print("=== CHẾ ĐỘ THU THẬP DỮ LIỆU: NHẬN DIỆN NGÓN TAY (V3 - FROM SCRATCH) ===")
print("Hướng dẫn: Xòe tay để nhìn thấy khung xương AI tự vẽ. Nắm tay để ẩn.")
print("Bấm 'l' (Left) hoặc 'r' (Right) ngay sau khi vuốt để gán nhãn. 'q' để Lưu.")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    
    # 1. XỬ LÝ MÀU DA
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 20, 70]), np.array([20, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) > 10000:
            # 2. TÌM TÂM LÒNG BÀN TAY (DISTANCE TRANSFORM)
            x, y, w, h = cv2.boundingRect(cnt)
            dist_transform = cv2.distanceTransform(mask[y:y+h, x:x+w], cv2.DIST_L2, 5)
            _, max_val, _, max_loc = cv2.minMaxLoc(dist_transform)
            cx, cy = max_loc[0] + x, max_loc[1] + y
            palm_radius = int(max_val)

            # 3. NHẬN DIỆN NGÓN TAY (CONVEX HULL & DEFECTS)
            hull = cv2.convexHull(cnt, returnPoints=False)
            defects = cv2.convexityDefects(cnt, hull)
            
            finger_tips = []
            if defects is not None:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(cnt[s][0])
                    end = tuple(cnt[e][0])
                    far = tuple(cnt[f][0])
                    
                    # Tính góc giữa các ngón tay để lọc nhiễu
                    a = np.linalg.norm(np.array(end) - np.array(start))
                    b = np.linalg.norm(np.array(far) - np.array(start))
                    c = np.linalg.norm(np.array(end) - np.array(far))
                    angle = np.arccos((b**2 + c**2 - a**2) / (2*b*c)) * 180 / np.pi
                    
                    # Lọc: Nếu là kẽ hở thật sự (góc < 90 và nằm xa tâm)
                    if angle <= 90 and d > 12000:
                        # Kiểm tra xem điểm 'start' (đỉnh) có phải là ngón tay không
                        dist_to_palm = np.linalg.norm(np.array(start) - np.array((cx, cy)))
                        if dist_to_palm > palm_radius * 1.5:
                            if not any(np.linalg.norm(np.array(start) - np.array(pt)) < 30 for pt in finger_tips):
                                finger_tips.append(start)
                                
                # Thêm ngón út hoặc ngón cái thường bị sót
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    end = tuple(cnt[e][0])
                    dist_to_palm = np.linalg.norm(np.array(end) - np.array((cx, cy)))
                    if dist_to_palm > palm_radius * 1.8:
                        if not any(np.linalg.norm(np.array(end) - np.array(pt)) < 30 for pt in finger_tips):
                            finger_tips.append(end)

            # 4. VẼ KHUNG XƯƠNG (SKELETON LOOK)
            cv2.circle(frame, (cx, cy), palm_radius, (255, 0, 255), 2)
            cv2.circle(frame, (cx, cy), 7, (0, 0, 255), -1)
            
            for tip in finger_tips:
                # Vẽ đường từ tâm đến đầu ngón tay
                cv2.line(frame, (cx, cy), tip, (0, 255, 255), 2)
                cv2.circle(frame, (tip), 10, (0, 255, 0), -1)
            
            cv2.putText(frame, f"Fingers: {len(finger_tips)}", (cx-50, cy-70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # LOGIC QUỸ ĐẠO (Chỉ tracking khi xòe tay)
            if len(finger_tips) >= 3:
                trajectory.append((cx, cy))
                if len(trajectory) > 30: trajectory.pop(0)
            else:
                trajectory.clear()

    # VẼ QUỸ ĐẠO VÀ CHỈ BÁO
    dx = 0
    if len(trajectory) >= 10:
        dx = trajectory[-1][0] - trajectory[0][0]
        cv2.arrowedLine(frame, (frame.shape[1]//2, frame.shape[0]-50), 
                        (frame.shape[1]//2 + int(dx/2), frame.shape[0]-50), (255, 255, 0), 5)
    
    for i in range(1, len(trajectory)):
        cv2.line(frame, trajectory[i-1], trajectory[i], (255, 255, 0), 3)
            
    cv2.imshow("Hand Skeleton Collector (No Libs)", frame)
    key = cv2.waitKey(1) & 0xFF
    
    if key in [ord('l'), ord('r')] and len(trajectory) >= 10:
        delta_x = trajectory[-1][0] - trajectory[0][0]
        delta_y = trajectory[-1][1] - trajectory[0][1]
        label = "Left" if key == ord('l') else "Right"
        X_data.append([delta_x, delta_y])
        y_data.append(label)
        print(f"✅ Đã lưu mẫu {label}: dx={delta_x}")
        trajectory.clear()
        
    elif key == ord('q'):
        if X_data:
            knn = CustomKNN(); knn.fit(X_data, y_data); knn.save_model()
            print(f"🚀 Hoàn tất! Đã lưu {len(X_data)} mẫu.")
        break

cap.release(); cv2.destroyAllWindows()