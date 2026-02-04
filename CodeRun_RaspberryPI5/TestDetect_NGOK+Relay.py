import cv2
import numpy as np
import time
import threading
import tensorflow as tf
import os
###Import GPIOZERO For Control Relay###
from gpiozero import OutputDevice
import sys

RELAY_PINS = [17, 27, 22, 23]

# สร้าง List เก็บ Object ของ Relay
# active_high=False : ใช้สำหรับ Relay Module ทั่วไปที่เป็น Active Low (Low=ติด)
# initial_value=False : เริ่มต้นให้ปิดอยู่
relays = []
for pin in RELAY_PINS:
    r = OutputDevice(pin, active_high=True, initial_value=False)
    relays.append(r)

# [FIX 1] บังคับใช้ TCP (เสถียรกว่า UDP ข้อมูลมาครบแต่อาจดีเลย์นิดหน่อย ซึ่งดีกว่าภาพล้ม)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# ==========================================
# 0. คลาสสำหรับดึงภาพแยก Thread (Version: Auto Reconnect)
# ==========================================
class VideoCaptureAsync:
    def __init__(self, src=0):
        self.src = src
        self.cap = cv2.VideoCapture(self.src)
        self.ret, self.frame = self.cap.read()
        self.started = False
        self.read_lock = threading.Lock()
        self.reconnecting = False # ตัวแปรกันไม่ให้ Reconnect ซ้อนกัน

    def start(self):
        if self.started:
            return None
        self.started = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        return self

    def update(self):
        while self.started:
            # [FIX 2] เช็คสถานะการเชื่อมต่อตลอดเวลา
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    with self.read_lock:
                        self.ret = ret
                        self.frame = frame
                    time.sleep(0.001) # พัก CPU
                else:
                    # อ่านค่าไม่ได้ (สัญญาณหลุด) -> เข้าสู่กระบวนการต่อใหม่
                    self.reconnect()
            else:
                # กล้องเปิดไม่ติดแต่แรก -> ลองต่อใหม่
                self.reconnect()

    def reconnect(self):
        if self.reconnecting: return
        self.reconnecting = True
        
        # แจ้งเตือนสถานะ
        with self.read_lock:
            self.ret = False # บอก Main Loop ว่าตอนนี้ภาพไม่มีนะ
        
        print("\n[System] Signal lost... Attempting to reconnect...")
        
        # ปิดการเชื่อมต่อเดิม (ถ้ามี)
        try:
            self.cap.release()
        except: pass
        
        # วนลูปง้อกล้อง จนกว่าจะติด
        while self.started:
            try:
                time.sleep(2) # รอ 2 วินาทีก่อนต่อใหม่
                self.cap = cv2.VideoCapture(self.src)
                if self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret:
                        print("[System] Reconnected Successfully!")
                        with self.read_lock:
                            self.ret = True
                            self.frame = frame
                        self.reconnecting = False
                        break # ออกจากลูปการง้อ
            except Exception as e:
                print(f"[System] Reconnection failed: {e}")

    def read(self):
        with self.read_lock:
            # ถ้าไม่มีภาพ (กำลังต่อใหม่) ให้ส่ง None กลับไป
            if not self.ret or self.frame is None:
                return False, None
            frame = self.frame.copy()
            return self.ret, frame

    def stop(self):
        self.started = False
        self.thread.join()
        self.cap.release()

# ==========================================
# 1. ส่วนตั้งค่า (เหมือนเดิม)
# ==========================================
MODEL_PATH = 'Model.keras'
CLASS_NAMES = ['Empty', 'NG', 'OK']
CONFIDENCE_THRESHOLD = 80
SATURATION_FACTOR = 1
SKIP_FRAMES = 1
BOX_SIZE = 300
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480
# ใส่ IP กล้องของคุณที่นี่
#RTSP_URL = "rtsp://admin:p@ssw0rd@192.168.1.64:554/Streaming/Channels/102" 
RTSP_URL = "rtsp://admin:P@ssw0rdatc@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0" 

# ==========================================
# 2. เริ่มต้นระบบ
# ==========================================
print("Step 1/3: กำลังเปิดกล้อง (Opening Camera via Thread)...")
cap = VideoCaptureAsync(RTSP_URL).start()
time.sleep(1.0) 

print("Step 2/3: กำลังโหลด Library AI...")
# ... (ส่วน Loading Screen เหมือนเดิม) ...

print(f"Step 3/3: กำลังอ่านไฟล์โมเดล {MODEL_PATH}...")
try:
    # โหลดโมเดล
    model = tf.keras.models.load_model(MODEL_PATH)
    print(">>> พร้อมใช้งาน! (Ready)")
except Exception as e:
    print(f"Error loading model: {e}")
    cap.stop()
    cv2.destroyAllWindows()
    exit()

# ฟังก์ชันปรับสี (เหมือนเดิม)
def boost_saturation(img_bgr, factor):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s_boosted = np.clip(s.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    hsv_boosted = cv2.merge([h, s_boosted, v])
    return cv2.cvtColor(hsv_boosted, cv2.COLOR_HSV2RGB)

# ==========================================
# 3. Loop การทำงานหลัก
# ==========================================
frame_count = 0
last_status = "Waiting..."
last_color = (200, 200, 200)
last_conf = 0.0
last_ai_view = np.zeros((150, 150, 3), dtype=np.uint8)

#####
# 1. ตั้งชื่อโฟลเดอร์ที่จะเก็บรูป
folder_name = "NG_DETECTED"
# สร้างโฟลเดอร์ถ้ายังไม่มี
if not os.path.exists(folder_name):
    os.makedirs(folder_name)
    print(f"สร้างโฟลเดอร์: {folder_name}")
    # 3. คำนวณลำดับไฟล์เริ่มต้น

existing_files = os.listdir(folder_name)
img_counter = len(existing_files)
ng_captured_flag = False
while True:
    ret, frame = cap.read()
    
    # [FIX 3] ถ้าอ่านภาพไม่ได้ (เช่น กำลัง Reconnect อยู่) ให้ข้าม Loop นี้ไปก่อน อย่าเพิ่ง Error
    if not ret or frame is None:
        # อาจจะแสดงหน้าจอสีดำ หรือข้อความว่า "Connecting..."
        blank_screen = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH, 3), dtype=np.uint8)
        cv2.putText(blank_screen, "SIGNAL LOST - RECONNECTING...", (50, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow('Fast Inspection', blank_screen)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        time.sleep(0.1)
        continue

    # ... (โค้ด AI ส่วนที่เหลือเหมือนเดิมเป๊ะ) ...
    # 2. ปรับขนาดหน้าจอแสดงผล
    frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    h, w, _ = frame.shape
    x1, y1 = (w - BOX_SIZE) // 2, (h - BOX_SIZE) // 2
    x2, y2 = x1 + BOX_SIZE, y1 + BOX_SIZE
    
    if frame_count % SKIP_FRAMES == 0:
        roi = frame[y1:y2, x1:x2]
        if roi.size != 0:
            roi_small = cv2.resize(roi, (224, 224))
            roi_boosted = boost_saturation(roi_small, SATURATION_FACTOR)
            img_batch = np.expand_dims(roi_boosted, axis=0)
            
            predictions = model(img_batch, training=False).numpy()
            score = predictions[0]
            predicted_index = np.argmax(score)
            conf = np.max(score) * 100
            label = CLASS_NAMES[predicted_index]

            last_conf = conf
            last_ai_view = cv2.cvtColor(roi_boosted, cv2.COLOR_RGB2BGR)
            last_ai_view = cv2.resize(last_ai_view, (150, 150))

            if conf > CONFIDENCE_THRESHOLD:
                if "OK" in label:
                    last_color = (0, 255, 0)
                    last_status = f"{label}"
                    relays[0].off()
                    relays[1].off()
                    relays[2].off()
                    ng_captured_flag = False
                elif "NG" in label:
                    last_color = (0, 0, 255)
                    last_status = f"{label}"
                    relays[0].on()
                    relays[0].on()
                    relays[2].on()
                    #time.sleep(5.0)
                    #relays[0].off
                else:
                    last_color = (0, 255, 255)
                    last_status = f"{label}"
                    relays[2].off()
                    relays[0].off()
                    relays[1].off()
                    ng_captured_flag = False
            else:
                last_color = (0, 255, 255)
                last_status = f"CHECKING..."
                relays[2].off()
                relays[0].off()
                relays[1].off()
                ng_captured_flag = False

    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

    cv2.rectangle(frame, (x1, y1), (x2, y2), last_color, 3)
    cv2.putText(frame, last_status, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, last_color, 2)
    cv2.putText(frame, f"Conf: {last_conf:.1f}%", (x1, y2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, last_color, 2)

    try:
        frame[10:160, w-160:w-10] = last_ai_view
        cv2.putText(frame, "AI Input", (w-160, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    except: pass

    if last_status == "NG" and not ng_captured_flag:
        img_name = f"imgNG_{img_counter}.jpg"
        path = os.path.join(folder_name, img_name)
        
        # บันทึก frame ได้เลย เพราะตอนนี้ frame มีคำว่า NG แปะอยู่แล้ว
        cv2.imwrite(path, frame)
        print(f"บันทึกรูปภาพ: {img_name}")
        img_counter += 1
        ng_captured_flag = True


    cv2.imshow('Fast Inspection', frame)
    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.stop()
cv2.destroyAllWindows()