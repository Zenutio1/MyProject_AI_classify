import cv2
import numpy as np
import time
import threading
import tensorflow as tf
import os
import sys
import requests
from datetime import datetime  # [NEW] เพิ่ม Library จัดการเวลา

# ==============================================================================
# [MOCK GPIO] ส่วนจำลอง GPIO สำหรับ PC
# ==============================================================================
class MockOutputDevice:
    def __init__(self, pin, active_high=True, initial_value=False):
        self.pin = pin
        self.state = initial_value
        print(f"[MOCK-GPIO] Init Pin {pin}")

    def on(self):
        if not self.state:
            self.state = True
            print(f"✅ [RELAY {self.pin}] ON")

    def off(self):
        if self.state:
            self.state = False
            print(f"❌ [RELAY {self.pin}] OFF")

mock_button_pressed = False 

# ==============================================================================
# [USER CONFIGURATION] ตั้งค่า
# ==============================================================================

# 1. ตั้งค่า Discord และ ชื่อเครื่องจักร
DISCORD_WEBHOOK_URL = "https://discord.com/api/webhooks/1467707844513108085/-EMlIGZKF-FYfHtkpjyu6Wsi3Y1JtRcePiaE1BvQMfkoSMGN_XKBf8ORTvasl9KEHRZK" 
MACHINE_NAME = "S09"  # [NEW] ชื่อเครื่องจักร

# 2. แหล่งภาพ (0 = Webcam)
RTSP_URL = 0 
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# 3. ความแม่นยำ
CONFIDENCE_THRESHOLD = 80

# 4. เวลาหน่วงรอให้นิ่ง
REQUIRED_STABLE_TIME = 0.5 

# 5. ตั้งค่าการบันทึกภาพ
SAVE_CONFIG = { "OK": False, "NG": True, "Empty": False }

# 6. โฟลเดอร์เก็บข้อมูล
BASE_OUTPUT_FOLDER = "PC_TEST_LOGS"
MODEL_PATH = 'ModelTEST50.keras'
TFLITE_PATH = 'ModelTEST50.tflite'

# ==============================================================================
# [DISCORD FUNCTION]
# ==============================================================================
def send_discord_thread(webhook_url, image_path, message):
    try:
        if "http" not in webhook_url: 
            print(" [Discord] Skip: No URL provided"); return
        with open(image_path, 'rb') as f:
            file_data = {'file': (image_path, f, 'image/jpeg')}
            payload = {'content': message}
            requests.post(webhook_url, data=payload, files=file_data)
            print(f" [Discord] Sent: {os.path.basename(image_path)}")
    except Exception as e:
        print(f" [Discord] Error: {e}")

# [EDIT] แก้ไขให้รับ msg โดยตรง
def trigger_discord_alert(image_path, msg):
    t = threading.Thread(target=send_discord_thread, args=(DISCORD_WEBHOOK_URL, image_path, msg))
    t.start()

# ==============================================================================
# [SYSTEM INIT]
# ==============================================================================

# GPIO Setup (Mock)
RELAY_PINS = [17, 27, 22, 23] # OK, NG, Wait, Extra
relays = []

try:
    for pin in RELAY_PINS:
        r = MockOutputDevice(pin)
        relays.append(r)
    print("[INIT] Mock GPIO Setup Complete.")
except Exception as e:
    print(f"[WARN] GPIO Error: {e}")

# Folder Setup
if not os.path.exists(BASE_OUTPUT_FOLDER): os.makedirs(BASE_OUTPUT_FOLDER)
for c, s in SAVE_CONFIG.items():
    if s and not os.path.exists(os.path.join(BASE_OUTPUT_FOLDER, c)):
        os.makedirs(os.path.join(BASE_OUTPUT_FOLDER, c))

# ==============================================================================
# [CORE CLASS] Camera
# ==============================================================================
class VideoCaptureAsync:
    def __init__(self, src=0):
        self.src = src
        self.cap = cv2.VideoCapture(self.src)
        self.ret, self.frame = self.cap.read()
        self.started = False
        self.read_lock = threading.Lock()
        self.reconnecting = False

    def start(self):
        if self.started: return None
        self.started = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        return self

    def update(self):
        while self.started:
            if self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    with self.read_lock:
                        self.ret = ret
                        self.frame = frame
                    time.sleep(0.001)
                else:
                    self.reconnect()
            else:
                self.reconnect()

    def reconnect(self):
        if self.reconnecting: return
        self.reconnecting = True
        try: self.cap.release()
        except: pass
        while self.started:
            try:
                time.sleep(1)
                self.cap = cv2.VideoCapture(self.src)
                if self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret:
                        with self.read_lock:
                            self.ret = True
                            self.frame = frame
                        self.reconnecting = False
                        break
            except: pass

    def read(self):
        with self.read_lock:
            if not self.ret or self.frame is None: return False, None
            return self.ret, self.frame.copy()

    def stop(self):
        self.started = False
        self.thread.join()
        self.cap.release()

# ==============================================================================
# [MAIN PROCESS]
# ==============================================================================

# 1. Load Model
print(">>> System Starting...")
CLASS_NAMES = ['Empty', 'NG', 'OK']
interpreter = None
USE_REAL_MODEL = False 

if os.path.exists(MODEL_PATH) or os.path.exists(TFLITE_PATH):
    USE_REAL_MODEL = True
    try:
        if not os.path.exists(TFLITE_PATH):
            print(f">>> Converting {MODEL_PATH} to TFLite...")
            keras_model = tf.keras.models.load_model(MODEL_PATH)
            converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
            tflite_model = converter.convert()
            with open(TFLITE_PATH, 'wb') as f: f.write(tflite_model)
            del keras_model
            tf.keras.backend.clear_session()

        interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        print(">>> AI Model Loaded Successfully.")
    except Exception as e:
        print(f"!!! Model Error: {e}")
        sys.exit()
else:
    print("!!! WARNING: Model file not found. Running in DUMMY MODE.")
    print("!!! (กด 'n' เพื่อจำลอง NG, กด 'o' เพื่อจำลอง OK)")

# 2. Start Camera
cap = VideoCaptureAsync(RTSP_URL).start()
time.sleep(1.0)

# 3. Parameters
BOX_SIZE = 300
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480
#DISPLAY_WIDTH = 1360
#DISPLAY_HEIGHT = 760
SATURATION_FACTOR = 1

stable_start_time = None
capture_done = False
empty_saved = False
current_status = "Waiting..."
current_color = (200, 200, 200)
alarm_locked = False 
dummy_override_label = None 

def boost_saturation(img, factor):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2RGB)

print(">>> Controls: 'r'=Reset Alarm, 'q'=Quit")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        time.sleep(0.1); continue

    # [PC INPUT]
    key = cv2.waitKey(1) & 0xFF
    if key == ord('r'): 
        mock_button_pressed = True
    else: mock_button_pressed = False

    if key == ord('n'): dummy_override_label = "NG"
    elif key == ord('o'): dummy_override_label = "OK"
    elif key == ord('c'): dummy_override_label = None 

    # Logic Reset
    if mock_button_pressed and alarm_locked:
        print(" [PC] KEYBOARD 'r' PRESSED -> RESET SYSTEM")
        alarm_locked = False
        current_status = "RESET"
        relays[1].off() 
        time.sleep(0.5)

    frame_disp = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    h, w, _ = frame_disp.shape
    x1, y1 = max(0, (w - BOX_SIZE) // 2), max(0, (h - BOX_SIZE) // 2)
    x2, y2 = min(w, x1 + BOX_SIZE), min(h, y1 + BOX_SIZE)

    # ------------------ AI PROCESS ------------------
    raw_label = "Empty"
    raw_conf = 0.0

    if USE_REAL_MODEL:
        roi = frame_disp[y1:y2, x1:x2]
        if roi.shape[0] > 0 and roi.shape[1] > 0:
            roi_resized = cv2.resize(roi, (224, 224)) 
            roi_boosted = boost_saturation(roi_resized, SATURATION_FACTOR)
            img_batch = np.expand_dims(roi_boosted, axis=0)
            if input_details[0]['dtype'] == np.float32: img_batch = img_batch.astype(np.float32)
            
            interpreter.set_tensor(input_details[0]['index'], img_batch)
            interpreter.invoke()
            predictions = interpreter.get_tensor(output_details[0]['index'])
            
            score = predictions[0]
            idx = np.argmax(score)
            raw_conf = np.max(score) * 100
            
            if raw_conf > CONFIDENCE_THRESHOLD:
                raw_label = CLASS_NAMES[idx]
    
    if dummy_override_label:
        raw_label = dummy_override_label
        raw_conf = 99.9

    # ------------------ LOGIC CONTROL ------------------
    if alarm_locked:
        current_status = "ALARM LOCKED"
        current_color = (0, 0, 255)
        
        overlay = frame_disp.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0,0,100), -1)
        cv2.addWeighted(overlay, 0.4, frame_disp, 0.6, 0, frame_disp)
        
        cv2.putText(frame_disp, "NG DETECTED!", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4)
        cv2.putText(frame_disp, "PRESS 'r' TO RESET", (50, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    else:
        if raw_label in ["NG", "OK"]:
            empty_saved = False
            if stable_start_time is None: stable_start_time = time.time()
            else:
                elapsed = time.time() - stable_start_time
                prog = min(elapsed / REQUIRED_STABLE_TIME, 1.0)
                bar_len = int((x2-x1) * prog)
                cv2.rectangle(frame_disp, (x1, y2+15), (x1+bar_len, y2+25), (0, 255, 255), -1)

                if elapsed >= REQUIRED_STABLE_TIME:
                    current_status = raw_label
                    try:
                        if "OK" in raw_label:
                            current_color = (0, 255, 0)
                            relays[0].on(); relays[1].off(); relays[2].off()
                        elif "NG" in raw_label:
                            current_color = (0, 0, 255)
                            relays[1].on(); relays[0].off(); relays[2].off()
                            alarm_locked = True
                            print(" [PC] ALARM TRIGGERED!")
                    except: pass
                    
                    if not capture_done and SAVE_CONFIG.get(raw_label, False):
                        ts = time.strftime('%Y%m%d_%H%M%S')
                        fname = f"{raw_label}_{ts}.jpg"
                        path = os.path.join(BASE_OUTPUT_FOLDER, raw_label, fname)
                        
                        save_img = frame_disp.copy()
                        cv2.rectangle(save_img, (x1,y1), (x2,y2), current_color, 4)
                        cv2.putText(save_img, f"{raw_label} {raw_conf:.0f}%", (x1,y1-15), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 1.0, current_color, 2)
                        cv2.imwrite(path, save_img)
                        print(f"[LOG] Saved: {fname}")

                        if "NG" in raw_label:
                            # [EDIT START] เปลี่ยนการสร้างข้อความ Discord
                            now = datetime.now()
                            date_str = now.strftime("%Y-%m-%d")
                            time_str = now.strftime("%H:%M:%S")
                            
                            # ใช้ raw_conf สำหรับค่าความแม่นยำ
                            conf = raw_conf 
                            
                            msg = (
                                f"🚨 **ตรวจพบชิ้นงาน NG! (NG DETECTED)**\n"
                                f"🤖 **Machine:** {MACHINE_NAME}\n"
                                f"📅 **Date:** {date_str}\n"
                                f"⏰ **Time:** {time_str}\n"
                                #f"📊 **Confidence:** {conf:.2f}%"
                            )
                            # ส่ง msg ไปยังฟังก์ชัน
                            trigger_discord_alert(path, msg)
                            # [EDIT END]

                        capture_done = True
        else:
            stable_start_time = None
            capture_done = False
            current_status = "Waiting..."
            current_color = (200, 200, 200)
            try: relays[2].on(); relays[0].off(); relays[1].off()
            except: pass

   # ------------------ DISPLAY UI ------------------
    cv2.rectangle(frame_disp, (x1, y1), (x2, y2), current_color, 3)
    cv2.putText(frame_disp, f"STATUS: {current_status}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    # 1. แสดงผลหน้าต่าง
    cv2.imshow('PC Test Monitor', frame_disp)
    
    # 2. รับค่าปุ่มกดและอัปเดตหน้าต่าง (สำคัญมาก! ต้องทำบรรทัดนี้ก่อนเช็คปิดจอ)
    key = cv2.waitKey(1) & 0xFF

    # 3. [แก้ใหม่] เช็คการปิดหน้าต่างแบบครอบคลุม
    try:
        # ดึงค่าสถานะหน้าต่าง (ถ้าปิดไปแล้ว ค่าจะเป็น -1 หรือ 0)
        prop = cv2.getWindowProperty('PC Test Monitor', cv2.WND_PROP_VISIBLE)
        if prop < 1: 
            print(">>> Window Closed by User (X)")
            break
    except Exception:
        # กรณีที่หน้าต่างถูกทำลายไปแล้วจนหาไม่เจอ ก็ให้ปิดโปรแกรมเหมือนกัน
        print(">>> Window Destroyed")
        break

    if key == ord('q'): 
        break
    else: 
        mock_button_pressed = False
        
    # (ส่วน Logic ปุ่ม n, o, c และ Mock Button อยู่ด้านบนของ Loop เหมือนเดิม ไม่ต้องย้ายลงมา)
cap.stop()
cv2.destroyAllWindows()