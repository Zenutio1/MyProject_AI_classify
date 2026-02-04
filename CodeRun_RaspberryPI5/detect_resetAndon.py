#ADDEDIT 02/02/2026 9:47 ADD Discord Notice And Reset Alarm Switch
import cv2
import numpy as np
import time
import threading
import tensorflow as tf
import os
# [EDIT] เพิ่ม Button และ requests
from gpiozero import OutputDevice, Button 
import sys
import requests
from datetime import datetime  # [NEW] เพิ่ม Library จัดการเวลา
# ==============================================================================
# [USER CONFIGURATION] ตั้งค่าระบบสำหรับไลน์ผลิต
# ==============================================================================
MACHINE_NAME = "S09"

# [NEW] ตั้งค่า Discord และ ปุ่มกด
DISCORD_WEBHOOK_URL =  "https://discord.com/api/webhooks/1467707844513108085/-EMlIGZKF-FYfHtkpjyu6Wsi3Y1JtRcePiaE1BvQMfkoSMGN_XKBf8ORTvasl9KEHRZK"   # <--- ใส่ URL ตรงนี้
BUTTON_PIN = 24  # ขา GPIO ที่ต่อปุ่ม Reset (ต่อลง GND)

# 1. แหล่งภาพ (ใส่ Link RTSP ของกล้องจริงที่นี่)
RTSP_URL = "rtsp://admin:p@ssw0rd@192.168.1.64:554/Streaming/Channels/101" 
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# 2. ความแม่นยำที่ต้องการ
CONFIDENCE_THRESHOLD = 80

# 3. เวลาหน่วงรอให้นิ่ง
REQUIRED_STABLE_TIME = 0.5 

# 4. ตั้งค่าการบันทึกภาพ
SAVE_CONFIG = {
    "OK": True,
    "NG": True,
    "Empty": True
}

# 5. โฟลเดอร์เก็บข้อมูล
BASE_OUTPUT_FOLDER = "PRODUCTION_LOGS"
MODEL_PATH = 'Model70.keras'
TFLITE_PATH = 'Model.tflite'

# ==============================================================================
# [NEW FUNCTION] ระบบส่ง Discord (ทำงานแยก Thread)
# ==============================================================================
def send_discord_thread(webhook_url, image_path, message):
    try:
        if "http" not in webhook_url: return # ป้องกัน error ถ้าไม่ได้ใส่ URL
        with open(image_path, 'rb') as f:
            file_data = {'file': (image_path, f, 'image/jpeg')}
            payload = {'content': message}
            requests.post(webhook_url, data=payload, files=file_data)
            print(f" [Discord] Sent: {os.path.basename(image_path)}")
    except Exception as e:
        print(f" [Discord] Error: {e}")

def trigger_discord_alert(image_path, status, conf):
    msg = f"🚨 **ALERT SYSTEM**\nStatus: **{status}**\nConfidence: {conf:.1f}%\nTime: {time.ctime()}"
    t = threading.Thread(target=send_discord_thread, args=(DISCORD_WEBHOOK_URL, image_path, msg))
    t.start()

# ==============================================================================
# [SYSTEM INIT] เริ่มต้นระบบ
# ==============================================================================

# GPIO Setup
RELAY_PINS = [17, 27, 22, 23] # OK, NG, Wait, Extra
relays = []
reset_button = None # [NEW] ตัวแปรปุ่มกด

try:
    for pin in RELAY_PINS:
        r = OutputDevice(pin, active_high=True, initial_value=False)
        relays.append(r)
    
    # [NEW] Setup Button
    reset_button = Button(BUTTON_PIN, bounce_time=0.1) 
    print("[INIT] GPIO & Button Setup Complete.")
except Exception as e:
    print(f"[WARN] GPIO Error (Test Mode?): {e}")

# Folder Setup
if not os.path.exists(BASE_OUTPUT_FOLDER):
    os.makedirs(BASE_OUTPUT_FOLDER)
for c, s in SAVE_CONFIG.items():
    if s and not os.path.exists(os.path.join(BASE_OUTPUT_FOLDER, c)):
        os.makedirs(os.path.join(BASE_OUTPUT_FOLDER, c))

# ==============================================================================
# [CORE CLASS] ระบบกล้องเสถียรสูง (Auto Reconnect)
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
        print(" ! Signal Lost. Reconnecting...", end='\r')
        while self.started:
            try:
                time.sleep(2)
                self.cap = cv2.VideoCapture(self.src)
                if self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret:
                        with self.read_lock:
                            self.ret = True
                            self.frame = frame
                        self.reconnecting = False
                        print(" ! Signal Restored.            ")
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

# 1. Load & Convert Model Logic
print(">>> System Starting...")
CLASS_NAMES = ['Empty', 'NG', 'OK']
interpreter = None
input_details = None
output_details = None

try:
    if not os.path.exists(TFLITE_PATH):
        print(f">>> .tflite not found. Converting from {MODEL_PATH}...")
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file {MODEL_PATH} not found!")
        
        keras_model = tf.keras.models.load_model(MODEL_PATH)
        converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
        tflite_model = converter.convert()
        
        with open(TFLITE_PATH, 'wb') as f:
            f.write(tflite_model)
        print(">>> Conversion Complete. Saved as .tflite")
        del keras_model
        tf.keras.backend.clear_session()

    print(f">>> Loading TFLite Model: {TFLITE_PATH}")
    interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print(">>> Ready for Operation (TFLite Engine).")

except Exception as e:
    print(f"!!! CRITICAL ERROR: AI Model Error.\n{e}")
    sys.exit()

# 2. Start Camera
cap = VideoCaptureAsync(RTSP_URL).start()
time.sleep(2.0)

# 3. Parameters
BOX_SIZE = 300
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480
SATURATION_FACTOR = 1

# ตัวแปร State Machine
stable_start_time = None
capture_done = False
empty_saved = False
current_status = "Waiting..."
current_color = (200, 200, 200)

# [NEW] ตัวแปรสำหรับระบบ Alarm Lock
alarm_locked = False 

def boost_saturation(img, factor):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2RGB)

cv2.namedWindow('Production Monitor', cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        time.sleep(0.1); continue

    # [NEW LOGIC] ตรวจสอบปุ่ม Reset ก่อนเริ่ม Loop
    if reset_button and reset_button.is_pressed and alarm_locked:
        print(" [SYSTEM] RESET BUTTON PRESSED -> Alarm Cleared.")
        alarm_locked = False
        current_status = "RESET"
        try: relays[1].off() # ปิดไฟแดง
        except: pass
        time.sleep(0.5) # กันกดเบิ้ล

    frame_disp = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    h, w, _ = frame_disp.shape
    
    x1 = max(0, (w - BOX_SIZE) // 2)
    y1 = max(0, (h - BOX_SIZE) // 2)
    x2 = min(w, x1 + BOX_SIZE)
    y2 = min(h, y1 + BOX_SIZE)

    # ------------------ AI PROCESS (TFLite) ------------------
    roi = frame_disp[y1:y2, x1:x2]
    
    # 1. Prediction (ทำตลอดเพื่อให้เห็นค่า Realtime แต่ถ้า Alarm Lock จะไม่เปลี่ยนสถานะ)
    if roi.shape[0] > 0 and roi.shape[1] > 0:
        roi_resized = cv2.resize(roi, (224, 224)) 
        roi_boosted = boost_saturation(roi_resized, SATURATION_FACTOR)
        img_batch = np.expand_dims(roi_boosted, axis=0)
        
        if input_details[0]['dtype'] == np.float32:
            img_batch = img_batch.astype(np.float32)
        
        interpreter.set_tensor(input_details[0]['index'], img_batch)
        interpreter.invoke()
        
        predictions = interpreter.get_tensor(output_details[0]['index'])
        score = predictions[0]
        idx = np.argmax(score)
        raw_conf = np.max(score) * 100
        
        if raw_conf > CONFIDENCE_THRESHOLD:
            raw_label = CLASS_NAMES[idx]
        else:
            raw_label = "Empty"
    else:
        raw_label = "Empty"

    # ------------------ LOGIC CONTROL (Updated) ------------------
    
    # [NEW LOGIC] ถ้า Alarm Locked อยู่ ให้ข้ามการเปลี่ยนสถานะไปเลย (แช่แข็งระบบ)
    if alarm_locked:
        # รักษาการแสดงผลเดิม
        current_status = "ALARM LOCKED"
        current_color = (0, 0, 255) # แดง
        
        # แสดง Overlay เตือนให้กดปุ่ม
        cv2.rectangle(frame_disp, (0, DISPLAY_HEIGHT//2 - 40), (DISPLAY_WIDTH, DISPLAY_HEIGHT//2 + 40), (0, 0, 150), -1)
        cv2.putText(frame_disp, "NG DETECTED!", (50, DISPLAY_HEIGHT//2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        cv2.putText(frame_disp, "PRESS BUTTON TO RESET", (50, DISPLAY_HEIGHT//2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    else:
        # --- การทำงานปกติเมื่อไม่มี Alarm ---
        if raw_label in ["NG", "OK"]:
            empty_saved = False
            
            if stable_start_time is None:
                stable_start_time = time.time()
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
                            relays[0].off(); relays[1].off(); relays[2].off()
                        elif "NG" in raw_label:
                            current_color = (0, 0, 255)
                            relays[0].off(); relays[1].on(); relays[2].off()
                            
                            # [NEW LOGIC] เจอ NG -> Lock Alarm -> ส่ง Discord
                            alarm_locked = True
                            print(" [SYSTEM] NG Confirmed -> ALARM LOCKED!")

                    except: pass
                    
                    # บันทึกภาพ (และส่ง Discord ถ้าเป็น NG)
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

                        # [NEW] ถ้าเป็น NG ให้ส่ง Discord ด้วย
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
                        capture_done = True

        else: # Empty or Low Confidence
            stable_start_time = None
            capture_done = False
            current_status = "Waiting..."
            current_color = (200, 200, 200)
            
            try: relays[0].off(); relays[0].off(); relays[1].off()
            except: pass
            
            if SAVE_CONFIG.get("Empty", False) and not empty_saved:
                ts = time.strftime('%Y%m%d_%H%M%S')
                fname = f"Empty_{ts}.jpg"
                path = os.path.join(BASE_OUTPUT_FOLDER, "Empty", fname)
                cv2.imwrite(path, frame_disp)
                empty_saved = True

    # ------------------ DISPLAY UI ------------------
    cv2.rectangle(frame_disp, (x1, y1), (x2, y2), current_color, 3)
    
    cv2.rectangle(frame_disp, (0, 0), (DISPLAY_WIDTH, 50), current_color, -1)
    cv2.putText(frame_disp, f"STATUS: {current_status}", (20, 35), 
              cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    cv2.putText(frame_disp, "Press 'Q' to Exit", (10, DISPLAY_HEIGHT-10), 
              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

    cv2.imshow('Production Monitor', frame_disp)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# Cleanup
cap.stop()
cv2.destroyAllWindows()
try:
    for r in relays: r.off()
except: pass
print(">>> System Shutdown.")