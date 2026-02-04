###edit 26/01/2026 Add covert Model keras to tflite

import cv2
import numpy as np
import time
import threading
import tensorflow as tf
import os
from gpiozero import OutputDevice
import sys

# ==============================================================================
# [USER CONFIGURATION] ตั้งค่าระบบสำหรับไลน์ผลิต
# ==============================================================================

# 1. แหล่งภาพ (ใส่ Link RTSP ของกล้องจริงที่นี่)
#RTSP_URL = "rtsp://admin:p@ssw0rd@192.168.1.64:554/Streaming/Channels/101" 
RTSP_URL = "rtsp://admin:P@ssw0rdatc@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0" 
# [FIX 1] บังคับใช้ TCP (เสถียรกว่า UDP ข้อมูลมาครบแต่อาจดีเลย์นิดหน่อย ซึ่งดีกว่าภาพล้ม)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# 2. ความแม่นยำที่ต้องการ (แนะนำ 70-85 สำหรับหน้างานจริง)
CONFIDENCE_THRESHOLD = 80

# 3. เวลาหน่วงรอให้นิ่ง (วินาที) ก่อนตัดสินใจ (Debounce Time)
REQUIRED_STABLE_TIME = 1.5

# 4. ตั้งค่าการบันทึกภาพ (แนะนำ: เปิด OK/NG ไว้ตรวจสอบย้อนหลัง, ปิด Empty)
SAVE_CONFIG = {
    "OK": False,
    "NG": True,
    "Empty": False
}

# 5. โฟลเดอร์เก็บข้อมูล
BASE_OUTPUT_FOLDER = "PRODUCTION_LOGS"
MODEL_PATH = 'Model.keras'
TFLITE_PATH = 'Model.tflite'  # [NEW] ชื่อไฟล์ปลายทางหลังแปลง

# ==============================================================================
# [SYSTEM INIT] เริ่มต้นระบบ
# ==============================================================================

# GPIO Setup
RELAY_PINS = [17, 27, 22, 23] # OK, NG, Wait, Extra
relays = []
try:
    for pin in RELAY_PINS:
        r = OutputDevice(pin, active_high=True, initial_value=False)
        relays.append(r)
    print("[INIT] GPIO Setup Complete.")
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
                    time.sleep(0.001) # Sleep นิดหน่อยให้ CPU หายใจ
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
CLASS_NAMES = ['Empty', 'NG', 'OK'] # [IMPORTANT] ลำดับ Class ต้องตรง
interpreter = None
input_details = None
output_details = None

try:
    # [NEW LOGIC] ตรวจสอบว่ามีไฟล์ .tflite หรือยัง
    if not os.path.exists(TFLITE_PATH):
        print(f">>> .tflite not found. Converting from {MODEL_PATH}...")
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file {MODEL_PATH} not found!")
            
        # โหลด Keras Model
        keras_model = tf.keras.models.load_model(MODEL_PATH)
        
        # ทำการแปลง (Convert)
        converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
        tflite_model = converter.convert()
        
        # บันทึกไฟล์ .tflite
        with open(TFLITE_PATH, 'wb') as f:
            f.write(tflite_model)
        print(">>> Conversion Complete. Saved as .tflite")
        
        # ล้างหน่วยความจำ Keras (เพราะเราจะใช้ TFLite ต่อ)
        del keras_model
        tf.keras.backend.clear_session()

    # [NEW LOGIC] โหลด TFLite Interpreter
    print(f">>> Loading TFLite Model: {TFLITE_PATH}")
    interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
    interpreter.allocate_tensors()
    
    # ดึงข้อมูล Input/Output ของโมเดล
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(">>> Ready for Operation (TFLite Engine).")

except Exception as e:
    print(f"!!! CRITICAL ERROR: AI Model Error.\n{e}")
    sys.exit()

# 2. Start Camera
cap = VideoCaptureAsync(RTSP_URL).start()
time.sleep(2.0) # รอให้กล้อง Warm up และปรับสมดุลแสง

# 3. Parameters
BOX_SIZE = 300
#DISPLAY_WIDTH = 1920
#DISPLAY_HEIGHT = 1080
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480
SATURATION_FACTOR = 1 # เร่งสีนิดหน่อยให้ AI เห็นชัดขึ้น

# ตัวแปร State Machine
stable_start_time = None
capture_done = False
empty_saved = False
current_status = "Waiting..."
current_color = (200, 200, 200) # สีเทา
last_raw_label = "Empty"

# ฟังก์ชันเร่งสี
def boost_saturation(img, factor):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2RGB)

# สร้างหน้าจอ
cv2.namedWindow('Production Monitor', cv2.WINDOW_NORMAL)
#cv2.setWindowProperty('Production Monitor', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN) 

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        time.sleep(0.1); continue

    # Resize สำหรับแสดงผล
    frame_disp = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    h, w, _ = frame_disp.shape
    
    # คำนวณ ROI กลางภาพ
    x1 = max(0, (w - BOX_SIZE) // 2)
    y1 = max(0, (h - BOX_SIZE) // 2)
    x2 = min(w, x1 + BOX_SIZE)
    y2 = min(h, y1 + BOX_SIZE)

    # ------------------ AI PROCESS (TFLite Modified) ------------------
    roi = frame_disp[y1:y2, x1:x2]
    
    # 1. Prediction
    if roi.shape[0] > 0 and roi.shape[1] > 0:
        roi_resized = cv2.resize(roi, (224, 224)) 
        roi_boosted = boost_saturation(roi_resized, SATURATION_FACTOR)
        
        # [NEW LOGIC] เตรียมข้อมูลสำหรับ TFLite
        img_batch = np.expand_dims(roi_boosted, axis=0)
        
        # แปลง Type ให้ตรงกับที่โมเดลต้องการ (ปกติจะเป็น float32)
        if input_details[0]['dtype'] == np.float32:
            img_batch = img_batch.astype(np.float32)
            # หมายเหตุ: ถ้าโมเดลเดิมต้องการ Normalize /255.0 ต้องใส่เพิ่มตรงนี้
            # img_batch /= 255.0 
        
        # ส่งค่าเข้า Interpreter
        interpreter.set_tensor(input_details[0]['index'], img_batch)
        interpreter.invoke()
        
        # ดึงผลลัพธ์
        predictions = interpreter.get_tensor(output_details[0]['index'])
        score = predictions[0]
        idx = np.argmax(score)
        raw_conf = np.max(score) * 100
        
        if raw_conf > CONFIDENCE_THRESHOLD:
            raw_label = CLASS_NAMES[idx]
        else:
            raw_label = "Empty" # ถ้าน้อยกว่า Threshold ตีเป็น Empty ไว้ก่อน
    else:
        raw_label = "Empty"

    # ------------------ LOGIC CONTROL (Same as before) ------------------
    
    # กรณีเจอชิ้นงาน (NG หรือ OK)
    if raw_label in ["NG", "OK"]:
        empty_saved = False # รีเซ็ตสถานะ Empty
        
        if stable_start_time is None:
            stable_start_time = time.time() # เริ่มจับเวลาความนิ่ง
        
        else:
            elapsed = time.time() - stable_start_time
            
            # Progress Bar (แสดงให้รู้ว่าระบบกำลังเช็คความนิ่ง)
            prog = min(elapsed / REQUIRED_STABLE_TIME, 1.0)
            bar_len = int((x2-x1) * prog)
            cv2.rectangle(frame_disp, (x1, y2+15), (x1+bar_len, y2+25), (0, 255, 255), -1)

            # ถ้านิ่งเกินเวลาที่กำหนด -> CONFIRM
            if elapsed >= REQUIRED_STABLE_TIME:
                current_status = raw_label
                
                # สั่ง Relay
                try:
                    if "OK" in raw_label:
                        current_color = (0, 255, 0) # เขียว
                        relays[0].off(); relays[1].off(); relays[2].off()
                    elif "NG" in raw_label:
                        current_color = (0, 0, 255) # แดง
                        relays[1].off(); relays[0].off(); relays[2].on()
                except: pass
                
                # บันทึกภาพ
                if not capture_done and SAVE_CONFIG.get(raw_label, False):
                    ts = time.strftime('%Y%m%d_%H%M%S')
                    fname = f"{raw_label}_{ts}.jpg"
                    path = os.path.join(BASE_OUTPUT_FOLDER, raw_label, fname)
                    
                    # วาดผลลงรูปก่อน Save
                    save_img = frame_disp.copy()
                    cv2.rectangle(save_img, (x1,y1), (x2,y2), current_color, 4)
                    cv2.putText(save_img, f"{raw_label} {raw_conf:.0f}%", (x1,y1-15), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1.0, current_color, 2)
                    
                    cv2.imwrite(path, save_img)
                    print(f"[LOG] Saved: {fname}")
                    capture_done = True

    # กรณี Empty หรือค่าความมั่นใจต่ำ
    else:
        stable_start_time = None
        capture_done = False
        current_status = "Waiting..."
        current_color = (200, 200, 200) # เทา
        
        try: relays[2].off(); relays[0].off(); relays[1].off() # ไฟเหลือง
        except: pass
        
        # บันทึก Empty (ถ้าเปิด Config)
        if SAVE_CONFIG.get("Empty", False) and not empty_saved:
            ts = time.strftime('%Y%m%d_%H%M%S')
            fname = f"Empty_{ts}.jpg"
            path = os.path.join(BASE_OUTPUT_FOLDER, "Empty", fname)
            cv2.imwrite(path, frame_disp)
            empty_saved = True

    # ------------------ DISPLAY UI ------------------
    # กรอบหลัก
    cv2.rectangle(frame_disp, (x1, y1), (x2, y2), current_color, 3)
    
    # แถบ Header ด้านบน
    cv2.rectangle(frame_disp, (0, 0), (DISPLAY_WIDTH, 50), current_color, -1)
    cv2.putText(frame_disp, f"STATUS: {current_status}", (20, 35), 
              cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    # ปุ่มกดออก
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