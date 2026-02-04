import cv2
import numpy as np
import os

# ================= ตั้งค่าโฟลเดอร์ =================
INPUT_FOLDER = 'C:/Users/patcharapon_p/Desktop/DATASET BOLTNUT/EDIT_RAWDATA/Anomaly'
OUTPUT_FOLDER = 'C:/Users/patcharapon_p/Desktop/DATASET BOLTNUT/CROP_ONLYRL_DATA/Anomaly'

if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# ================= ตั้งค่าพิกัด (ตัดซ้าย-ขวา) =================
FIXED_X_START = 432   
FIXED_X_END   = 1471  

def process_fixed_crop_only():
    files = [f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"เจอรูปภาพทั้งหมด: {len(files)} รูป")
    
    count = 0
    for filename in files:
        img_path = os.path.join(INPUT_FOLDER, filename)
        frame = cv2.imread(img_path)
        if frame is None: continue

        # ---------------------------------------------------------
        # ตัดภาพเฉพาะแกน X (Fixed Crop)
        # ---------------------------------------------------------
        # ตรวจสอบขอบเขตภาพเพื่อป้องกัน Error
        safe_x_end = min(FIXED_X_END, frame.shape[1])
        
        # ตัดภาพ: [เอาความสูงทั้งหมด : , เอาความกว้างตามที่กำหนด]
        final_crop = frame[:, FIXED_X_START:safe_x_end]

        # ---------------------------------------------------------
        # บันทึกไฟล์ทันที (ไม่ต้องผ่าน Dynamic Process แล้ว)
        # ---------------------------------------------------------
        save_path = os.path.join(OUTPUT_FOLDER, f"fixed_{filename}")
        cv2.imwrite(save_path, final_crop)
        print(f"[OK] ตัดภาพสำเร็จ: {filename}")
        count += 1

    print("-" * 30)
    print(f"เสร็จสิ้น! ตัดภาพไปทั้งหมด {count} รูป")

if __name__ == "__main__":
    process_fixed_crop_only()