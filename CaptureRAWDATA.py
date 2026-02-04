import cv2
import os

def main():
    # 1. ตั้งชื่อโฟลเดอร์ที่จะเก็บรูป
    folder_name = "OK"

    # สร้างโฟลเดอร์ถ้ายังไม่มี
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
        print(f"สร้างโฟลเดอร์: {folder_name}")

    # =========================================================================
    # [จุดที่แก้ไข]: เปลี่ยนจาก 0 เป็น RTSP URL ของกล้อง
    # รูปแบบ: "rtsp://ชื่อผู้ใช้:รหัสผ่าน@IP_Address:Port/path"
    # ตัวอย่าง: rtsp://admin:123456@192.168.1.50:554/stream1
    # =========================================================================
    #rtsp_url = "rtsp://admin:password@192.168.1.108:554/stream1" 
    rtsp_url = "rtsp://admin:P@ssw0rdatc@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0" 
    print(f"กำลังเชื่อมต่อกล้อง IP: {rtsp_url} ...")
    cam = cv2.VideoCapture(rtsp_url)

    # เทคนิคเสริม: ลด Buffer เพื่อให้ภาพ Realtime ขึ้น (สำหรับ IP Cam บางรุ่น)
    # cam.set(cv2.CAP_PROP_BUFFERSIZE, 1) 

    # ตรวจสอบว่าเปิดกล้องได้หรือไม่
    if not cam.isOpened():
        print("Error: ไม่สามารถเชื่อมต่อกล้อง IP ได้")
        print("คำแนะนำ: ตรวจสอบ IP, Username, Password และเครือข่าย Wi-Fi/LAN")
        return

    # ตั้งชื่อหน้าต่างโปรแกรม (ใช้ flag WINDOW_NORMAL เพื่อให้ย่อขยายได้)
    cv2.namedWindow("IP Camera Capture", cv2.WINDOW_NORMAL)

    # 3. คำนวณลำดับไฟล์เริ่มต้น
    existing_files = os.listdir(folder_name)
    img_counter = len(existing_files)

    print("--- เริ่มการทำงาน (IP Camera) ---")
    print("กด Spacebar = ถ่ายรูป")
    print("กด ESC      = ออกจากโปรแกรม")

    while True:
        # อ่านภาพจากกล้อง
        ret, frame = cam.read()

        if not ret:
            print("ไม่สามารถรับเฟรมภาพได้ (สัญญาณหลุด หรือ กล้องดับ)")
            # สำหรับ IP Cam บางทีอาจจะแค่กระตุก ให้ลอง continue แทน break ดูได้
            break 

        # (Optional) ย่อภาพถ้าความละเอียด IP Cam สูงเกินไป (เช่น 4K)
        # frame = cv2.resize(frame, (1280, 720))

        # แสดงภาพสด
        cv2.imshow("IP Camera Capture", frame)

        # รอรับปุ่มกด
        k = cv2.waitKey(1)

        if k % 256 == 27: # ESC
            print("ปิดโปรแกรม...")
            break
        
        elif k % 256 == 32: # Spacebar
            img_name = f"img_{img_counter}.jpg"
            path = os.path.join(folder_name, img_name)
            
            cv2.imwrite(path, frame)
            print(f"บันทึกรูปภาพ: {img_name}")
            img_counter += 1

    # คืนค่าทรัพยากร
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

'''สิ่งที่คุณต้องเตรียม (RTSP URL)
IP Camera แต่ละยี่ห้อจะมีรูปแบบ URL ไม่เหมือนกัน คุณต้องหา URL นี้ให้ได้ก่อนครับ

รูปแบบมาตรฐาน (Hikvision, Dahua, และกล้องจีนส่วนใหญ่):

rtsp://<username>:<password>@<ip_address>:<port>/<stream_path>

Username/Password: ที่ตั้งไว้ตอน Setup กล้อง (เช่น admin/123456)

IP Address: เช่น 192.168.1.105

Port: ปกติคือ 554

Stream Path: ขึ้นอยู่กับยี่ห้อ

Hikvision: /Streaming/Channels/101 (ชัด), /Streaming/Channels/102 (เบา)

Dahua: /cam/realmonitor?channel=1&subtype=0

กล้อง ONVIF ทั่วไป: /live/ch0 หรือ /11

คำแนะนำเพิ่มเติมสำหรับโค้ดที่ 2 (Inference / AI)
ในโค้ดที่ 2 ที่คุณให้มา (ที่มี WebcamVideoStream) คุณก็ใช้วิธีเดียวกันครับ'''