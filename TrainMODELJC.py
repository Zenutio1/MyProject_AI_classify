# ไฟล์: train_model.py
import os
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt

# ==========================================
# 1
# ==========================================
# *** path ที่ต้องการเทรน
DATASET_PATH = 'C:/Users/patcharapon_p/Desktop/Project_AIDetect_JC/Combile_DATASET' 
MODEL_NAME = 'JC4_combiledataset.keras'

# ใช้ขนาดภาพใหญ่เพื่อให้เห็น Texture ผิวโลหะชัดเจน
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 16
Epochs =300

def main():
    print(f"--- กำลังโหลดข้อมูลจาก: {DATASET_PATH} ---")
    
    if not os.path.exists(DATASET_PATH):
        print(f"[Error] ไม่พบโฟลเดอร์: {DATASET_PATH}")
        return

    # ------------------------------------------
    # 2. เตรียมข้อมูล (Data Pipeline)
    # ------------------------------------------
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb'
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode='rgb'
    )

    class_names = train_ds.class_names
    print(f"Classes ที่พบ: {class_names}")

    # ระบบ Data Augmentation 
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        #layers.RandomContrast(0.2),    # สุ่มความตัดกันของแสง
        #layers.RandomBrightness(0.2),  # สุ่มความสว่าง (แก้ปัญหาเงาสะท้อน)
    ])

    # Cache ข้อมูลเพื่อให้เทรนไวขึ้น
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # ------------------------------------------
    # 3. โครงสร้าง AI (Model Architecture)
    # ------------------------------------------
    model = models.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        data_augmentation,           # ใส่ตัวแปรสภาพรูปลงไป
        layers.Rescaling(1./255),    # แปลงค่าสีเป็น 0-1
        
        # Block 1
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        #layers.BatchNormalization(), # ช่วยให้โมเดลเสถียรกับแสงจ้า
        layers.MaxPooling2D(),

        # Block 2
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        #layers.BatchNormalization(),
        layers.MaxPooling2D(),

        # Block 3
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        
        # Block 4 (Deep Feature)
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),

        # Classification Head
        layers.Flatten(),
        #layers.Dropout(0.5),         # กันการจำข้อสอบ (Overfitting)
        layers.Dense(128, activation='relu'),
        layers.Dense(len(class_names), activation='softmax') # Output เป็น %
    ])

    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                  metrics=['accuracy'])

    # ------------------------------------------
    # 4. เริ่มสอน (Training)
    # ------------------------------------------
    #callback = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    print("\n--- Start Training ---")
    history = model.fit(
        train_ds, 
        validation_data=val_ds, 
        epochs = Epochs
        #callbacks=[callback]
    )
    
    # บันทึกโมเดล
    model.save(MODEL_NAME)
    print(f"\n[Success] บันทึกโมเดลเรียบร้อยชื่อ: {MODEL_NAME}")

    # แสดงกราฟผลลัพธ์
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    plt.figure(figsize=(8, 8))
    plt.subplot(2, 1, 1)
    plt.plot(acc, label='Training Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(2, 1, 2)
    plt.plot(loss, label='Training Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.show()

if __name__ == "__main__":
    main()