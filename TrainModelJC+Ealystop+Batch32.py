# ไฟล์: train_model_lite.py
import os
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt

# ==========================================
# เช็คก่อนว่ามี GPU ไหม (ถ้าขึ้น 0 คือรันด้วย CPU ล้วนๆ)
# ==========================================
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

# *** path ที่ต้องการเทรน
DATASET_PATH = 'C:/Users/patcharapon_p/Desktop/Project_AIDetect_JC/Combile_DATASET' 
MODEL_NAME = 'JC4_lite2.keras'

# ==========================================
# [ปรับปรุง 1] ลดขนาดภาพลงเพื่อให้ CPU คำนวณไหว
# จาก 224 -> 128 (เร็วขึ้นประมาณ 3-4 เท่า)
# ==========================================
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32 # ใช้ 16 เหมือนเดิมดีแล้วสำหรับคอมบริษัท
Epochs = 100    # ลดจำนวนรอบลง ถ้ากราฟนิ่งมันจะตัดจบเอง

def main():
    if not os.path.exists(DATASET_PATH):
        print(f"[Error] ไม่พบโฟลเดอร์: {DATASET_PATH}")
        return

    # Data Pipeline
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print(f"Classes: {class_names}")

    # Augmentation (เอาเท่าที่จำเป็น)
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
    ])

    # Cache
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # ==========================================
    # [ปรับปรุง 2] ลดความซับซ้อนโมเดล (Slim Model)
    # ลดจำนวน Filter ลงครึ่งหนึ่งในทุกชั้น เพื่อให้เทรนจบไว
    # ==========================================
    model = models.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        layers.Rescaling(1./255),
        data_augmentation,

        # Block 1 (ลดจาก 32 -> 16)
        layers.Conv2D(16, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),

        # Block 2 (ลดจาก 64 -> 32)
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),

        # Block 3 (ลดจาก 128 -> 64)
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        
        # ตัด Block 4 ออกเลย ถ้าข้อมูลไม่ซับซ้อนมาก เพื่อความเร็ว

        layers.Flatten(),
        layers.Dense(64, activation='relu'), # ลด Node ลง
        layers.Dense(len(class_names), activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                  metrics=['accuracy'])

    # Early Stopping (สำคัญมาก! ถ้าค่าไม่ดีขึ้น 5 รอบ ให้หยุดเลย)
    #callback = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    print("\n--- Start Training (Lite Mode) ---")
    history = model.fit(
        train_ds, 
        validation_data=val_ds, 
        epochs = Epochs,
        #callbacks=[callback]
    )
    
    model.save(MODEL_NAME)
    
    # Plot Graph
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