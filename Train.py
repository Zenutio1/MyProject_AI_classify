import os
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION (ตั้งค่า)
# ==========================================
DATASET_PATH = 'C:/Users/patcharapon_p/Desktop/Project_AIDetect_JC/CROP_ONLYRL_DATA' 
MODEL_NAME = 'Model50_7030.keras'

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32 

LEARNING_RATE = 1e-4  
Epochs = 50
def plot_learning_curves(history):
    """
    ฟังก์ชันสำหรับวาดกราฟเพื่อวินิจฉัย (Diagnose) ตามหลักการ
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(15, 6))

    # --- กราฟที่ 1: Accuracy (วินิจฉัยประสิทธิภาพ) ---
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', color='blue')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='orange')
    plt.legend(loc='lower right')
    plt.title('DIAGNOSIS: Accuracy (Higher is Better)')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)

    # --- กราฟที่ 2: Loss (วินิจฉัย Overfitting/Underfitting) ---
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss', color='blue')
    plt.plot(epochs_range, val_loss, label='Validation Loss', color='orange')
    plt.legend(loc='upper right')
    plt.title('DIAGNOSIS: Loss (Lower is Better)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    
    plt.show()

def main():
    print(f"--- Loading Data from: {DATASET_PATH} ---")
    
    if not os.path.exists(DATASET_PATH):
        print(f"[Error] Folder not found: {DATASET_PATH}")
        return

    # ==========================================
    # 2. DATA PIPELINE
    # ==========================================
    # Training Set
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.3,
        subset="training",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    # Validation Set
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.3,
        subset="validation",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print(f"✅ Classes Found: {class_names}") 
    # คาดหวังผลลัพธ์: ['Empty', 'NG', 'OK'] (เรียงตามตัวอักษร)

    # Performance Tuning
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # Data Augmentation (ช่วยลด Overfitting ตั้งแต่ต้นน้ำ)
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    # ==========================================
    # 3. MODEL ARCHITECTURE (Stabilized Custom CNN)
    # ==========================================
    # ปรับปรุงโครงสร้างให้ "เสถียร" เพื่อให้กราฟที่ได้สามารถอ่านค่าได้จริง
    model = models.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        data_augmentation,
        layers.Rescaling(1./255),
        
        # Block 1
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.BatchNormalization(), # ✅ ช่วยคุมให้กราฟ Loss ไม่กระโดด
        layers.MaxPooling2D(),

        # Block 2
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(), # ✅
        layers.MaxPooling2D(),

        # Block 3
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(), # ✅
        layers.MaxPooling2D(),
        
        # Block 4 (Deep Features)
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(), # ✅
        layers.MaxPooling2D(),

        # Classification Head
        layers.Flatten(),
        layers.Dropout(0.2),         # ✅ สำคัญมาก: ลด Gap ระหว่าง Train/Val (แก้ Overfitting)
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(), # ✅ ใส่ตรงนี้เพิ่มความนิ่งก่อนตัดสินใจ
        layers.Dense(len(class_names), activation='softmax') # 3 Classes: Empty, NG, OK
    ])

    # ✅ ใช้ Learning Rate ต่ำ (1e-4) เพื่อให้กราฟ Smooth
    model.compile(optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # ==========================================
    # 4. TRAINING
    # ==========================================
    print("\n--- Start Training ---")
    # เทรน 50 รอบก็เพียงพอสำหรับการเห็นแนวโน้ม Learning Curve
    history = model.fit(
        train_ds, 
        validation_data=val_ds, 
        epochs=Epochs
    )
    
    # บันทึกโมเดล
    model.save(MODEL_NAME)
    print(f"\n[Success] Model saved as: {MODEL_NAME}")

    # ==========================================
    # 5. DIAGNOSIS (Plotting)
    # ==========================================
    print("\n--- Plotting Learning Curves for Diagnosis ---")
    plot_learning_curves(history)

if __name__ == "__main__":
    main()