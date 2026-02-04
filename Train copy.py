import os
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks, regularizers
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION (ตั้งค่า)
# ==========================================
# ตรวจสอบ Path ให้ถูกต้อง
DATASET_PATH = 'C:/Users/patcharapon_p/Desktop/Project_AIDetect_JC/CROP_ONLYRL_DATA' 
MODEL_NAME = 'ModelTEST50_7030.keras'

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32 

# ปรับ Learning Rate ให้ละมุนขึ้น (ไม่เร็วไม่ช้าไป)
LEARNING_RATE = 1e-4  
Epochs = 50

def plot_learning_curves(history):
    """
    ฟังก์ชันวาดกราฟแบบปรับปรุงให้ดูง่ายขึ้น
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(15, 6))

    # --- กราฟที่ 1: Accuracy ---
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy', color='#1f77b4') # สีฟ้าเนียน
    plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='#ff7f0e') # สีส้มเนียน
    plt.legend(loc='lower right')
    plt.title('Accuracy Evaluation')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.05) # ล็อคแกน Y ให้อ่านง่าย
    plt.grid(True, alpha=0.3)

    # --- กราฟที่ 2: Loss ---
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss', color='#1f77b4')
    plt.plot(epochs_range, val_loss, label='Validation Loss', color='#ff7f0e')
    plt.legend(loc='upper right')
    plt.title('Loss Evaluation')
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
    # 2. DATA PIPELINE (Improved)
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

    # Performance Tuning
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # Data Augmentation (เพิ่มความทนทานต่อแสง)
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),   # เพิ่ม: สู้กับแสงเพี้ยน
        layers.RandomBrightness(0.1), # เพิ่ม: สู้กับความสว่างเปลี่ยน
    ])

    # ==========================================
    # 3. MODEL ARCHITECTURE (Smooth & Stable)
    # ==========================================
    # ใช้ he_normal เพื่อแก้ปัญหากราฟพุ่ง (Spike) ในช่วงแรก
    model = models.Sequential([
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        data_augmentation,
        layers.Rescaling(1./255),
        
        # Block 1 (Filter 32)
        layers.Conv2D(32, 3, padding='same', activation='relu', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        # Block 2 (Filter 64)
        layers.Conv2D(64, 3, padding='same', activation='relu', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        # Block 3 (Filter 128)
        layers.Conv2D(128, 3, padding='same', activation='relu', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        
        # Classification Head
        layers.Flatten(),
        layers.Dropout(0.5), # Dropout 50% ช่วยให้กราฟ Train/Val วิ่งเกาะกันสวยๆ
        
        layers.Dense(256, activation='relu', kernel_initializer='he_normal'),
        layers.BatchNormalization(),
        
        layers.Dense(len(class_names), activation='softmax') 
    ])

    # Compile
    model.compile(optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # ==========================================
    # 4. TRAINING with Callbacks
    # ==========================================
    # Callbacks ช่วยให้การเทรนดูโปรและกราฟสมูทขึ้น
    my_callbacks = [
        # ลด Learning Rate ถค่า Loss เริ่มไม่ลง (ช่วยให้กราฟช่วงท้ายเรียบกริบ)
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        # หยุดเทรนถ้าไม่ดีขึ้นนานเกิน 15 Epochs (กันเสียเวลา)
        #callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
    ]

    print("\n--- Start Training (Smooth Configuration) ---")
    history = model.fit(
        train_ds, 
        validation_data=val_ds, 
        epochs=Epochs,
        callbacks=my_callbacks
    )
    
    # Save Model
    model.save(MODEL_NAME)
    print(f"\n[Success] Model saved as: {MODEL_NAME}")

    # ==========================================
    # 5. DIAGNOSIS
    # ==========================================
    print("\n--- Plotting Learning Curves ---")
    plot_learning_curves(history)

if __name__ == "__main__":
    main()