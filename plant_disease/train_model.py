"""
PROPER Plant Disease Detection Model Trainer
=============================================
This script fine-tunes MobileNetV2 (pretrained on ImageNet) on the PlantVillage dataset.
With real ImageNet weights + fine-tuning, expect 90-99% accuracy.

SETUP:
1. Download the PlantVillage dataset from Kaggle:
   https://www.kaggle.com/datasets/emmarex/plantdisease
2. Unzip it so your folder structure looks like:
   PlantVillage/
     Apple___Apple_scab/
       image1.jpg ...
     Apple___healthy/
       ...
     Tomato___Early_blight/
       ...
3. Run: python train_model.py --data_dir /path/to/PlantVillage

The model will be saved to models/plant_disease_model.h5 and
will replace the untrained one used by app.py.
"""
import os, sys, argparse, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_FROZEN = 10
EPOCHS_FINETUNE = 20

def build_model(num_classes):
    # Use real ImageNet pretrained weights — this is the key difference
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'   # ← pretrained weights
    )
    base_model.trainable = False  # freeze first

    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(num_classes, activation='softmax')(x)
    return Model(inputs=base_model.input, outputs=output), base_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True, help='Path to PlantVillage folder')
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"ERROR: {args.data_dir} not found")
        sys.exit(1)

    # Data generators with augmentation
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.7, 1.3],
        validation_split=0.2
    )

    train_data = train_gen.flow_from_directory(
        args.data_dir, target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode='categorical',
        subset='training', shuffle=True
    )
    val_data = train_gen.flow_from_directory(
        args.data_dir, target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode='categorical',
        subset='validation', shuffle=False
    )

    num_classes = len(train_data.class_indices)
    print(f"Found {num_classes} classes, {train_data.samples} training images")

    # Save class labels
    os.makedirs('models', exist_ok=True)
    classes = [None] * num_classes
    for name, idx in train_data.class_indices.items():
        classes[idx] = name
    with open('models/classes.json', 'w') as f:
        json.dump(classes, f, indent=2)
    print(f"Saved {num_classes} class labels to models/classes.json")

    # Phase 1: Train only top layers (base frozen)
    model, base_model = build_model(num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("\n--- Phase 1: Training top layers (base frozen) ---")
    model.fit(
        train_data, validation_data=val_data,
        epochs=EPOCHS_FROZEN,
        callbacks=[
            EarlyStopping(patience=5, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=3)
        ]
    )

    # Phase 2: Unfreeze top layers of base and fine-tune
    base_model.trainable = True
    for layer in base_model.layers[:-30]:  # keep early layers frozen
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),  # lower LR for fine-tuning
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("\n--- Phase 2: Fine-tuning unfrozen layers ---")
    model.fit(
        train_data, validation_data=val_data,
        epochs=EPOCHS_FINETUNE,
        callbacks=[
            ModelCheckpoint('models/plant_disease_model.h5', save_best_only=True, monitor='val_accuracy'),
            EarlyStopping(patience=7, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.3, patience=4)
        ]
    )

    print("\n✅ Training complete! Model saved to models/plant_disease_model.h5")
    print("   Restart app.py and your detection will work accurately.")

if __name__ == '__main__':
    main()