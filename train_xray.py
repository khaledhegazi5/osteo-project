"""
تدريب موديل يكتشف هشاشة العظام من صور الأشعة (X-ray)
Transfer Learning باستخدام MobileNetV2

شكل الفولدر المطلوب (زي الداتا سيت بتاعة Kaggle):
    dataset/
        train/
            Normal/        صور
            Osteopenia/    صور
            Osteoporosis/  صور
        val/   (نفس الفولدرات - اختياري)
        test/  (نفس الفولدرات - اختياري)

التشغيل:
    هشاشة العظام:  python train_xray.py --data dataset --epochs 15
    الكسور:        python train_xray.py --data fracture_dataset --name fracture --clean
"""
import argparse
import json
import os

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)


def clean_images(root):
    """ينقل الصور البايظة أو اللي TensorFlow مش بيقراها لفولدر _bad_images (مش بيمسحها)"""
    from PIL import Image
    ok_formats = {"JPEG", "PNG", "BMP", "GIF"}
    bad_dir = os.path.join(os.path.dirname(os.path.abspath(root)), "_bad_images")
    moved = 0
    for folder, _, files in os.walk(root):
        for name in files:
            path = os.path.join(folder, name)
            try:
                with Image.open(path) as im:
                    fmt = im.format
                    im.verify()
                if fmt not in ok_formats:
                    raise ValueError(fmt)
                # نتأكد إن TensorFlow نفسه يقدر يفك الصورة
                tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            except Exception:
                rel = os.path.relpath(path, root)
                dest = os.path.join(bad_dir, rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                os.replace(path, dest)
                moved += 1
    print(f"تنضيف الصور: اتنقل {moved} صورة بايظة لفولدر {bad_dir}")


def load_split(path, shuffle=True, batch=32, validation_split=None, subset=None):
    return keras.utils.image_dataset_from_directory(
        path,
        image_size=IMG_SIZE,
        batch_size=batch,
        shuffle=shuffle,
        seed=42,
        validation_split=validation_split,
        subset=subset,
        label_mode="categorical",
    )


def build_model(num_classes, pretrained=True):
    # تكبير الداتا عشوائيًا عشان الموديل ميحفظش الصور (Data Augmentation)
    augment = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")

    base = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet" if pretrained else None,
    )
    base.trainable = False  # المرحلة الأولى: نجمّد الموديل الأساسي

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = augment(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="dataset", help="فولدر الداتا سيت")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--fine_tune_epochs", type=int, default=5)
    p.add_argument("--out", default="models")
    p.add_argument("--name", default="xray",
                   help="اسم الموديل: xray للهشاشة، fracture للكسور")
    p.add_argument("--clean", action="store_true",
                   help="يشيل الصور البايظة قبل التدريب (مهم لداتا الكسور)")
    p.add_argument("--no-pretrained", action="store_true",
                   help="من غير أوزان ImageNet (للتجربة بس لو مفيش إنترنت)")
    args = p.parse_args()

    if args.clean:
        clean_images(args.data)

    train_dir = os.path.join(args.data, "train")
    val_dir = os.path.join(args.data, "val")
    if not os.path.isdir(val_dir) and os.path.isdir(os.path.join(args.data, "validation")):
        val_dir = os.path.join(args.data, "validation")
    test_dir = os.path.join(args.data, "test")
    if not os.path.isdir(train_dir):  # لو الداتا مش متقسمة، نقسمها 80/20
        train_dir = args.data

    if os.path.isdir(val_dir):
        train_ds = load_split(train_dir)
        val_ds = load_split(val_dir, shuffle=False)
    else:
        train_ds = load_split(train_dir, validation_split=0.2, subset="training")
        val_ds = load_split(train_dir, validation_split=0.2, subset="validation")

    class_names = train_ds.class_names
    print("الفئات:", class_names)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model, base = build_model(len(class_names), pretrained=not args.no_pretrained)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    os.makedirs(args.out, exist_ok=True)
    model_path = os.path.join(args.out, f"{args.name}_model.keras")
    classes_path = os.path.join(args.out, "classes.json" if args.name == "xray"
                                else f"{args.name}_classes.json")
    callbacks = [
        keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(model_path, save_best_only=True),
    ]

    print("\n=== المرحلة 1: تدريب الطبقة الأخيرة ===")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # المرحلة التانية: Fine-tuning لآخر طبقات من MobileNetV2 بـ learning rate صغير
    if args.fine_tune_epochs > 0:
        print("\n=== المرحلة 2: Fine-tuning ===")
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(optimizer=keras.optimizers.Adam(1e-5),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds,
                  epochs=args.fine_tune_epochs, callbacks=callbacks)

    model.save(model_path)
    with open(classes_path, "w") as f:
        json.dump(class_names, f, ensure_ascii=False)

    # التقييم على الـ test set
    if os.path.isdir(test_dir):
        from sklearn.metrics import classification_report, confusion_matrix
        test_ds = load_split(test_dir, shuffle=False)
        y_true, y_pred = [], []
        for x, y in test_ds:
            y_true.extend(np.argmax(y.numpy(), axis=1))
            y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
        print("\n=== نتيجة الـ Test ===")
        print(classification_report(y_true, y_pred, target_names=class_names,
                                    labels=list(range(len(class_names))), zero_division=0))
        print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))

    print(f"\nتم حفظ الموديل في {model_path}")


if __name__ == "__main__":
    main()
