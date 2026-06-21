import os
import warnings
import itertools

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO
import base64

from django.conf import settings
from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.files.storage import FileSystemStorage

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras import regularizers
from sklearn.metrics import classification_report, confusion_matrix

from PIL import Image
from .models import UserRegistrationModel

warnings.filterwarnings('ignore')

IMG_SIZE    = 128
BATCH_SIZE  = 32
EPOCHS      = 15
MODEL_PATH  = os.path.join(settings.BASE_DIR, 'wbc_model.h5')
CLASS_NAMES = ['BASOPHIL', 'EOSINOPHIL', 'LYMPHOCYTE', 'MONOCYTE', 'NEUTROPHIL']
NUM_CLASSES = len(CLASS_NAMES)
TRAIN_DIR   = os.path.join(settings.MEDIA_ROOT, 'main_dataset', 'train')
TEST_DIR    = os.path.join(settings.MEDIA_ROOT, 'main_dataset', 'test')

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

WBC_INFO = {
    'BASOPHIL':   'Basophils are the rarest WBC (~1%). They release histamine during allergic reactions and parasitic infections.',
    'EOSINOPHIL': 'Eosinophils (~2-4%) combat parasitic infections and play a role in allergic responses.',
    'LYMPHOCYTE': 'Lymphocytes (~20-40%) are key immune cells: B-cells make antibodies; T-cells kill infected cells.',
    'MONOCYTE':   'Monocytes (~2-8%) are the largest WBC, differentiating into macrophages to engulf pathogens.',
    'NEUTROPHIL': 'Neutrophils (~50-70%) are the most abundant WBC, providing first-line defence against bacteria.',
}


def _fig_to_b64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    plt.close(fig)
    return data


def _count_images(directory):
    """Count image files in a directory tree."""
    count = 0
    for _, _, files in os.walk(directory):
        count += sum(1 for f in files if os.path.splitext(f)[1].lower() in IMG_EXTS)
    return count


def _check_dataset():
    """
    Returns a dict with per-class image counts for train and test,
    plus a list of error messages if anything is wrong.
    """
    errors = []
    stats = {}

    for split, split_dir in [('train', TRAIN_DIR), ('test', TEST_DIR)]:
        if not os.path.exists(split_dir):
            errors.append(f"Directory not found: media/main_dataset/{split}/")
            continue
        for cls in CLASS_NAMES:
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.exists(cls_dir):
                errors.append(f"Missing folder: media/main_dataset/{split}/{cls}/")
                stats[f"{split}_{cls}"] = 0
            else:
                n = _count_images(cls_dir)
                stats[f"{split}_{cls}"] = n
                if n == 0:
                    errors.append(f"No images in: media/main_dataset/{split}/{cls}/")

    return stats, errors


# ── Auth ───────────────────────────────────────────────────────────────────────
def UserRegisterActions(request):
    if request.method == 'POST':
        try:
            UserRegistrationModel.objects.create(
                name=request.POST['name'],
                loginid=request.POST['loginid'],
                password=request.POST['password'],
                mobile=request.POST['mobile'],
                email=request.POST['email'],
                locality=request.POST['locality'],
                address=request.POST['address'],
                city=request.POST['city'],
                state=request.POST['state'],
                status='waiting'
            )
            messages.success(request, "Registration successful! Await admin approval.")
        except Exception as e:
            messages.error(request, f"Registration failed: {e}")
    return render(request, 'UserRegistrations.html')


def UserLoginCheck(request):
    if request.method == 'POST':
        loginid = request.POST.get('loginid', '').strip()
        pswd    = request.POST.get('pswd', '').strip()
        try:
            user = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            if user.status == 'activated':
                request.session.update({'id': user.id, 'loggeduser': user.name,
                                        'loginid': loginid, 'email': user.email})
                return redirect('UserHome')
            messages.error(request, 'Account not yet activated. Contact admin.')
        except UserRegistrationModel.DoesNotExist:
            messages.error(request, 'Invalid login ID or password.')
    return render(request, 'UserLogin.html')


def UserHome(request):
    if 'loggeduser' not in request.session:
        return redirect('UserLogin')
    return render(request, 'users/UserHomePage.html',
                  {'username': request.session['loggeduser']})


def UserLogout(request):
    request.session.flush()
    return redirect('index')


# ── Model ──────────────────────────────────────────────────────────────────────
def build_model():
    model = Sequential([
        BatchNormalization(input_shape=(IMG_SIZE, IMG_SIZE, 3)),

        Conv2D(32, (3,3), padding='same', activation='relu'),
        Conv2D(32, (3,3), padding='same', activation='relu'),
        MaxPooling2D(2,2), Dropout(0.2),

        Conv2D(64, (3,3), padding='same', activation='relu'),
        Conv2D(64, (3,3), padding='same', activation='relu'),
        MaxPooling2D(2,2), Dropout(0.2),

        Conv2D(128, (3,3), padding='same', activation='relu'),
        Conv2D(128, (3,3), padding='same', activation='relu'),
        MaxPooling2D(2,2), Dropout(0.3),

        Conv2D(256, (3,3), padding='same', activation='relu'),
        Conv2D(256, (3,3), padding='same', activation='relu'),
        MaxPooling2D(2,2), Dropout(0.3),

        GlobalAveragePooling2D(),
        Dense(512, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        Dropout(0.5),
        Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        Dropout(0.4),
        Dense(NUM_CLASSES, activation='softmax'),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


# ── Training ───────────────────────────────────────────────────────────────────
def training(request):
    if 'loggeduser' not in request.session:
        return redirect('UserLogin')

    # Always check dataset first and show status page on GET
    ds_stats, ds_errors = _check_dataset()

    # Build per-class table for display
    class_table = []
    total_train = total_test = 0
    for cls in CLASS_NAMES:
        tr = ds_stats.get(f'train_{cls}', 0)
        te = ds_stats.get(f'test_{cls}', 0)
        total_train += tr
        total_test  += te
        class_table.append({'name': cls, 'train': tr, 'test': te})

    # On GET — show the dataset status / launch page (don't train yet)
    if request.method == 'GET':
        return render(request, 'users/training.html', {
            'username':    request.session.get('loggeduser'),
            'ds_errors':   ds_errors,
            'class_table': class_table,
            'total_train': total_train,
            'total_test':  total_test,
            'ready':       len(ds_errors) == 0 and total_train > 0,
        })

    # POST — actually train
    if ds_errors or total_train == 0:
        return render(request, 'users/training.html', {
            'username':    request.session.get('loggeduser'),
            'ds_errors':   ds_errors,
            'class_table': class_table,
            'total_train': total_train,
            'total_test':  total_test,
            'ready':       False,
        })

    try:
        train_gen = ImageDataGenerator(
            rescale=1./255, rotation_range=20, width_shift_range=0.2,
            height_shift_range=0.2, shear_range=0.15, zoom_range=0.2,
            horizontal_flip=True, fill_mode='nearest',
        ).flow_from_directory(
            TRAIN_DIR, target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE, class_mode='categorical', classes=CLASS_NAMES
        )

        test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
            TEST_DIR, target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE, class_mode='categorical',
            classes=CLASS_NAMES, shuffle=False
        )

        model = build_model()
        history = model.fit(
            train_gen,
            steps_per_epoch=max(1, total_train // BATCH_SIZE),
            epochs=EPOCHS,
            validation_data=test_gen,
            validation_steps=max(1, total_test // BATCH_SIZE),
            callbacks=[
                EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
                ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True),
            ],
        )

        # Accuracy chart
        fig1, ax1 = plt.subplots(figsize=(8, 4))
        ax1.plot(history.history['accuracy'],     'b-o', label='Train')
        ax1.plot(history.history['val_accuracy'], 'r-s', label='Validation')
        ax1.set_title('Accuracy per Epoch'); ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
        ax1.legend(); ax1.grid(True, alpha=0.3)
        acc_chart = _fig_to_b64(fig1)

        # Loss chart
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.plot(history.history['loss'],     'b-o', label='Train')
        ax2.plot(history.history['val_loss'], 'r-s', label='Validation')
        ax2.set_title('Loss per Epoch'); ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
        ax2.legend(); ax2.grid(True, alpha=0.3)
        loss_chart = _fig_to_b64(fig2)

        # Confusion matrix
        test_gen.reset()
        steps  = max(1, total_test // BATCH_SIZE + 1)
        y_pred = np.argmax(model.predict(test_gen, steps=steps), axis=1)
        y_true = test_gen.classes[:len(y_pred)]
        cm     = confusion_matrix(y_true, y_pred)

        fig3, ax3 = plt.subplots(figsize=(9, 7))
        im = ax3.imshow(cm, interpolation='nearest', cmap='Blues')
        fig3.colorbar(im)
        ticks = np.arange(NUM_CLASSES)
        ax3.set_xticks(ticks); ax3.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
        ax3.set_yticks(ticks); ax3.set_yticklabels(CLASS_NAMES)
        thresh = cm.max() / 2.
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            ax3.text(j, i, cm[i,j], ha='center', va='center',
                     color='white' if cm[i,j] > thresh else 'black', fontsize=11)
        ax3.set_ylabel('True Label'); ax3.set_xlabel('Predicted Label')
        ax3.set_title('Confusion Matrix'); fig3.tight_layout()
        cm_chart = _fig_to_b64(fig3)

        # Per-class report
        report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
        report_rows = [{
            'name': c,
            'precision': f"{report[c]['precision']:.3f}",
            'recall':    f"{report[c]['recall']:.3f}",
            'f1':        f"{report[c]['f1-score']:.3f}",
            'support':   int(report[c]['support']),
        } for c in CLASS_NAMES]

        return render(request, 'users/training.html', {
            'username':    request.session.get('loggeduser'),
            'trained':     True,
            'acc_chart':   acc_chart,
            'loss_chart':  loss_chart,
            'cm_chart':    cm_chart,
            'report_rows': report_rows,
            'final_acc':   f"{max(history.history['val_accuracy']) * 100:.2f}",
            'final_loss':  f"{min(history.history['val_loss']):.4f}",
            'class_names': CLASS_NAMES,
        })

    except Exception as e:
        return render(request, 'users/training.html', {
            'username':    request.session.get('loggeduser'),
            'ds_errors':   [f"Training failed: {str(e)}"],
            'class_table': class_table,
            'total_train': total_train,
            'total_test':  total_test,
            'ready':       False,
        })


# ── Prediction ─────────────────────────────────────────────────────────────────
def predictions(request):
    if 'loggeduser' not in request.session:
        return redirect('UserLogin')

    predicted_class = confidence_scores = file_url = error_msg = wbc_description = None

    if request.method == 'POST' and request.FILES.get('image'):
        try:
            if not os.path.exists(MODEL_PATH):
                error_msg = "Model not trained yet. Please train the model first."
            else:
                model = load_model(MODEL_PATH)
                upload_dir = os.path.join(settings.MEDIA_ROOT, 'uploads')
                os.makedirs(upload_dir, exist_ok=True)
                fs = FileSystemStorage(location=upload_dir)
                filename = fs.save(request.FILES['image'].name, request.FILES['image'])
                file_url = settings.MEDIA_URL + 'uploads/' + filename

                img  = Image.open(os.path.join(upload_dir, filename)).convert('RGB')
                arr  = np.expand_dims(np.array(img.resize((IMG_SIZE, IMG_SIZE))) / 255.0, 0)
                preds = model.predict(arr)[0]
                pred_idx = int(np.argmax(preds))
                predicted_class = CLASS_NAMES[pred_idx]
                wbc_description = WBC_INFO[predicted_class]
                confidence_scores = sorted(
                    [{'class': CLASS_NAMES[i], 'score': f"{preds[i]*100:.2f}",
                      'bar': int(preds[i]*100)} for i in range(NUM_CLASSES)],
                    key=lambda x: float(x['score']), reverse=True
                )
        except Exception as e:
            error_msg = f"Prediction failed: {e}"

    return render(request, 'users/detection.html', {
        'username':        request.session.get('loggeduser'),
        'predicted_class': predicted_class,
        'image_url':       file_url,
        'confidence_scores': confidence_scores,
        'wbc_description': wbc_description,
        'error_msg':       error_msg,
    })
