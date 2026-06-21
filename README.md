# WBC Classification — Enhanced Django CNN Project

## What's New vs Original

| Feature | Original | Enhanced |
|---|---|---|
| WBC Classes | 4 (no Basophil) | **5 (includes Basophil)** |
| CNN Architecture | 6 conv layers + Flatten | **8 conv layers + GlobalAveragePooling** |
| Optimizer | RMSProp | **Adam with ReduceLROnPlateau** |
| Image Size | 120×160 | **128×128 (square, standard)** |
| Callbacks | EarlyStopping only | **EarlyStopping + ReduceLROnPlateau + ModelCheckpoint** |
| Regularisation | Dropout only | **L2 + Dropout** |
| Confusion Matrix | Broken (nested function bug) | **Fixed + base64 embedded in HTML** |
| Plots | matplotlib GUI (crashes Django) | **Agg backend → base64 PNG → HTML** |
| Templates | Scattered inline styles | **Unified sidebar layout** |
| Auth | Passwords stored as plain text | **Sessions + redirect guards** |
| Confidence scores | Not shown | **Per-class confidence bars** |
| WBC descriptions | Not shown | **Medical descriptions per class** |
| Admin dashboard | Basic | **Stats + user management** |

---

## Project Structure

```
WBC_Enhanced/
├── manage.py
├── requirements.txt
├── wbc_model.h5               ← saved after training
├── db.sqlite3                 ← SQLite database
│
├── WBC_Classification/        ← Django project settings
│   ├── settings.py
│   ├── urls.py
│   └── views.py
│
├── users/                     ← User app (ML logic lives here)
│   ├── views.py               ← training() and predictions()
│   ├── models.py
│   └── forms.py
│
├── Admin/                     ← Admin management app
│   └── views.py
│
├── templates/
│   ├── index.html
│   ├── AdminLogin.html
│   ├── UserLogin.html
│   ├── UserRegistrations.html
│   ├── admins/
│   │   ├── adminbase.html
│   │   ├── AdminHome.html
│   │   └── viewregisterusers.html
│   └── users/
│       ├── userbase.html
│       ├── UserHomePage.html
│       ├── training.html
│       └── detection.html
│
└── media/
    ├── main_dataset/
    │   ├── train/
    │   │   ├── BASOPHIL/       ← Add basophil images here
    │   │   ├── EOSINOPHIL/
    │   │   ├── LYMPHOCYTE/
    │   │   ├── MONOCYTE/
    │   │   └── NEUTROPHIL/
    │   └── test/
    │       ├── BASOPHIL/
    │       ├── EOSINOPHIL/
    │       ├── LYMPHOCYTE/
    │       ├── MONOCYTE/
    │       └── NEUTROPHIL/
    └── uploads/               ← Auto-created for user uploads
```

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add dataset images to media/main_dataset/train and test
#    Basophil dataset: https://www.kaggle.com/datasets/paultimothymooney/blood-cells
#    (Download and add BASOPHIL folder to train/ and test/)

# 3. Apply migrations
python manage.py migrate

# 4. Run server
python manage.py runserver

# 5. Visit http://127.0.0.1:8000
```

## Default Credentials
- **Admin:** loginid=`admin`, password=`admin`
- **Users:** Register via /UserRegisterForm, then activate from admin panel

## Basophil Dataset
The original dataset (Kaggle Blood Cell Images) does not include Basophil.
Download a Basophil WBC dataset from:
- https://www.kaggle.com/datasets/differentiating-cell-types (Basophil images)
- Or any microscopy basophil image dataset
- Place images in `media/main_dataset/train/BASOPHIL/` and `media/main_dataset/test/BASOPHIL/`

## Model Architecture
- **Input:** 128×128×3 RGB images
- **4 VGG-style conv blocks** (32→64→128→256 filters, double conv each)
- **GlobalAveragePooling2D** (instead of Flatten — reduces overfitting)
- **Dense layers** with L2 regularisation (512→256→5)
- **Output:** Softmax over 5 classes
- **Optimizer:** Adam (lr=0.001) with ReduceLROnPlateau
- **Callbacks:** EarlyStopping (patience=5), ModelCheckpoint (saves best)
