# Phân tích & Phương pháp cải thiện độ chính xác Model Emotion Detection

## 📊 Hiện trạng Model

| Thông số | Giá trị |
|---|---|
| **Model** | Swin-T (pretrained ImageNet) |
| **Dataset** | RAF-DB Basic6 (12,135 ảnh) |
| **Train/Val/Test** | 8,773 / 974 / 2,388 |
| **Số classes** | 6 (Surprise, Fear, Disgust, Happiness, Sadness, Anger) |
| **Optimizer** | AdamW (lr=1e-4, weight_decay=0.01) |
| **Loss** | CrossEntropyLoss (class weights + label smoothing 0.1) |
| **Scheduler** | CosineAnnealingLR |
| **Epochs** | 25 (early stop tại epoch 17) |
| **Batch Size** | 64 (config) / 128 (thực tế training) |
| **Image Size** | 224×224 |
| **Best Val Acc** | **86.34%** |
| **Test Accuracy** | **87.10%** |

### Kết quả chi tiết trên Test Set

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| **0 - Surprise** | 0.84 | 0.88 | 0.86 | 329 |
| **1 - Fear** | 0.45 | 0.66 | 0.54 | 74 |
| **2 - Disgust** | 0.61 | 0.68 | 0.64 | 160 |
| **3 - Happiness** | 0.98 | 0.92 | 0.95 | 1185 |
| **4 - Sadness** | 0.87 | 0.88 | 0.87 | 478 |
| **5 - Anger** | 0.78 | 0.76 | 0.77 | 162 |
| **macro avg** | 0.75 | 0.80 | 0.77 | 2388 |
| **weighted avg** | 0.88 | 0.87 | 0.88 | 2388 |

---

## 🔍 Phân tích các vấn đề chính

### 1. Mất cân bằng dữ liệu nghiêm trọng
```
Happiness: 4,772 (48.9%)  ← Chiếm gần nửa dataset
Fear:        281 (2.9%)   ← Chỉ có 74 ảnh test!
Disgust:     717 (7.4%)
Anger:       705 (7.2%)
```
> [!WARNING]
> Class **Fear** chỉ có 281 ảnh train và 74 ảnh test — quá ít để model học hiệu quả! Precision chỉ đạt **0.45** (thấp nhất).

### 2. Data Augmentation quá yếu
Transform hiện tại chỉ gồm:
- `RandomHorizontalFlip(0.5)` — cơ bản
- `RandomRotation(5)` — góc xoay quá nhỏ
- `ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)` — mức biến đổi quá nhẹ

> [!NOTE]
> Với bài toán nhận diện cảm xúc khuôn mặt, augmentation mạnh hơn sẽ giúp model tổng quát hóa tốt hơn.

### 3. Model head quá đơn giản
```python
model.head = nn.Linear(in_features, num_classes)  # Chỉ 1 layer Linear
```
> Không có dropout, batch norm, hay hidden layer — dễ overfit.

### 4. Overfitting rõ rệt
- Train Acc epoch 17: **97.58%**
- Val Acc epoch 12 (best): **86.34%**
- Gap: **~11%** → Dấu hiệu overfitting rõ ràng

### 5. Early stopping dựa trên val_loss thay vì val_acc
Model hiện tại save best dựa trên `val_loss` nhưng val_acc có thể cao hơn ở epoch khác (epoch 15 đạt 87.58% val_acc nhưng không phải best val_loss).

---

## 🚀 Các phương pháp cải thiện độ chính xác

### Phương pháp 1: Tăng cường Data Augmentation 🔥

Đây là cải tiến có **tác động lớn nhất** và **dễ thực hiện nhất**.

```python
def get_train_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),           # Resize lớn hơn trước
        transforms.RandomCrop(224),               # Random crop thay vì trực tiếp resize
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),            # Tăng góc xoay: 5 → 15
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),                 # Dịch chuyển ảnh
            scale=(0.9, 1.1),                     # Thay đổi scale
        ),
        transforms.ColorJitter(
            brightness=0.3,                        # Tăng: 0.1 → 0.3
            contrast=0.3,                          # Tăng: 0.1 → 0.3
            saturation=0.3,                        # Tăng: 0.1 → 0.3
            hue=0.1,                               # Thêm hue
        ),
        transforms.RandomGrayscale(p=0.1),        # Random chuyển grayscale
        transforms.RandomErasing(p=0.2),          # Random erasing (cutout)
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])
```

> [!TIP]
> Ngoài ra, có thể sử dụng **RandAugment** hoặc **AutoAugment** từ `torchvision.transforms` để tự động tìm augmentation tốt nhất.

---

### Phương pháp 2: Xử lý mất cân bằng dữ liệu tốt hơn 🔥

**a) Oversampling với WeightedRandomSampler:**
```python
from torch.utils.data import WeightedRandomSampler

# Tính weight cho từng sample
sample_weights = []
for _, label in train_dataset:
    sample_weights.append(1.0 / CLASS_COUNTS[label.item()])

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,  # Thay shuffle=True bằng sampler
    num_workers=NUM_WORKERS,
    pin_memory=True
)
```

**b) Focal Loss — giảm tác động của các sample dễ:**
```python
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # class weights
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss
```

---

### Phương pháp 3: Cải thiện Model Head 🔥

Thay thế single Linear bằng head phức tạp hơn:
```python
def create_swin_model(pretrained=True, num_classes=6):
    model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
    in_features = model.head.in_features
    
    # Multi-layer head với dropout
    model.head = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    
    return model.to(DEVICE)
```

---

### Phương pháp 4: Sử dụng Swin-B hoặc Swin-S thay vì Swin-T

```python
from torchvision.models import swin_s, Swin_S_Weights, swin_b, Swin_B_Weights

# Swin-S: 49.6M params (vs Swin-T: 27.5M)
model = swin_s(weights=Swin_S_Weights.IMAGENET1K_V1)

# Hoặc Swin-B: 87.8M params  
model = swin_b(weights=Swin_B_Weights.IMAGENET1K_V1)
```

> [!IMPORTANT]
> Model lớn hơn cần batch size nhỏ hơn và learning rate nhỏ hơn. Cần điều chỉnh hyperparameters phù hợp.

---

### Phương pháp 5: Fine-tuning Strategy — Freeze backbone ban đầu

```python
# Giai đoạn 1: Freeze backbone, chỉ train head (5 epochs)
for param in model.parameters():
    param.requires_grad = False
for param in model.head.parameters():
    param.requires_grad = True
# Train với lr=1e-3

# Giai đoạn 2: Unfreeze toàn bộ, train với lr nhỏ (20 epochs)
for param in model.parameters():
    param.requires_grad = True
# Train với lr=1e-5

# Giai đoạn 3 (optional): Discriminative learning rates
param_groups = [
    {'params': model.features.parameters(), 'lr': 1e-6},
    {'params': model.head.parameters(), 'lr': 1e-4},
]
optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
```

---

### Phương pháp 6: Cải thiện Learning Rate Schedule

Thay CosineAnnealingLR bằng **Warmup + Cosine Decay**:

```python
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR

# Option 1: OneCycleLR (thường cho kết quả tốt nhất)
scheduler = OneCycleLR(
    optimizer,
    max_lr=1e-4,
    epochs=NUM_EPOCHS,
    steps_per_epoch=len(train_loader),
    pct_start=0.1,        # 10% warmup
    anneal_strategy='cos'
)

# Option 2: Cosine Annealing with Warm Restarts
scheduler = CosineAnnealingWarmRestarts(
    optimizer, T_0=5, T_mult=2, eta_min=1e-7
)
```

---

### Phương pháp 7: Test Time Augmentation (TTA)

```python
def predict_with_tta(model, image, transform, n_augments=10):
    """Dự đoán với multiple augmented versions và lấy trung bình"""
    predictions = []
    
    for _ in range(n_augments):
        augmented = transform(image)
        with torch.no_grad():
            pred = model(augmented.unsqueeze(0).to(DEVICE))
            predictions.append(torch.softmax(pred, dim=1))
    
    avg_prediction = torch.stack(predictions).mean(dim=0)
    return avg_prediction.argmax(dim=1)
```

> [!TIP]
> TTA không cần train lại model, chỉ áp dụng khi inference. Thường tăng accuracy **1-3%**.

---

### Phương pháp 8: Mixup / CutMix Augmentation

```python
def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
```

---

### Phương pháp 9: Knowledge Distillation

Sử dụng model lớn (teacher) để hướng dẫn model nhỏ (student):
1. Train một **Swin-B** (teacher) trước
2. Dùng soft labels từ teacher để train **Swin-T** (student)

```python
def distillation_loss(student_logits, teacher_logits, labels, T=4, alpha=0.7):
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction='batchmean'
    ) * T * T
    
    hard_loss = F.cross_entropy(student_logits, labels)
    
    return alpha * soft_loss + (1 - alpha) * hard_loss
```

---

### Phương pháp 10: Ensemble Models

Kết hợp nhiều model để tăng accuracy:

```python
class EnsembleModel(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)
    
    def forward(self, x):
        outputs = [torch.softmax(model(x), dim=1) for model in self.models]
        avg_output = torch.stack(outputs).mean(dim=0)
        return avg_output
```

---

### Phương pháp 11: Tăng số Epochs và điều chỉnh Early Stopping

```python
NUM_EPOCHS = 50                   # Tăng từ 25 → 50
EARLY_STOPPING_PATIENCE = 10     # Tăng từ 5 → 10

# Đổi early stopping sang monitor val_acc thay vì val_loss
early_stopping = EarlyStopping(
    patience=10,
    mode='max',      # Theo dõi accuracy (max) thay vì loss (min)
    verbose=True
)
```

---

## 📋 Thứ tự ưu tiên thực hiện

| # | Phương pháp | Độ khó | Tác động dự kiến | Ghi chú |
|---|---|---|---|---|
| 1 | **Tăng cường Data Augmentation** | ⭐ Dễ | +2~4% | Ưu tiên cao nhất |
| 2 | **WeightedRandomSampler** | ⭐ Dễ | +1~3% | Xử lý imbalance |
| 3 | **Cải thiện Model Head** | ⭐ Dễ | +1~2% | Thêm dropout, BN |
| 4 | **Focal Loss** | ⭐⭐ TB | +1~2% | Thay CrossEntropyLoss |
| 5 | **Fine-tuning Strategy** | ⭐⭐ TB | +1~3% | Freeze + unfreeze |
| 6 | **LR Schedule (OneCycleLR)** | ⭐ Dễ | +0.5~1.5% | Thay CosineAnnealing |
| 7 | **TTA** | ⭐ Dễ | +1~3% | Chỉ cần khi inference |
| 8 | **Mixup/CutMix** | ⭐⭐ TB | +1~2% | Augmentation mạnh |
| 9 | **Swin-S/B** | ⭐⭐ TB | +2~4% | Cần GPU mạnh hơn |
| 10 | **Ensemble** | ⭐⭐⭐ Khó | +2~5% | Cần train nhiều model |
| 11 | **Knowledge Distillation** | ⭐⭐⭐ Khó | +1~3% | Cần teacher model |

> [!IMPORTANT]
> Nên bắt đầu từ phương pháp **1, 2, 3** vì chúng dễ thực hiện nhất và có tác động lớn. Kết hợp cả 3 có thể tăng accuracy từ **87% → 91~93%**.

---

## 🎯 Kết luận

Model hiện tại đạt **87.10% test accuracy** với Swin-T trên RAF-DB 6 classes. Các điểm yếu chính là:

1. **Data augmentation quá yếu** → Model overfit (train 97%, val 86%)
2. **Xử lý class imbalance chưa hiệu quả** → Fear chỉ đạt 45% precision
3. **Model head quá đơn giản** → Thiếu regularization

Bằng cách áp dụng các phương pháp trên theo thứ tự ưu tiên, có thể nâng accuracy lên **90-93%+** trên test set.
