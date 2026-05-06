"""
train_classifier.py
===================
貓咪情緒分類模型訓練腳本（針對 Roboflow Multi-Class Classification 格式）

【資料集格式說明】
  本腳本針對從 Roboflow 匯出的 Multi-Class Classification 格式設計。
  每個 split 目錄（train/valid/test）結構如下：
    train/
      _classes.csv          ← 標籤對應表 (CSV)
      00000001_xxx.jpg
      00000002_xxx.jpg
      ...
  CSV 格式（一熱編碼）：
    filename, Unlabeled, angry, attentive, no clear emotion recognizable, relaxed, sad, uncomfortable
    00000001.jpg, 0, 0, 0, 0, 1, 0, 0

【情緒類別（共 7 類）】
  Unlabeled / angry / attentive / no clear emotion recognizable / relaxed / sad / uncomfortable

【執行方式】
  python train_classifier.py
  python train_classifier.py --data_dir "./Cat Emotions.v1i.multiclass" --epochs 30
"""

import os
import csv
import argparse
import copy
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# 預設超參數
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_DATA_DIR    = "./Cat Emotions.v1i.multiclass"
DEFAULT_EPOCHS      = 30
DEFAULT_BATCH_SIZE  = 32
DEFAULT_LR          = 3e-4
DEFAULT_NUM_WORKERS = 0          # Windows 多進程 DataLoader 容易出錯，預設 0
DEFAULT_OUTPUT_PATH = "best_emotion_model.pth"

# 訓練時略過 "Unlabeled" 類別（無法提供有效監督信號）
SKIP_CLASSES = {"Unlabeled"}


# ─────────────────────────────────────────────────────────────────────────────
# 自定義 Dataset：從 _classes.csv 一熱編碼標籤讀取
# ─────────────────────────────────────────────────────────────────────────────
class CatEmotionDataset(Dataset):
    """
    讀取 Roboflow Multi-Class Classification 格式的貓咪情緒資料集。

    Args:
        split_dir   : 包含圖片與 _classes.csv 的目錄路徑
        class_names : 情緒類別名稱列表（不含 Unlabeled）
        transform   : torchvision 影像前處理管線
    """

    def __init__(self, split_dir: str, class_names: list, transform=None):
        self.split_dir   = split_dir
        self.class_names = class_names
        self.transform   = transform
        self.samples     = []  # List of (image_path, label_idx)

        # ── 建立 class_name → label_index 的映射 ──
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}

        # ── 解析 _classes.csv ──
        csv_path = os.path.join(split_dir, "_classes.csv")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"找不到標籤檔案：{csv_path}")

        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            # Roboflow CSV 欄位名稱含前置空白（如 " angry"），需保留原始 key 用於 row.get()
            # 建立「去空白名稱 → 原始欄位名稱」的映射
            stripped_to_original = {
                col.strip(): col for col in reader.fieldnames[1:]
            }

            for row in reader:
                # filename 欄位（第一欄）
                filename = row[reader.fieldnames[0]].strip()
                img_path = os.path.join(split_dir, filename)

                if not os.path.isfile(img_path):
                    # 部分圖片可能已刪除，跳過
                    continue

                # 找出 one-hot 中值為 1 的有效類別
                # 必須用原始欄位名稱（含空白）從 row 取值
                label_idx = None
                for stripped_name, original_col in stripped_to_original.items():
                    if stripped_name not in self.class_to_idx:
                        continue  # 略過 Unlabeled 或不在 class_to_idx 的類別
                    val = row.get(original_col, "0").strip()
                    if val == "1":
                        label_idx = self.class_to_idx[stripped_name]
                        break  # multi-class 取第一個有效標籤

                if label_idx is None:
                    # 全為 0（Unlabeled）或找不到有效類別，略過
                    continue

                self.samples.append((img_path, label_idx))

        print(f"[Dataset] {split_dir}: 載入 {len(self.samples)} 張有效樣本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ─────────────────────────────────────────────────────────────────────────────
# 影像前處理管線
# ─────────────────────────────────────────────────────────────────────────────
def get_transforms():
    """
    回傳訓練與驗證的影像前處理管線。

    訓練集：加入隨機增強提升泛化能力
    驗證集：僅做標準化，保持評估一致性
    """
    # ImageNet 標準均值與標準差（MobileNetV3 預訓練使用）
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomCrop(112),                       # 隨機裁剪增加位置多樣性
        transforms.RandomHorizontalFlip(p=0.5),           # 隨機水平翻轉
        transforms.RandomRotation(degrees=15),            # 隨機旋轉 ±15°
        transforms.ColorJitter(
            brightness=0.3,                               # 亮度擾動
            contrast=0.3,                                 # 對比擾動
            saturation=0.2,                               # 飽和度擾動
            hue=0.05,                                     # 色調擾動
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return train_transform, val_transform


# ─────────────────────────────────────────────────────────────────────────────
# 模型建構：MobileNetV3-small 遷移學習
# ─────────────────────────────────────────────────────────────────────────────
def build_model(num_classes: int, device: torch.device) -> nn.Module:
    """
    載入 MobileNetV3-small 預訓練模型，並替換最後一層分類器。

    Phase 1（初始訓練）：凍結特徵提取層，只訓練分類頭
    Phase 2（微調）    ：解凍全部層，以較小學習率微調

    Args:
        num_classes : 情緒類別數（不含 Unlabeled）
        device      : 訓練裝置

    Returns:
        修改後的 PyTorch 模型
    """
    model = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    )

    # 凍結特徵提取主幹（Phase 1）
    for param in model.features.parameters():
        param.requires_grad = False

    # 取出原始分類器輸入維度
    in_features = model.classifier[3].in_features  # MobileNetV3-small = 1024

    # 替換分類頭（加 Dropout 防止過擬合）
    model.classifier[3] = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )

    return model.to(device)


def unfreeze_backbone(model: nn.Module, lr: float, optimizer: optim.Optimizer):
    """
    Phase 2：解凍主幹，加入 param group 以更小學習率微調。
    實務上在訓練 1/3 Epoch 後才解凍，避免破壞預訓練特徵。
    """
    for param in model.features.parameters():
        param.requires_grad = True

    optimizer.add_param_group({
        "params": [p for p in model.features.parameters()],
        "lr": lr * 0.1,  # 主幹使用分類頭 1/10 的學習率
    })
    print("[INFO] 主幹網路已解凍，開始 Fine-tuning（學習率 ×0.1）。")


# ─────────────────────────────────────────────────────────────────────────────
# 訓練與驗證迴圈
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    """
    訓練一個 Epoch，使用 AMP 混合精度加速 CUDA 訓練。
    回傳 (avg_loss, accuracy)。
    """
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """
    驗證一個 Epoch，不計算梯度以提升速度。
    回傳 (avg_loss, accuracy)。
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# 主程式
# ─────────────────────────────────────────────────────────────────────────────
def main(args):

    # ── 1. 裝置選擇 ────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[INFO] 使用裝置：{device}")

    # ── 2. 解析情緒類別（從 train/_classes.csv 的標頭取得，排除 Unlabeled）──
    train_csv = os.path.join(args.data_dir, "train", "_classes.csv")
    if not os.path.isfile(train_csv):
        raise FileNotFoundError(f"找不到訓練標籤檔：{train_csv}")

    with open(train_csv, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)  # 讀取 CSV 標頭

    # 取出所有類別（去除空白），排除 filename 欄（第 0 欄）與 SKIP_CLASSES
    # 注意：Roboflow CSV 欄位名稱含前置空白，必須 strip()
    all_classes  = [col.strip() for col in header[1:]]
    class_names  = [c for c in all_classes if c not in SKIP_CLASSES]
    num_classes  = len(class_names)

    print(f"[INFO] 有效情緒類別（共 {num_classes} 類）：{class_names}")

    # 儲存類別名稱，供推論模組（inference_engine.py）載入
    class_names_path = os.path.join(os.path.dirname(args.output) or ".", "class_names.txt")
    with open(class_names_path, "w", encoding="utf-8") as f:
        f.write("\n".join(class_names))
    print(f"[INFO] 類別名稱已儲存至：{class_names_path}")

    # ── 3. Dataset & DataLoader ────────────────────────────────────────────
    train_tf, val_tf = get_transforms()

    train_dataset = CatEmotionDataset(
        split_dir=os.path.join(args.data_dir, "train"),
        class_names=class_names,
        transform=train_tf,
    )
    val_dataset = CatEmotionDataset(
        split_dir=os.path.join(args.data_dir, "valid"),
        class_names=class_names,
        transform=val_tf,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ── 4. 模型 ───────────────────────────────────────────────────────────
    model = build_model(num_classes, device)
    print(f"[INFO] MobileNetV3-small 已載入（輸出 {num_classes} 類）。")

    # ── 5. Loss / Optimizer / Scheduler ───────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label Smoothing 降低過信心

    # Phase 1：只優化分類頭
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )

    # CosineAnnealingLR：讓學習率平滑衰減
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # AMP GradScaler（僅 CUDA 有效）
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    unfreeze_epoch = args.epochs // 3  # 第 1/3 處解凍主幹

    # ── 6. 訓練迴圈 ───────────────────────────────────────────────────────
    best_val_loss = float("inf")
    best_weights  = copy.deepcopy(model.state_dict())

    print(f"\n{'='*65}")
    print(f"  訓練開始：共 {args.epochs} Epoch，Batch={args.batch_size}，LR={args.lr}")
    print(f"  Phase 2 解凍：第 {unfreeze_epoch + 1} Epoch")
    print(f"{'='*65}\n")

    for epoch in range(1, args.epochs + 1):

        # Phase 2：解凍主幹
        if epoch == unfreeze_epoch + 1:
            unfreeze_backbone(model, args.lr, optimizer)

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch:03d}/{args.epochs}] "
            f"| Train Loss={train_loss:.4f} Acc={train_acc:.4f} "
            f"| Val   Loss={val_loss:.4f} Acc={val_acc:.4f} "
            f"| LR={scheduler.get_last_lr()[0]:.2e} "
            f"| {elapsed:.1f}s"
        )

        # 儲存最佳模型（依 Val Loss 判斷）
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights  = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "epoch":            epoch,
                    "model_state_dict": best_weights,
                    "val_loss":         best_val_loss,
                    "val_acc":          val_acc,
                    "class_names":      class_names,
                    "num_classes":      num_classes,
                },
                args.output,
            )
            print(f"  [BEST] Val Loss={best_val_loss:.4f} -> {args.output}")

    print(f"\n{'='*65}")
    print(f"  訓練完成！最佳 Val Loss：{best_val_loss:.4f}")
    print(f"  模型已儲存至：{args.output}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="貓咪情緒分類訓練腳本（Roboflow 多分類格式）")
    parser.add_argument("--data_dir",    type=str,   default=DEFAULT_DATA_DIR,
                        help="資料集根目錄（含 train/valid/test 子目錄）")
    parser.add_argument("--epochs",      type=int,   default=DEFAULT_EPOCHS,
                        help="訓練 Epoch 數")
    parser.add_argument("--batch_size",  type=int,   default=DEFAULT_BATCH_SIZE,
                        help="Batch Size")
    parser.add_argument("--lr",          type=float, default=DEFAULT_LR,
                        help="初始學習率")
    parser.add_argument("--num_workers", type=int,   default=DEFAULT_NUM_WORKERS,
                        help="DataLoader 並行 Worker 數（Windows 建議設 0）")
    parser.add_argument("--output",      type=str,   default=DEFAULT_OUTPUT_PATH,
                        help="最佳模型儲存路徑")
    args = parser.parse_args()
    main(args)
