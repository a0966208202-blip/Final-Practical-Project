import os
import cv2       # OpenCV：負責影像的彩色映射（Colormap）與圖像疊加混合 # 紅色是「對預測類別最重要的區域」，藍色是關注度低
import matplotlib
matplotlib.use("Agg")          # 不開視窗，只存檔
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms

# 設定 Matplotlib 使用微軟正黑體，解決圖表中文亂碼問題（放最前面，所有圖都生效）
matplotlib.rc('font', family='Microsoft JhengHei')
# 修正座標軸負號「-」顯示為方框的 Bug
matplotlib.rcParams['axes.unicode_minus'] = False


# ==========================================
# 1. 系統硬體檢測
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- 系統硬體偵測中 ---")
print(f"目前使用的裝置: {device}")
if device.type == 'cuda':
    print(f"GPU 型號: {torch.cuda.get_device_name(0)}")
print("--------------------\n")

# ==========================================
# 2. 設定專案路徑與參數
# ==========================================
BASE_PATH = r"C:\Users\User\OneDrive\Desktop\Pytorch CNN-demo\Data"
TRAIN_CSV = r"C:\Users\User\OneDrive\Desktop\Pytorch CNN-demo\Train_label.csv"
TEST_CSV = r"C:\Users\User\OneDrive\Desktop\Pytorch CNN-demo\Test_label.csv"
RESULT_DIR = r"C:\Users\User\OneDrive\Desktop\Pytorch CNN-demo\result\ResNet20_result"
os.makedirs(RESULT_DIR, exist_ok=True)   # 資料夾不存在就自動建立

IMG_SIZE = (224, 224)        # ResNet20 是全卷積 + 全局池化，任何尺寸都能跑；想加速可改 (128, 128)
BATCH_SIZE = 32
EPOCHS = 20                  # 從頭訓練可能偏少，看曲線再決定要不要加
LEARNING_RATE = 1e-3         # 從頭訓練不需要像微調那樣壓低學習率
MODEL_PATH = "best_resnet20.pth"

# 沿用 ImageNet 的均值與標準差做正規化（ResNet20 從頭訓練，沒有硬性要求，但維持一致方便比較）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def denormalize(tensor):
    """
    把 Normalize 過的張量 [N,C,H,W] 還原成 0~1 的影像，
    供 SHAP 繪圖使用（否則顏色會怪怪的）。
    """
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(1, 3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)


# ==========================================
# 3. 定義資料集與預處理 (Custom Dataset)
# ==========================================
class CatDogDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 取得檔名與標籤 (假設第一欄檔名，第二欄標籤)
        img_name = os.path.join(self.img_dir, str(self.df.iloc[idx, 0]))
        image = Image.open(img_name).convert('RGB')
        label = int(self.df.iloc[idx, 1])

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)

train_transforms = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
test_transforms = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

train_dir = os.path.join(BASE_PATH, "Train")
train_full = CatDogDataset(TRAIN_CSV, train_dir, transform=train_transforms)
val_full = CatDogDataset(TRAIN_CSV, train_dir, transform=test_transforms)
test_dataset = CatDogDataset(TEST_CSV, os.path.join(BASE_PATH, "Test"), transform=test_transforms)

# 依標籤比例切出 20% 當驗證集
train_idx, val_idx = train_test_split(
    list(range(len(train_full))), test_size=0.2,
    stratify=train_full.df.iloc[:, 1], random_state=42
)
train_dataset = Subset(train_full, train_idx)
val_dataset = Subset(val_full, val_idx)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"訓練集樣本數: {len(train_dataset)}")
print(f"驗證集樣本數: {len(val_dataset)}")
print(f"測試集樣本數: {len(test_dataset)}\n")

# ==========================================
# 4. 建立深度學習模型架構 (ResNet20，從頭訓練)
# ==========================================
class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # 尺寸或通道數改變時，捷徑分支用 1x1 卷積對齊
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)      # 不用 +=，避免 inplace 問題
        return F.relu(out)


class ResNet20Net(nn.Module):
    def __init__(self, num_blocks=(3, 3, 3)):
        super(ResNet20Net, self).__init__()
        self.in_planes = 16

        # 特徵提取層：stem + 3 個 stage（共 1+18 層卷積，加最後 FC = 20 層）
        # 輸出 shape [B, 64, 56, 56]（輸入 224x224 時）
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
            self._make_layer(16, num_blocks[0], stride=1),
            self._make_layer(32, num_blocks[1], stride=2),
            self._make_layer(64, num_blocks[2], stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))   # 全局平均池化 → [B, 64, 1, 1]

        # 分類層：維持二元分類 + Sigmoid，BCELoss 流程不用改
        self.classifier = nn.Sequential(
            nn.Linear(64, 1),
            nn.Sigmoid()   # 輸出 0~1 機率
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

model = ResNet20Net().to(device)
print(model) # 顯示模型結構

# 設定損失函數與優化器
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 5. 執行訓練迴圈 (Training Loop)
# ==========================================
print("\n--- 開始訓練流程 ---")
best_val_loss = float('inf')
history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device).unsqueeze(1)

        # 梯度歸零
        optimizer.zero_grad()
        # 正向傳播
        outputs = model(images)
        loss = criterion(outputs, labels)
        # 反向傳播與優化
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        # 計算準確率
        predicted = (outputs > 0.5).float()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss:.4f} - Acc: {epoch_acc:.2f}%")

    model.eval()
    val_loss, val_correct = 0.0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            outputs = model(images)
            val_loss += criterion(outputs, labels).item() * labels.size(0)
            val_correct += ((outputs > 0.5).float() == labels).sum().item()
    val_loss /= len(val_dataset)
    val_acc = 100 * val_correct / len(val_dataset)
    print(f"    Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.2f}%")

    history['train_loss'].append(epoch_loss)
    history['val_loss'].append(val_loss)
    history['train_acc'].append(epoch_acc)
    history['val_acc'].append(val_acc)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), MODEL_PATH)

# ==========================================
# 繪製 Loss / Accuracy 曲線
# ==========================================
epochs_range = range(1, EPOCHS + 1)
best_epoch = int(np.argmin(history['val_loss'])) + 1   # 最佳模型（val loss 最低）對應的 epoch

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss 曲線
ax1.plot(epochs_range, history['train_loss'], 'o-', label='Train Loss')
ax1.plot(epochs_range, history['val_loss'], 's-', label='Val Loss')
ax1.axvline(best_epoch, color='gray', linestyle='--', alpha=0.6, label=f'Best Epoch ({best_epoch})')
ax1.set_title('Loss 曲線')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Accuracy 曲線
ax2.plot(epochs_range, history['train_acc'], 'o-', label='Train Acc')
ax2.plot(epochs_range, history['val_acc'], 's-', label='Val Acc')
ax2.axvline(best_epoch, color='gray', linestyle='--', alpha=0.6, label=f'Best Epoch ({best_epoch})')
ax2.set_title('Accuracy 曲線')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "training_curves.png"), dpi=150, bbox_inches='tight')
plt.close()

# ==========================================
# 6. 預測與評估
# ==========================================
print("\n--- 開始預測與產生分析報表 ---")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        preds = (outputs > 0.5).float().cpu().numpy()

        y_pred.extend(preds.flatten())
        y_true.extend(labels.numpy())

# 繪製混淆矩陣
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Cat (0)', 'Dog (1)'],
            yticklabels=['Cat (0)', 'Dog (1)'])
plt.title('ResNet20 Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches='tight')
plt.close()

# 輸出最終指標
test_acc = np.mean(np.array(y_pred) == np.array(y_true)) * 100
report_str = classification_report(y_true, y_pred, labels=[0, 1], target_names=['Cat', 'Dog'])
print("\n測試集準確率 (Accuracy): {:.2f}%".format(test_acc))
print("\n詳細分類報告：")
print(report_str)

# 把結果存成 txt
result_txt_path = os.path.join(RESULT_DIR, "results.txt")
with open(result_txt_path, "w", encoding="utf-8") as f:
    f.write(f"測試集準確率 (Accuracy): {test_acc:.2f}%\n\n")
    f.write("詳細分類報告：\n")
    f.write(report_str)

print(f"結果已存至: {result_txt_path}")

# ==========================================
# 獨立 Cell：篩選貓狗各 5 張並執行 SHAP
# ==========================================
print("--- 開始篩選測試集資料 ---")

# 確保模型在評估模式
model.eval()

# 建立兩個容器來分別裝貓和狗的圖片
cats_images = []
dogs_images = []

# 遍歷測試集尋找符合的圖片
# 假設標籤 0 是 Cat，1 是 Dog
for images, labels in test_loader:
    for img, lbl in zip(images, labels):
        label_val = int(lbl.item())

        if label_val == 0 and len(cats_images) < 5:
            cats_images.append(img)
        elif label_val == 1 and len(dogs_images) < 5:
            dogs_images.append(img)

    # 如果兩邊都集滿 5 張了，就提早結束迴圈
    if len(cats_images) == 5 and len(dogs_images) == 5:
        break

print(f"成功收集 - 貓咪圖片: {len(cats_images)} 張, 狗狗圖片: {len(dogs_images)} 張")

# 將 list 轉換回 PyTorch 張量 (Tensor) 並移至 GPU/CPU
# 總共 10 張，前 5 張是貓，後 5 張是狗
selected_images = torch.stack(cats_images + dogs_images).to(device)

# 1. 準備背景資料 (用訓練集的一個 batch 的前 16 張)
background_images, _ = next(iter(train_loader))
background_images = background_images[:16].to(device)

# 2. 建立 SHAP 解釋器
print("\n正在初始化 SHAP 解釋器...")
# 使用 GradientExplainer：只用 autograd 算梯度，不掛模組 hook，
# 避免 DeepExplainer 的 full_backward_hook 與 inplace 運算衝突。
explainer = shap.GradientExplainer(model, background_images)

# 3. 計算這 10 張圖的 SHAP 值
print("正在計算 SHAP 值，請耐心等候...")
shap_values = explainer.shap_values(selected_images)

# 4. 維度轉換 (從 PyTorch 的 Channel-First 轉成 畫圖用的 Channel-Last)
# 先把 Normalize 還原成 0~1 的原始顏色再畫圖
test_images_vis = denormalize(selected_images).cpu().permute(0, 2, 3, 1).numpy()

sv = shap_values[0] if isinstance(shap_values, list) else shap_values
sv = np.asarray(sv)

if sv.ndim == 5:          # (N, C, H, W, 1)
    sv = sv[..., 0]

shap_values_vis = sv.transpose(0, 2, 3, 1)   # (N, H, W, C)

# 5. 繪製結果
print("\n正在繪製 SHAP 解釋圖...")
print("提示：前 5 列為貓咪圖片，後 5 列為狗狗圖片")

shap.image_plot(shap_values_vis, test_images_vis, show=False)
plt.savefig(os.path.join(RESULT_DIR, "shap.png"), dpi=150, bbox_inches='tight')
plt.close()


# ============================================================
# GradCAM 類別
# 核心概念：Grad-CAM 透過「哪些像素讓某個 channel 的梯度變大」
#           來反推模型的視覺注意力在哪裡。
# ============================================================

class GradCAM:
    def __init__(self, model, target_layer):
        """
        建立 GradCAM 物件。

        原理說明：
          我們希望知道某個卷積層的「特徵圖（activations）」，
          以及「預測結果對這些特徵圖的梯度（gradients）」。
          但 PyTorch 的計算圖不會預設保留中間層的值，
          所以我們用「鉤子（Hook）」在計算途中抓下來。

        這個版本只掛一個「前向鉤子」：
          前向傳播時同時存下特徵圖，並直接對該特徵圖張量註冊梯度鉤子。
          比 register_full_backward_hook 穩定，
          不會在有殘差連接的網路上出錯。

        :param model:        已訓練好的 CNN 模型
        :param target_layer: 要觀察的卷積層，通常選最後一層
        """
        self.model = model
        self.gradients = None   # 反向傳播時，梯度會存在這裡
        self.activations = None # 前向傳播時，特徵圖會存在這裡

        # ── 前向鉤子 ──────────────────────────────────────────
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, input, output):
        """
        前向鉤子的回呼函式：存下特徵圖，並替這張特徵圖註冊「梯度鉤子」。
        特徵圖 shape：[Batch, Channel, H, W]
          - ResNet20 最後一個 stage：Channel = 64，H, W = 56×56（輸入 224 時）
        """
        self.activations = output
        if output.requires_grad:
            # 之後 backward() 時，梯度流過這張特徵圖就會呼叫 _save_gradient
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        """
        張量梯度鉤子的回呼函式。
        grad 就是「損失值對這層輸出的偏微分」，shape 同為 [Batch, Channel, H, W]。
        """
        self.gradients = grad

    def generate(self, input_tensor, class_idx=None):
        """
        對一張圖片執行 Grad-CAM，輸出熱力圖。

        完整運算流程：
          1. 前向傳播 → 取得預測機率，同時鉤子存下 activations
          2. 反向傳播 → 鉤子存下 gradients
          3. GAP：對每個 channel 的梯度取空間平均 → 權重 weights
          4. 加權求和：weights × activations → 初版熱力圖 cam
          5. ReLU：只保留「對預測有正向貢獻」的區域
          6. 插值放大到輸入尺寸
          7. 正規化到 [0, 1]

        :param input_tensor: 前處理後的影像張量，shape = [1, C, H, W]
        :param class_idx:    想解釋的類別 (0=貓, 1=狗)，None 表示自動判斷
        :return: (cam, class_idx, prob)
        """
        # ── Step 0：準備 ──────────────────────────────────────
        self.model.eval()
        self.gradients = None
        self.activations = None
        input_tensor = input_tensor.clone().requires_grad_(True)

        # ── Step 1：前向傳播 ──────────────────────────────────
        output = self.model(input_tensor)
        prob = output.item()  # .item() 將單元素 tensor 轉為 Python float

        # ── 決定要解釋哪個類別 ───────────────────────────────
        #   >0.5 → 模型認為是「狗」(class 1)
        #   ≤0.5 → 模型認為是「貓」(class 0)
        if class_idx is None:
            class_idx = 1 if prob > 0.5 else 0

        # ── Step 2：反向傳播 ──────────────────────────────────
        self.model.zero_grad()

        if class_idx == 1:
            # 解釋「為何模型認為這是狗」：對 prob 求導
            output.backward()
        else:
            # 解釋「為何模型認為這是貓」：對 (1 - prob) 求導
            (1.0 - output).backward()

        # ── 安全檢查 ─────────────────────────────────────────
        if self.gradients is None or self.activations is None:
            raise RuntimeError("梯度或激活值為 None，target_layer 可能設定錯誤。")

        gradients = self.gradients.detach()      # shape: [1, C, H_f, W_f]
        activations = self.activations.detach()  # shape: [1, C, H_f, W_f]

        # ── Step 3：GAP 計算 channel 權重 ────────────────────
        weights = gradients.mean(dim=[2, 3], keepdim=True)

        # ── Step 4：加權求和 ─────────────────────────────────
        cam = (weights * activations).sum(dim=1, keepdim=True)

        # ── Step 5：ReLU ─────────────────────────────────────
        cam = F.relu(cam)

        # ── Step 6：插值放大 ─────────────────────────────────
        # 特徵圖放大回輸入尺寸（224×224）
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode='bilinear',
            align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()

        # ── Step 7：正規化 ───────────────────────────────────
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx, prob

    def remove_hooks(self):
        """
        移除鉤子，釋放記憶體。使用完畢後「必須呼叫」。
        """
        self._fwd_hook.remove()


# ============================================================
# 工具函式：自動偵測模型的最後一個卷積層
# ============================================================

def get_target_layer(model):
    """
    根據模型種類，自動找到適合作為 Grad-CAM 目標的卷積層。

      - ResNet20Net：
          取 model.features[-1]（最後一個 stage，64 channels，56×56）。
      - 其他未知架構：
          遍歷整個模型的所有子模組，記錄最後一個 Conv2d。
    """
    model_name = type(model).__name__

    if model_name in ('ResNet20Net',):
        target = model.features[-1]
    else:
        target = None
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):
                target = module

    if target is None:
        raise ValueError("找不到任何卷積層，請手動指定 target_layer。")
    return target


# ============================================================
# 影像處理輔助函式
# ============================================================

def apply_colormap(cam, colormap=cv2.COLORMAP_JET):
    """
    將 [0, 1] 的灰階熱力圖轉換為 RGB 偽彩色影像。
    紅色（高值）= 模型最關注的區域；藍色（低值）= 模型不太關注的區域。
    OpenCV 預設 BGR，Matplotlib 使用 RGB，所以最後要轉換。
    """
    cam_uint8 = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(cam_uint8, colormap)  # BGR 偽彩色
    return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)   # 轉為 RGB


def overlay_heatmap(original_img_pil, cam, alpha=0.4):
    """
    將熱力圖半透明疊加到原始影像上。
    融合公式：result = alpha × heatmap + (1 - alpha) × original
    """
    orig_np = np.array(original_img_pil.convert('RGB'))
    h, w = orig_np.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = apply_colormap(cam_resized)
    return np.uint8(alpha * heatmap + (1 - alpha) * orig_np)


# ============================================================
# 主視覺化函式
# ============================================================

def visualize_gradcam(model, dataset, device, num_samples=8, save_path=None):
    """
    從測試集隨機抽樣，對每張圖跑 Grad-CAM，並畫出三欄比較圖：
      欄 1：原始影像（含真實標籤與預測結果）
      欄 2：Grad-CAM 熱力圖
      欄 3：疊加結果

    :param model:       訓練好的模型
    :param dataset:     測試資料集（需有 .df 和 .img_dir 屬性）
    :param device:      'cuda' 或 'cpu'
    :param num_samples: 要視覺化的樣本數量
    :param save_path:   若給路徑，則存成圖檔
    """
    # ── 初始化 ────────────────────────────────────────────────
    target_layer = get_target_layer(model)
    grad_cam = GradCAM(model, target_layer)  # 鉤子在此時被掛上模型
    CLASS_NAMES = {0: 'Cat', 1: 'Dog'}

    # ── 建立畫布 ──────────────────────────────────────────────
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples * 3.5))
    fig.suptitle(
        'Grad-CAM 模型判斷依據視覺化 (ResNet20)\n(紅色=高關注區域, 藍色=低關注區域)',
        fontsize=14
    )
    for ax, title in zip(axes[0], ['原始影像', 'Grad-CAM 熱力圖', '疊加結果']):
        ax.set_title(title, fontsize=12, pad=8)

    # ── 隨機抽樣 ──────────────────────────────────────────────
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    for row_idx, sample_idx in enumerate(indices):
        img_tensor, true_label = dataset[sample_idx]
        true_label = int(true_label.item())

        # 讀取未前處理的原始 PIL 圖片（用來顯示「原始影像」欄）
        img_name = dataset.df.iloc[sample_idx, 0]
        img_path = os.path.join(dataset.img_dir, img_name)
        original_pil = Image.open(img_path)

        input_tensor = img_tensor.unsqueeze(0).to(device)

        # ── 執行 Grad-CAM ─────────────────────────────────────
        cam, predicted_label, prob = grad_cam.generate(input_tensor)

        # ── 第 1 欄：原始影像 ─────────────────────────────────
        ax1 = axes[row_idx][0]
        ax1.imshow(np.array(original_pil.convert('RGB').resize(IMG_SIZE)))
        ax1.set_ylabel(
            f'真實: {CLASS_NAMES[true_label]}\n'
            f'預測: {CLASS_NAMES[predicted_label]} ({prob:.2f})',
            fontsize=9, rotation=0, labelpad=80, va='center'
        )
        ax1.set_xticks([])
        ax1.set_yticks([])

        # ── 第 2 欄：Grad-CAM 熱力圖 ─────────────────────────
        ax2 = axes[row_idx][1]
        ax2.imshow(apply_colormap(cam))
        color = 'green' if predicted_label == true_label else 'red'
        label_text = '✓ 正確' if predicted_label == true_label else '✗ 錯誤'
        ax2.text(
            2, 10, label_text, color=color, fontsize=9,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2)
        )
        ax2.axis('off')

        # ── 第 3 欄：疊加結果 ─────────────────────────────────
        ax3 = axes[row_idx][2]
        ax3.imshow(overlay_heatmap(original_pil.resize(IMG_SIZE), cam, alpha=0.45))
        ax3.axis('off')

    # ── 輸出 ──────────────────────────────────────────────────
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"已儲存: {save_path}")
    plt.close()

    # 一定要呼叫 remove_hooks()，否則鉤子持續掛在模型上
    grad_cam.remove_hooks()


# ==========================================
# 執行
# ==========================================
print("\n--- 開始 Grad-CAM 視覺化分析 ---")

visualize_gradcam(
    model=model,
    dataset=test_dataset,
    device=device,
    num_samples=8,
    save_path=os.path.join(RESULT_DIR, "gradcam_samples.png")
)