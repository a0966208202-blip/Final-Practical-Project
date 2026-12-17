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
# 設定 Matplotlib 使用微軟正黑體，解決圖表中文亂碼問題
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
RESULT_DIR = r"C:\Users\User\OneDrive\Desktop\Pytorch CNN-demo\result\CNN_result"
os.makedirs(RESULT_DIR, exist_ok=True)

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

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
])
test_transforms = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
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
# 4. 建立深度學習模型架構 (PyTorch 版 CNN)
# ==========================================
class CNNNet(nn.Module):
    def __init__(self):
        super(CNNNet, self).__init__()
        # 特徵提取層
        self.features = nn.Sequential(
            # 第一層 Conv
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # 第二層 Conv
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # 第三層 Conv
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # 分類決策層
        # 128x128 經過三次 MaxPool(2x2) 會變成 16x16
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid() # 輸出 0~1 機率
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = CNNNet().to(device)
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
        torch.save(model.state_dict(), "best_cnn.pth")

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
model.load_state_dict(torch.load("best_cnn.pth", map_location=device))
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
plt.title('PyTorch CNN Confusion Matrix')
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

# 1. 準備背景資料 (用訓練集的一個 batch)
background_images, _ = next(iter(train_loader))
background_images = background_images.to(device)

# 2. 建立 SHAP 解釋器
print("\n正在初始化 SHAP 解釋器...")
explainer = shap.DeepExplainer(model, background_images)

# 3. 計算這 10 張圖的 SHAP 值 
print("正在計算 SHAP 值，請耐心等候...")
shap_values = explainer.shap_values(selected_images)

# 4. 維度轉換 (從 PyTorch 的 Channel-First 轉成 畫圖用的 Channel-Last)
test_images_vis = selected_images.cpu().permute(0, 2, 3, 1).numpy()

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
          所以我們用「鉤子（Hook）」在計算途中偷偷抓下來。

        :param model:        已訓練好的 CNN 模型
        :param target_layer: 要觀察的卷積層，通常選最後一層
                             （越深的層包含越高階的語意資訊）
        """
        self.model = model
        self.gradients = None   # 反向傳播時，梯度會存在這裡
        self.activations = None # 前向傳播時，特徵圖會存在這裡

        # ── 前向鉤子 ──────────────────────────────────────────
        # register_forward_hook 的作用：
        #   每當資料「流過」target_layer，就自動呼叫 _save_activation。
        #   時機：model(input_tensor) 執行後、輸出傳往下一層之前。
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)

        # ── 反向鉤子 ──────────────────────────────────────────
        # register_full_backward_hook 的作用：
        #   每當梯度「流過」target_layer，就自動呼叫 _save_gradient。
        #   時機：output.backward() 執行後，梯度逆向傳播到這一層時。
        # 注意：用 full_backward_hook 而非舊版 backward_hook，
        #       因為舊版在某些情況下梯度會不準確。
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    # ── 鉤子回呼函式 ──────────────────────────────────────────
    # 這兩個函式「不需要手動呼叫」，由 PyTorch 在適當時機自動觸發。

    def _save_activation(self, module, input, output):
        """
        前向鉤子的回呼函式。
        
        參數說明（PyTorch 規定的固定格式）：
          module: 觸發鉤子的那個層（即 target_layer）
          input:  傳入該層的資料（tuple）
          output: 該層的輸出結果，就是我們要的「特徵圖」
        
        特徵圖 shape：[Batch, Channel, H, W]
          - Batch：通常是 1（單張圖片）
          - Channel：卷積核的數量，例如 512
          - H, W：特徵圖的空間大小，例如 4×4
        """
        self.activations = output  # 直接存下輸出張量

    def _save_gradient(self, module, grad_input, grad_output):
        """
        反向鉤子的回呼函式。
        
        參數說明：
          module:      觸發鉤子的那個層
          grad_input:  流入該層的梯度（通常是來自前一層）
          grad_output: 流出該層的梯度 ← 這才是我們要的！
                       代表「損失值對這層輸出的偏微分」
        
        為什麼取 grad_output[0]？
          grad_output 是 tuple，第 0 個元素才是對應特徵圖的梯度。
          shape 同樣是 [Batch, Channel, H, W]。
        """
        self.gradients = grad_output[0]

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
                  cam       = 熱力圖 numpy array，shape [H, W]，值域 [0,1]
                  class_idx = 實際解釋的類別編號
                  prob      = 模型輸出的原始機率（狗的機率）
        """
        # ── Step 0：準備 ──────────────────────────────────────
        self.model.eval()
        # requires_grad_(True)：告訴 PyTorch 要對這個 tensor 計算梯度。
        # 用 clone() 是為了不汙染外部的 input_tensor。
        input_tensor = input_tensor.clone().requires_grad_(True)

        # ── Step 1：前向傳播 ──────────────────────────────────
        # 執行 model(input_tensor) 時，_save_activation 被自動觸發，
        # self.activations 此時已有值。
        output = self.model(input_tensor)
        prob = output.item()  # .item() 將單元素 tensor 轉為 Python float

        # ── 決定要解釋哪個類別 ───────────────────────────────
        # 若外部指定了 class_idx 就沿用，否則根據預測自動決定。
        # 二元分類模型輸出一個 sigmoid 機率值：
        #   >0.5 → 模型認為是「狗」(class 1)
        #   ≤0.5 → 模型認為是「貓」(class 0)
        if class_idx is None:
            class_idx = 1 if prob > 0.5 else 0

        # ── Step 2：反向傳播 ──────────────────────────────────
        # 清除模型中所有參數累積的舊梯度（否則梯度會疊加到上次的值）。
        self.model.zero_grad()

        if class_idx == 1:
            # 解釋「為何模型認為這是狗」：
            # 對 prob（狗的機率）直接求導。
            # 梯度代表：「讓狗的機率增加，需要增加哪些特徵圖的值？」
            output.backward()
        else:
            # 解釋「為何模型認為這是貓」：
            # 貓的機率 = 1 - prob（因為是二元分類）。
            # 對 (1 - prob) 求導，效果等同於找讓貓機率增加的特徵。
            (1.0 - output).backward()

        # backward() 執行完後，_save_gradient 已被觸發，
        # self.gradients 此時也有值了。

        # ── 安全檢查 ─────────────────────────────────────────
        if self.gradients is None or self.activations is None:
            raise RuntimeError("梯度或激活值為 None，target_layer 可能設定錯誤。")

        # .detach()：切斷與計算圖的連結，轉為純數值張量，節省記憶體。
        gradients  = self.gradients.detach()   # shape: [1, C, H_f, W_f]
        activations = self.activations.detach() # shape: [1, C, H_f, W_f]

        # ── Step 3：GAP（全局平均池化）計算 channel 權重 ─────
        # dim=[2,3] 代表對「空間維度」（H_f 和 W_f）取平均，
        # keepdim=True 是為了後續廣播乘法時形狀對齊。
        #
        # 意義：梯度越大的 channel，代表它的特徵對這個類別越重要。
        # 結果 shape：[1, C, 1, 1]
        weights = gradients.mean(dim=[2, 3], keepdim=True)

        # ── Step 4：加權求和 ─────────────────────────────────
        # weights * activations：廣播乘法，放大重要 channel 的特徵圖。
        # .sum(dim=1, keepdim=True)：把所有 C 個 channel 加總成一張圖。
        # 結果 shape：[1, 1, H_f, W_f]（單張空間熱力圖）
        cam = (weights * activations).sum(dim=1, keepdim=True)

        # ── Step 5：ReLU ─────────────────────────────────────
        # 為什麼需要 ReLU？
        #   負值代表「這個區域反而抑制了目標類別的預測」，
        #   我們只想看「有助於」辨識目標類別的區域，
        #   所以把負值清零，只保留正向貢獻。
        cam = F.relu(cam)

        # ── Step 6：插值放大 ─────────────────────────────────
        # 特徵圖尺寸通常遠小於輸入（例如 4×4），
        # 用雙線性插值（bilinear）平滑放大回輸入尺寸（128×128）。
        # align_corners=False 是 PyTorch 建議的插值設定。
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],  # 取 H×W，忽略 Batch 和 Channel
            mode='bilinear',
            align_corners=False
        )

        # .squeeze()：移除多餘的 Batch 和 Channel 維度，shape 變成 [H, W]。
        # .cpu().numpy()：搬到 CPU 並轉為 NumPy，供 OpenCV/Matplotlib 使用。
        cam = cam.squeeze().cpu().numpy()

        # ── Step 7：正規化 ───────────────────────────────────
        # 將 cam 的值線性縮放到 [0, 1]，方便後續對應到色彩空間。
        # 加 if/else 防呆：若 cam 全為零（模型完全沒有注意力），
        # 直接回傳全零圖，避免除以零的錯誤。
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx, prob

    def remove_hooks(self):
        """
        移除兩個鉤子，釋放記憶體。
        使用完畢後「必須呼叫」，否則鉤子會持續佔著 target_layer，
        下次再用同一模型時可能產生錯誤或記憶體洩漏。
        """
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# ============================================================
# 工具函式：自動偵測模型的最後一個卷積層
# ============================================================

def get_target_layer(model):
    """
    根據模型種類，自動找到適合作為 Grad-CAM 目標的卷積層。

    為什麼選最後一個卷積層？
      - 越深的卷積層學到的特徵越抽象、越接近語意（貓臉、狗耳等），
        熱力圖的解釋性越好。
      - 最淺的層只學到邊緣、顏色，解釋意義不大。

    針對不同模型架構的處理邏輯：
      - TransferNet（遷移學習，骨幹為 MobileNetV2）：
          直接取 model.features 的最後一個元素。
      - CNNNet / ImprovedCNNNet（自定義 CNN）：
          遍歷 model.features 列表，記錄下最後出現的 Conv2d。
      - 其他未知架構：
          遍歷整個模型的所有子模組，同樣記錄最後一個 Conv2d。
    """
    model_name = type(model).__name__

    if model_name == 'TransferNet':
        target = model.features[-1]
    elif model_name in ('CNNNet', 'ImprovedCNNNet'):
        target = None
        for layer in model.features:
            if isinstance(layer, torch.nn.Conv2d):
                target = layer  # 每次發現 Conv2d 就更新，最終留下最後一個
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

    流程：
      0~1 float  →  乘以 255  →  轉 uint8  →  OpenCV 上色  →  BGR 轉 RGB

    COLORMAP_JET 色彩語意：
      紅色（高值）= 模型最關注的區域
      藍色（低值）= 模型不太關注的區域

    為什麼要做 BGR→RGB 轉換？
      OpenCV 預設使用 BGR 色彩順序，
      而 Matplotlib 使用 RGB，
      若不轉換，紅藍色頻道會對調，顯示顏色錯誤。
    """
    cam_uint8 = np.uint8(255 * cam)               # 轉為 0~255 整數
    heatmap = cv2.applyColorMap(cam_uint8, colormap)  # BGR 偽彩色
    return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)   # 轉為 RGB


def overlay_heatmap(original_img_pil, cam, alpha=0.4):
    """
    將熱力圖半透明疊加到原始影像上。

    融合公式：result = alpha × heatmap + (1 - alpha) × original
      alpha = 0.4 表示：40% 來自熱力圖，60% 來自原圖。
      alpha 越大，熱力圖越明顯；alpha 越小，原圖越清晰。

    為什麼要先 resize cam？
      cam 的空間解析度是模型特徵圖大小（如 4×4），
      而原圖可能是 256×256 或其他尺寸，
      用 cv2.resize 把 cam 放大到與原圖完全相同的尺寸，
      確保疊加時每個像素一一對應。
    """
    orig_np = np.array(original_img_pil.convert('RGB'))  # PIL → NumPy
    h, w = orig_np.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))   # 放大 cam 至原圖尺寸
    heatmap = apply_colormap(cam_resized)   # 上偽彩色
    # np.uint8() 確保結果在 0~255 之間，避免溢出或浮點數問題
    return np.uint8(alpha * heatmap + (1 - alpha) * orig_np)


# ============================================================
# 主視覺化函式
# ============================================================

def visualize_gradcam(model, dataset, device, num_samples=8, save_path=None):
    """
    從測試集隨機抽樣，對每張圖跑 Grad-CAM，並畫出三欄比較圖：
      欄 1：原始影像（含真實標籤與預測結果）
      欄 2：Grad-CAM 熱力圖（純色彩圖，顯示注意力分佈）
      欄 3：疊加結果（熱力圖半透明覆蓋在原圖上）

    :param model:       訓練好的模型
    :param dataset:     測試資料集（需有 .df 和 .img_dir 屬性）
    :param device:      'cuda' 或 'cpu'
    :param num_samples: 要視覺化的樣本數量
    :param save_path:   若給路徑，則存成圖檔；None 表示只顯示不存
    """
    # ── 初始化 ────────────────────────────────────────────────
    target_layer = get_target_layer(model)
    grad_cam = GradCAM(model, target_layer)  # 鉤子在此時被掛上模型
    CLASS_NAMES = {0: 'Cat', 1: 'Dog'}

    # ── 建立畫布 ──────────────────────────────────────────────
    # num_samples 列 × 3 欄，每格大致 4×3.5 英吋
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples * 3.5))
    fig.suptitle(
        'Grad-CAM 模型判斷依據視覺化\n(紅色=高關注區域, 藍色=低關注區域)',
        fontsize=14
    )
    # 只在第一列設定欄標題（pad=8 避免標題與圖片太近）
    for ax, title in zip(axes[0], ['原始影像', 'Grad-CAM 熱力圖', '疊加結果']):
        ax.set_title(title, fontsize=12, pad=8)

    # ── 隨機抽樣 ──────────────────────────────────────────────
    # replace=False：不重複抽樣，確保每張圖只出現一次
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    for row_idx, sample_idx in enumerate(indices):
        # 取出該樣本的（前處理後 tensor, 真實標籤）
        img_tensor, true_label = dataset[sample_idx]
        true_label = int(true_label.item())  # tensor → Python int

        # 從 DataFrame 取得原始圖片路徑，讀取未前處理的原始 PIL 圖片
        # （用來顯示「原始影像」欄，不受 transforms 影響）
        img_name = dataset.df.iloc[sample_idx, 0]
        img_path = os.path.join(dataset.img_dir, img_name)
        original_pil = Image.open(img_path)

        # unsqueeze(0)：新增 Batch 維度 [C,H,W] → [1,C,H,W]，模型要求的格式
        # .to(device)：若有 GPU 則搬到 GPU 加速
        input_tensor = img_tensor.unsqueeze(0).to(device)

        # ── 執行 Grad-CAM ─────────────────────────────────────
        cam, predicted_label, prob = grad_cam.generate(input_tensor)

        # ── 第 1 欄：原始影像 ─────────────────────────────────
        ax1 = axes[row_idx][0]
        ax1.imshow(np.array(original_pil.convert('RGB').resize((128, 128))))
        # set_ylabel 在左側顯示真實類別與預測結果（rotation=0 讓文字橫向顯示）
        ax1.set_ylabel(
            f'真實: {CLASS_NAMES[true_label]}\n'
            f'預測: {CLASS_NAMES[predicted_label]} ({prob:.2f})',
            fontsize=9, rotation=0, labelpad=80, va='center'
        )
        ax1.set_xticks([])
        ax1.set_yticks([])

        # ── 第 2 欄：Grad-CAM 熱力圖 ─────────────────────────
        ax2 = axes[row_idx][1]
        ax2.imshow(apply_colormap(cam))  # 純熱力圖，不疊加原圖
        # 在左上角標記預測是否正確（綠色打勾 / 紅色叉叉）
        color = 'green' if predicted_label == true_label else 'red'
        label_text = '✓ 正確' if predicted_label == true_label else '✗ 錯誤'
        ax2.text(
            2, 10, label_text, color=color, fontsize=9,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2)
        )
        ax2.axis('off')

        # ── 第 3 欄：疊加結果 ─────────────────────────────────
        ax3 = axes[row_idx][2]
        # 原圖先縮到 128×128（與 cam 對齊），再疊加熱力圖
        ax3.imshow(overlay_heatmap(original_pil.resize((128, 128)), cam, alpha=0.45))
        ax3.axis('off')

    # ── 輸出 ──────────────────────────────────────────────────
    # rect=[0,0,1,0.97] 預留 3% 空間給 suptitle，避免標題被裁切
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"已儲存: {save_path}")
    plt.close()

    # 一定要呼叫 remove_hooks()，否則鉤子持續掛在模型上，
    # 下次呼叫 model() 時仍會觸發，造成記憶體洩漏或數值錯誤。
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