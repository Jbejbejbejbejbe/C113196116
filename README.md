# 🖼️ Python 互動式影像處理與 YOLO 視覺實驗室

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jbejbejbejbejbe/C113196116/blob/main/C113196116 楊若莛 數位影像處理 期末作業.ipynb)

* **專案儲存庫（GitHub）**：`https://github.com/Jbejbejbejbejbe/C113196116`
* **線上展示 / 專案網頁（GitHub Pages）**：`https://Jbejbejbejbejbe.github.io/C113196116/`

這是一個基於 **Python**、**Gradio**、**OpenCV** 與 **Ultralytics YOLOv8** 打造的互動式影像處理小網站，專為在 **Google Colab** 環境中快速部署與操作而設計。介面整合了基礎影像處理、濾波特徵提取、物件偵測以及趣味局部發光特效，並支援即時參數調整、錯誤防呆提示與結果圖片下載。

---

## 📁 專案檔案結構

```text
├── C113196116 楊若莛 數位影像處理 期末作業.ipynb   # Google Colab 完整可執行程式碼
├── requirements.txt       # Python 相依套件清單
└── README.md              # 專案說明文件
```

---

## ✨ 功能分區介紹

### 一、顏色與對比
1. **RGB 通道分離**：將輸入圖片拆分為獨立的紅（R）、綠（G）、藍（B）三通道視覺化影像。
2. **顯示色彩直方圖**：繪製 RGB 三通道的像素強度（$0 \sim 255$）分佈折線圖。
3. **灰階轉換**：將彩色圖片轉換為灰階影像。
4. **對比度調整**：使用 OpenCV `convertScaleAbs`，提供 $\alpha$（對比度增益）與 $\beta$（亮度偏移）兩個滑桿，並即時顯示數學轉換公式：
   $$g(x, y) = \text{saturate}(\alpha \cdot f(x, y) + \beta)$$

### 二、模糊、邊緣與浮雕
1. **高斯模糊（GaussianBlur）**：支援自訂 $n \times n$ 核心大小（若輸入偶數將自動調整為正奇數以符合 OpenCV 規範）。
2. **邊緣偵測（Canny）**：使用 `gradio-rangeslider` 讓高低閾值（Low / High Threshold）共用同一條雙向滑桿，並獨立提供 Sobel 梯度大小（`apertureSize`：3、5、7）滑桿。
3. **浮雕效果（Emboss）**：支援切換「光源為左上」與「光源為右上」，並可輸入數值自由調整浮雕立體強度。

### 三、YOLO 物件偵測
* 採用預訓練的 **YOLOv8** 模型，支援勾選偵測 **人（Person）**、**狗（Dog）**、**貓（Cat）**。
* 直接於**原始圖片**上以 OpenCV 繪製偵測框與信心度標籤，保留原始畫質。

### 四、發光的馬桶
* 透過 **YOLOv8 分割模型（`yolov8n-seg.pt`）** 偵測並取得馬桶（Toilet）的像素級遮罩，讓馬桶本體發出柔和光暈而非生硬的矩形方塊。
* **互動控制**：
  * **亮度滑桿**：即時調整馬桶區域的發光強度。
  * **光暈擴散半徑滑桿**：調整外擴柔光範圍。
  * **顯示偵測框核取方塊**：可自由選擇是否隱藏黃色外框。
* **狀態與防呆提醒**：未上傳圖片或未偵測到馬桶時，皆會透過介面文字與彈出通知提醒使用者。

---

## 🚀 快速開始（透過 GitHub 與 Google Colab）

### 方法一：一鍵在 Colab 開啟（推薦）
直接點擊本頁面上方的 **Open in Colab** 徽章，即可自動從 GitHub 載入筆記本並開始執行。

### 方法二：手動執行步驟
1. 開啟 [Google Colab](https://colab.research.google.com/) 並匯入本儲存庫的 `.ipynb` 檔案。
2. 在第一個儲存格執行套件安裝指令：
   ```bash
   !pip install -q gradio gradio-rangeslider ultralytics opencv-python-headless matplotlib numpy pillow nest-asyncio
   ```
3. 在第二個儲存格執行主程式（首次執行會自動下載 `yolov8n.pt` 與 `yolov8n-seg.pt` 權重檔）。
4. 點擊下方產生的 Gradio 公開連結（例如 `https://xxxx.gradio.live`）即可在瀏覽器或手機上操作。

### 本機環境安裝
若要在個人電腦建立相同環境，可複製（Clone）本儲存庫後安裝 `requirements.txt`：
```bash
git clone https://github.com/你的GitHub帳號/你的倉庫名稱.git
cd 你的倉庫名稱
pip install -r requirements.txt
```

---

## 💾 圖片儲存與防呆機制

* **下載結果**：所有輸出圖片的右上角皆內建下載按鈕（⬇️），點擊即可儲存至本機。
* **自動備份**：處理後的圖片亦會自動以標準 RGB PNG 格式備份於 Colab 的 `/content/outputs/` 目錄中。
* **錯誤通知**：當未上傳圖片、未勾選偵測類別或輸入不合法數值時，系統會透過 `gr.Error` / `gr.Warning` / `gr.Info` 給予即時提示。

---

## 📝 常見問題與備註

* **關於 Gradio 公開網址**：由於運算依賴 Google Colab 後端，每次啟動產生的 `*.gradio.live` 網址為暫時性連結（預設有效期約 72 小時，且需保持 Colab 分頁執行中）。若要讓他人隨時開啟執行，建議使用本頁面的 **Open in Colab** 連結。
* **圖片色彩模式相容性**：輸入端採用檔案路徑讀取並統一以 Pillow 強制轉換為標準 `RGB` 模式，可避免上傳 RGBA、CMYK 或調色盤模式圖片時發生 `unsupported image mode` 錯誤。
* **Colab 事件迴圈衝突**：程式已引入 `nest_asyncio.apply()` 處理非同步衝突。若同一個 Colab 工作階段中曾升級或執行過 `google-adk` 等非同步框架，建議**重新啟動工作階段**後再啟動本網站。
