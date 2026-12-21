# 🖼️ Python 互動式影像處理與 YOLO 視覺實驗室

* **線上展示網址（Streamlit Community Cloud）**：`https://5sb9y4dnxpsfcpwbgq5x8c.streamlit.app/`

* **專案儲存庫（GitHub）**：`https://github.com/Jbejbejbejbejbe/C113196116`

這是一個基於 **Python**、**Streamlit**、**OpenCV** 與 **Ultralytics YOLOv8** 打造的互動式影像處理網頁應用程式，專為部署於 **Streamlit Community Cloud** 而設計。介面整合了基礎影像色彩調整、濾波特徵提取、物件偵測以及趣味局部發光特效，並支援即時參數調整、結果圖片下載與完整的防呆提醒機制。

## 📁 專案檔案結構

上傳至 GitHub 儲存庫時，請確保根目錄包含以下三個核心檔案：

```
├── app.py              # Streamlit 網頁主程式
├── requirements.txt    # 雲端環境相依套件清單
└── README.md           # 專案說明文件

```

## ✨ 功能分區介紹

### 一、顏色與對比

1. **RGB 通道分離**：將上傳圖片拆分為獨立的紅（R）、綠（G）、藍（B）三通道視覺化影像，並提供個別下載。

2. **顯示色彩直方圖**：繪製 RGB 三通道的像素強度（$0 \sim 255$）分佈折線圖。

3. **灰階轉換**：將彩色圖片轉換為灰階影像。

4. **對比度調整**：使用 OpenCV `convertScaleAbs`，提供 $\alpha$（對比度增益）與 $\beta$（亮度偏移）兩個滑桿，並即時顯示數學轉換公式：
   

   $$
   g(x, y) = \mathrm{saturate}(\alpha \cdot f(x, y) + \beta)
   $$

### 二、模糊、邊緣與浮雕

1. **高斯模糊（GaussianBlur）**：支援自訂 $n \times n$ 核心大小（若輸入偶數將自動調整為正奇數以符合 OpenCV 規範）。

2. **邊緣偵測（Canny）**：高低閾值（Low / High Threshold）共用同一條雙向滑桿，並獨立提供 Sobel 梯度大小（`apertureSize`：3、5、7）滑桿。

3. **浮雕效果（Emboss）**：支援切換「光源為左上」與「光源為右上」，並可輸入數值自由調整浮雕立體強度。

### 三、YOLO 物件偵測

* 採用預訓練的 **YOLOv8（`yolov8n.pt`）** 模型，支援多選偵測 **人（Person）**、**狗（Dog）**、**貓（Cat）**。

* 直接於**原始圖片**上以 OpenCV 繪製綠色偵測框與信心度標籤，保留原始畫質。

### 四、發光的馬桶

* 透過 **YOLOv8 分割模型（`yolov8n-seg.pt`）** 取得馬桶（Toilet）的像素級遮罩，讓馬桶本體發出柔和光暈而非生硬的矩形方塊。

* **互動控制**：

  * **亮度滑桿**：即時調整馬桶區域的發光強度。

  * **光暈半徑滑桿**：調整外擴柔光範圍。

  * **顯示偵測框核取方塊**：可自由勾選或取消黃色偵測框。

* **狀態與防呆提醒**：未上傳圖片或未偵測到馬桶時，皆會在介面顯示明確的警告通知。

## 🚀 部署至 Streamlit Community Cloud 步驟

1. **準備 GitHub 儲存庫**：

   * 在 GitHub 建立一個新的公開（Public）儲存庫。

   * 將 `app.py`、`requirements.txt` 與 `README.md` 推送（Push）至儲存庫中。

2. **登入並建立應用程式**：

   * 前往 [Streamlit Community Cloud](https://share.streamlit.io/) 並使用 GitHub 帳號登入。

   * 點擊右上角的 **New app**。

3. **設定部署參數**：

   * **Repository**：選擇你剛剛建立的 GitHub 儲存庫。

   * **Branch**：選擇 `main`（或你的主要分支）。

   * **Main file path**：輸入 `app.py`。

4. **啟動與取得網址**：

   * 點擊 **Deploy!**，等待雲端自動安裝套件並下載 YOLO 模型權重（首次部署約需 1～3 分鐘）。

   * 部署完成後即可獲得一組永久公開的 `*.streamlit.app` 網址分享給他人使用。

## 💻 本機測試與執行

若想在個人電腦上預覽或修改網頁，可依照以下步驟操作：

```
# 1. 複製（Clone）本儲存庫
git clone https://github.com/Jbejbejbejbejbe/C113196116.git
cd 你的倉庫名稱

# 2. 安裝相依套件
pip install -r requirements.txt

# 3. 啟動 Streamlit 網頁
streamlit run app.py

```

## 📝 雲端部署注意事項

* **無頭模式 OpenCV**：雲端 Linux 容器無圖形介面，因此 `requirements.txt` 中必須使用 `opencv-python-headless`（不可使用 `opencv-python`），以避免部署時發生 `libGL.so.1` 缺失錯誤。

* **模型快取機制**：程式中使用 `@st.cache_resource` 快取載入的 YOLO 模型，避免每次調整滑桿或重新整理介面時重複讀取權重，確保雲端操作流暢。

* **圖片格式相容性**：所有上傳圖片皆經 Pillow 強制轉為標準 `RGB` 陣列，完整相容含透明通道（RGBA）之 PNG、JPG 與 WebP 格式。
