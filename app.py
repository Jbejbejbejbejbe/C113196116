import io
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="影像處理與 YOLO 視覺實驗室",
    page_icon="🖼️",
    layout="wide",
)

@st.cache_resource
def load_det_model():
    return YOLO("yolov8n.pt")

@st.cache_resource
def load_seg_model():
    return YOLO("yolov8n-seg.pt")

def to_rgb_array(uploaded_file) -> np.ndarray:
    with Image.open(uploaded_file) as im:
        return np.ascontiguousarray(np.array(im.convert("RGB"), dtype=np.uint8))

def odd_ksize(val, min_odd: int = 3, max_odd: int | None = None) -> int:
    n = int(round(float(val)))
    if n < min_odd:
        n = min_odd
    if n % 2 == 0:
        n += 1
    if max_odd is not None and n > max_odd:
        n = max_odd if max_odd % 2 == 1 else max_odd - 1
    return max(1, n)

def show_and_download(img_arr: np.ndarray, caption: str, filename: str, height: int | None = None):
    pil_img = Image.fromarray(np.ascontiguousarray(img_arr), mode="RGB")
    if height:
        st.image(pil_img, caption=caption, width=height * 4 // 3)
    else:
        st.image(pil_img, caption=caption, use_container_width=True)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    st.download_button(
        label=f"下載 {filename}",
        data=buf.getvalue(),
        file_name=filename,
        mime="image/png",
        key=f"dl_{filename}_{caption}",
    )

def require_upload(uploaded_file, label_msg="請先上傳一張圖片再進行操作。"):
    if uploaded_file is None:
        st.warning(f"⚠️ {label_msg}")
        return None
    try:
        return to_rgb_array(uploaded_file)
    except Exception as e:
        st.error(f"❌ 圖片讀取失敗（可能為不支援的格式）：{e}")
        return None
def show_original_preview(arr: np.ndarray, key_label: str = "原圖預覽", width: int = 240):
    pil_img = Image.fromarray(np.ascontiguousarray(arr), mode="RGB")
    st.caption(key_label)
    st.image(pil_img, width=width)
st.title("🖼️ 互動式影像處理與 AI 視覺網站")
st.caption("部署於 Streamlit Community Cloud｜支援結果下載與錯誤提示")

tab1, tab2, tab3, tab4 = st.tabs([
    "一、顏色與對比",
    "二、模糊、邊緣與浮雕",
    "三、YOLO 偵測",
    "四、發光的馬桶",
])

# ==========================================
# 一、顏色與對比
# ==========================================
with tab1:
    col_l, col_r = st.columns([1, 2])
    with col_l:
        up1 = st.file_uploader("上傳圖片", type=["png", "jpg", "jpeg", "webp"], key="up1")
    with col_r:
        sub = st.selectbox(
            "選擇功能",
            ["1. RGB 通道", "2. 色彩直方圖", "3. 灰階", "4. 對比度調整 (convertScaleAbs)"],
        )
        arr1 = require_upload(up1)
        if arr1 is not None:
            with col_l:
                show_original_preview(arr1, "上傳原圖", width=220)
        if arr1 is not None:
            if sub == "1. RGB 通道":
                r, g, b = cv2.split(arr1)
                z = np.zeros_like(r)
                c1, c2, c3 = st.columns(3)
                with c1:
                    show_and_download(cv2.merge([r, z, z]), "R 通道", "channel_r.png")
                with c2:
                    show_and_download(cv2.merge([z, g, z]), "G 通道", "channel_g.png")
                with c3:
                    show_and_download(cv2.merge([z, z, b]), "B 通道", "channel_b.png")

            elif sub == "2. 色彩直方圖":
                fig, ax = plt.subplots(figsize=(6, 3.5))
                for i, (col, lbl) in enumerate(zip(("r", "g", "b"), ("Red", "Green", "Blue"))):
                    hist = cv2.calcHist([arr1], [i], None, [256], [0, 256])
                    ax.plot(hist, color=col, label=lbl)
                ax.set_title("RGB Color Histogram")
                ax.legend()
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)
                plt.close(fig)

            elif sub == "3. 灰階":
                gray = cv2.cvtColor(arr1, cv2.COLOR_RGB2GRAY)
                gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                show_and_download(gray_rgb, "灰階結果", "grayscale.png", height=300)

            else:
                alpha = st.slider("Alpha（對比度）", 0.1, 3.0, 1.2, 0.1)
                beta = st.slider("Beta（亮度）", -100, 100, 10, 1)
                st.latex(r"g(x, y) = \mathrm{saturate}(\alpha \cdot f(x, y) + \beta)")
                st.caption(f"目前代入：clip({alpha} * Input + ({beta}), 0, 255)")
                adj = cv2.convertScaleAbs(arr1, alpha=alpha, beta=beta)
                show_and_download(adj, "對比度調整結果", "contrast.png", height=300)

# ==========================================
# 二、模糊、邊緣與浮雕
# ==========================================
with tab2:
    col_l, col_r = st.columns([1, 2])
    with col_l:
        up2 = st.file_uploader("上傳圖片", type=["png", "jpg", "jpeg", "webp"], key="up2")
    with col_r:
        sub2 = st.selectbox("選擇濾波", ["1. 高斯模糊", "2. Canny 邊緣偵測", "3. 浮雕"])
        arr2 = require_upload(up2)
        if arr2 is not None:
            with col_l:
                show_original_preview(arr2, "上傳原圖", width=220)
        if arr2 is not None:
            if sub2 == "1. 高斯模糊":
                n = st.number_input("核心大小 n（n×n，自動轉奇數）", min_value=1, max_value=99, value=5, step=1)
                k = odd_ksize(n, min_odd=1, max_odd=99)
                if k != n:
                    st.info(f"GaussianBlur 核心需為奇數，已調整為 {k}×{k}。")
                out = cv2.GaussianBlur(arr2, (k, k), 0)
                show_and_download(out, "高斯模糊結果", "blur.png", height=300)

            elif sub2 == "2. Canny 邊緣偵測":
                low_t, high_t = st.slider("高低閾值共用滑桿", 0, 255, (50, 150), step=1)
                grad = st.slider("梯度大小 (apertureSize)", 3, 7, 3, step=2)
                gray = cv2.cvtColor(arr2, cv2.COLOR_RGB2GRAY)
                edges = cv2.Canny(gray, low_t, high_t, apertureSize=grad)
                show_and_download(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB), "Canny 結果", "canny.png", height=300)

            else:
                direction = st.radio("光源方向", ["光源為左上", "光源為右上"], horizontal=True)
                strength = st.number_input("浮雕強度", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
                s = float(strength)
                kernel = (
                    np.array([[-s, -s, 0], [-s, 0, s], [0, s, s]], dtype=np.float32)
                    if direction == "光源為左上"
                    else np.array([[0, -s, -s], [s, 0, -s], [s, s, 0]], dtype=np.float32)
                )
                gray = cv2.cvtColor(arr2, cv2.COLOR_RGB2GRAY)
                emb = np.clip(cv2.filter2D(gray, cv2.CV_32F, kernel) + 128, 0, 255).astype(np.uint8)
                show_and_download(cv2.cvtColor(emb, cv2.COLOR_GRAY2RGB), "浮雕結果", "emboss.png", height=300)

# ==========================================
# 三、YOLO 偵測（原圖繪製）
# ==========================================
with tab3:
    col_l, col_r = st.columns([1, 2])
    with col_l:
        up3 = st.file_uploader("上傳圖片", type=["png", "jpg", "jpeg", "webp"], key="up3")
        targets = st.multiselect("偵測類別", ["人", "狗", "貓"], default=["人", "狗", "貓"])
        run3 = st.button("開始偵測", type="primary")
    with col_r:
        arr3 = require_upload(up3)
        if arr3 is not None:
            with col_l:
                show_original_preview(arr3, "上傳原圖", width=220)
        if run3 and arr3 is not None:
            if not targets:
                st.error("❌ 請至少勾選一個類別（人、狗、貓）。")
            else:
                model = load_det_model()
                cls_map = {"人": 0, "貓": 15, "狗": 16}
                label_map = {0: "Person", 15: "Cat", 16: "Dog"}
                ids = [cls_map[t] for t in targets]
                res = model.predict(arr3, classes=ids, conf=0.35, verbose=False)[0]
                out = arr3.copy()
                if res.boxes is None or len(res.boxes) == 0:
                    st.warning("⚠️ 未偵測到所選目標。")
                else:
                    for box in res.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cid = int(box.cls[0])
                        conf = float(box.conf[0])
                        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        cv2.putText(
                            out,
                            f"{label_map.get(cid, 'Obj')} {conf:.2f}",
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )
                    st.success(f"✅ 偵測到 {len(res.boxes)} 個目標。")
                show_and_download(out, "YOLO 偵測結果（原圖繪製）", "yolo_det.png", height=300)

# ==========================================
# 四、發光的馬桶
# ==========================================
with tab4:
    st.markdown("請上傳一張有馬桶的圖片")
    col_l, col_r = st.columns([1, 2])
    with col_l:
        up4 = st.file_uploader("上傳包含馬桶的圖片", type=["png", "jpg", "jpeg", "webp"], key="up4")
        bright = st.slider("馬桶區域亮度", -100, 200, 80, 5)
        radius = st.slider("光暈半徑", 5, 45, 15, 2)
        show_box = st.checkbox("顯示馬桶偵測框", value=True)
        run4 = st.button("偵測並點亮馬桶", type="primary")
    with col_r:
        arr4 = require_upload(up4, "尚未上傳圖片！請先上傳一張有馬桶的圖片。")
        if arr4 is not None:
            with col_l:
                show_original_preview(arr4, "上傳原圖", width=220)
        if run4 and arr4 is not None:
            seg = load_seg_model()
            res = seg.predict(arr4, classes=[61], conf=0.35, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                st.warning("⚠️ 無偵測到馬桶")
            else:
                h, w = arr4.shape[:2]
                mask = np.zeros((h, w), dtype=np.float32)
                if res.masks is not None:
                    for m in res.masks.data.cpu().numpy():
                        mask = np.maximum(mask, cv2.resize(m, (w, h)))
                else:
                    for box in res.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = map(int, box)
                        cv2.ellipse(
                            mask,
                            ((x1 + x2) // 2, (y1 + y2) // 2),
                            (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)),
                            0, 0, 360, 1.0, -1,
                        )
                mask_bin = (mask > 0.5).astype(np.float32)
                k = odd_ksize(radius, 3, 99)
                halo_k = odd_ksize(k * 3, 3, 255)
                core_mask = cv2.GaussianBlur(mask_bin, (k, k), 0)
                halo_mask = cv2.GaussianBlur(mask_bin, (halo_k, halo_k), 0)

                base = arr4.astype(np.float32)
                bright_img = cv2.convertScaleAbs(arr4, alpha=1.0, beta=float(bright)).astype(np.float32)
                out = base * (1.0 - core_mask[..., None]) + bright_img * core_mask[..., None]

                glow_color = np.full_like(base, [255, 245, 180], dtype=np.float32)
                halo_s = np.clip(halo_mask * 0.45, 0, 0.6)[..., None]
                out = 255.0 - (255.0 - out) * (255.0 - glow_color * halo_s) / 255.0
                out = np.clip(out, 0, 255).astype(np.uint8)

                if show_box:
                    for box in res.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = map(int, box)
                        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 100), 2)

                st.success(f"✨ 偵測到 {len(res.boxes)} 個馬桶")
                show_and_download(out, "發光的馬桶結果", "glowing_toilet.png", height=300)
