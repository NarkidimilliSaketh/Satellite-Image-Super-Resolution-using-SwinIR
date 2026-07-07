import streamlit as st
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
import os
import io
import math

import config
from models import create_swinir_model
from utils import tensor2img, download_weights
from metrics import calculate_psnr, calculate_ssim, calculate_mse, calculate_rmse
from hardware_monitor import HardwareMonitor
from report_generator import generate_csv, generate_pdf_report

st.set_page_config(page_title="Satellite Image Super-Resolution", layout="wide")

# ==========================================
# 1. HELPER FUNCTIONS & MODEL LOADING
# ==========================================
@st.cache_resource(show_spinner="Loading SwinIR Model Weights...")
def load_model(scale_factor):
    weights_info = config.PRETRAINED_WEIGHTS[scale_factor]
    download_weights(weights_info["url"], weights_info["path"])
    model = create_swinir_model(
        scale=scale_factor,
        pretrained_path=weights_info["path"],
        device=config.DEVICE
    )
    model.eval()
    return model

def get_image_info(img_array):
    """Returns resolution string and estimated file size in KB."""
    h, w = img_array.shape[:2]
    res = f"{w}x{h}"
    is_success, buffer = cv2.imencode(".png", cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
    size_kb = len(buffer) / 1024 if is_success else 0
    return res, f"{size_kb:.1f} KB"

def patch_inference_tensor(lr_tensor, model, scale, patch_size=64, overlap=16):
    """Performs patch-based inference to prevent OOM errors on large satellite images."""
    _, _, h, w = lr_tensor.shape
    out_h, out_w = h * scale, w * scale
    
    # If the image is extremely small, we don't need patching
    if h <= patch_size and w <= patch_size:
        # Pad to multiple of window size (8)
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        padded = F.pad(lr_tensor, (0, pad_w, 0, pad_h), mode='reflect')
        with torch.no_grad():
            sr_padded = model(padded)
        return sr_padded[:, :, :h*scale, :w*scale]

    sr_tensor = torch.zeros((1, 3, out_h, out_w), device=lr_tensor.device)
    weight_tensor = torch.zeros((1, 1, out_h, out_w), device=lr_tensor.device)
    
    stride = patch_size - overlap
    
    h_steps = math.ceil((h - patch_size) / stride) + 1 if h > patch_size else 1
    w_steps = math.ceil((w - patch_size) / stride) + 1 if w > patch_size else 1
    
    for i in range(h_steps):
        for j in range(w_steps):
            h_start = min(i * stride, h - patch_size) if h > patch_size else 0
            w_start = min(j * stride, w - patch_size) if w > patch_size else 0
            h_end = h_start + patch_size
            w_end = w_start + patch_size
            
            # Ensure boundaries
            h_end = min(h_end, h)
            w_end = min(w_end, w)
            h_start = max(0, h_end - patch_size)
            w_start = max(0, w_end - patch_size)
            
            lr_patch = lr_tensor[:, :, h_start:h_end, w_start:w_end]
            
            # SwinIR requires height and width to be multiple of window_size (8)
            pad_h = (8 - lr_patch.shape[2] % 8) % 8
            pad_w = (8 - lr_patch.shape[3] % 8) % 8
            lr_patch_padded = F.pad(lr_patch, (0, pad_w, 0, pad_h), mode='reflect')
            
            with torch.no_grad():
                sr_patch_padded = model(lr_patch_padded)
                
            sr_patch = sr_patch_padded[:, :, : (h_end - h_start) * scale, : (w_end - w_start) * scale]
            
            out_h_start = h_start * scale
            out_h_end = h_end * scale
            out_w_start = w_start * scale
            out_w_end = w_end * scale
            
            # Linear blending weights
            patch_weight = torch.ones_like(sr_patch[:, 0:1, :, :])
            
            sr_tensor[:, :, out_h_start:out_h_end, out_w_start:out_w_end] += sr_patch * patch_weight
            weight_tensor[:, :, out_h_start:out_h_end, out_w_start:out_w_end] += patch_weight

    return sr_tensor / weight_tensor

def generate_analysis_summary(psnr, ssim, bic_psnr=25.0):
    if psnr > bic_psnr + 2.0:
        quality = "Excellent Reconstruction"
    elif psnr > bic_psnr + 0.5:
        quality = "Good Reconstruction"
    elif psnr > bic_psnr:
        quality = "Moderate Reconstruction"
    else:
        quality = "Poor Reconstruction"
    return quality

def process_single_image(img_bgr, model, scale=4, debug_mode=False):
    monitor = HardwareMonitor()
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # Baseline LR and Bicubic for arbitrary images
    h, w = img_rgb.shape[:2]
    h_lr, w_lr = h - h % scale, w - w % scale
    img_rgb_cropped = img_rgb[:h_lr, :w_lr, :]
    
    hr_tensor = torch.from_numpy(img_rgb_cropped.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    lr_tensor = F.interpolate(hr_tensor, size=(h_lr // scale, w_lr // scale), mode='bicubic', align_corners=False, antialias=True)
    
    lr_rgb = tensor2img(lr_tensor, rgb2bgr=False)
    bicubic_rgb = cv2.resize(lr_rgb, (w_lr, h_lr), interpolation=cv2.INTER_CUBIC)
    
    lr_tensor = lr_tensor.to(config.DEVICE)
    
    monitor.start()
    start_time = time.time()
    
    # Patch-based inference to handle arbitrary large sizes without OOM
    sr_tensor = patch_inference_tensor(lr_tensor, model, scale)
    
    inf_time = time.time() - start_time
    monitor.stop()
    
    sr_rgb = tensor2img(sr_tensor, rgb2bgr=False)
    hw_metrics = monitor.get_metrics()
    
    psnr = calculate_psnr(sr_rgb, img_rgb_cropped, crop_border=scale)
    ssim = calculate_ssim(sr_rgb, img_rgb_cropped, crop_border=scale)
    mse = calculate_mse(sr_rgb, img_rgb_cropped, crop_border=scale)
    rmse = calculate_rmse(sr_rgb, img_rgb_cropped, crop_border=scale)
    
    bic_psnr = calculate_psnr(bicubic_rgb, img_rgb_cropped, crop_border=scale)
    bic_ssim = calculate_ssim(bicubic_rgb, img_rgb_cropped, crop_border=scale)
    bic_mse = calculate_mse(bicubic_rgb, img_rgb_cropped, crop_border=scale)
    bic_rmse = calculate_rmse(bicubic_rgb, img_rgb_cropped, crop_border=scale)
    
    quality = generate_analysis_summary(psnr, ssim, bic_psnr)
    
    if debug_mode:
        os.makedirs("debug_output", exist_ok=True)
        cv2.imwrite("debug_output/HR.png", cv2.cvtColor(img_rgb_cropped, cv2.COLOR_RGB2BGR))
        cv2.imwrite("debug_output/LR.png", cv2.cvtColor(lr_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite("debug_output/Bicubic.png", cv2.cvtColor(bicubic_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite("debug_output/SwinIR.png", cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR))
        
        diff = cv2.absdiff(img_rgb_cropped, sr_rgb)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        heatmap = cv2.applyColorMap(diff_gray, cv2.COLORMAP_JET)
        cv2.imwrite("debug_output/Heatmap.png", heatmap)
        
        with open("debug_output/metrics.txt", "w") as f:
            f.write(f"PSNR: {psnr:.2f}\nSSIM: {ssim:.4f}\nQuality: {quality}\n")
    
    metrics = {
        "SwinIR_PSNR": psnr, "SwinIR_SSIM": ssim, "SwinIR_MSE": mse, "SwinIR_RMSE": rmse,
        "Bicubic_PSNR": bic_psnr, "Bicubic_SSIM": bic_ssim, "Bicubic_MSE": bic_mse, "Bicubic_RMSE": bic_rmse,
        "Inference_Time_sec": inf_time, "CPU_Usage_pct": hw_metrics["cpu_usage_percent"], "RAM_Usage_MB": hw_metrics["ram_used_mb"],
        "Quality": quality
    }
    images = {
        "Original": img_rgb_cropped, "LR": lr_rgb, "Bicubic": bicubic_rgb, "SwinIR": sr_rgb
    }
    
    return metrics, images

# ==========================================
# 2. UI SIDEBAR
# ==========================================
st.sidebar.title("Research Configuration")
st.sidebar.markdown("---")

st.sidebar.warning("**Disclaimer:** The current SwinIR weights were trained on the DIV2K natural image dataset, not fine-tuned on satellite imagery. This may limit reconstruction performance on remote sensing inputs. Fine-tuning on Sentinel-2 or Landsat datasets is planned as a future enhancement.")

st.sidebar.subheader("Project Information")
st.sidebar.markdown("**Model:** SwinIR Classical SR")
st.sidebar.markdown("**Framework:** PyTorch")
st.sidebar.markdown(f"**Device:** {config.DEVICE.upper()}")

st.sidebar.markdown("---")
st.sidebar.subheader("Inference Options")
mode = st.sidebar.radio("Select Mode:", ("Single Image Inference", "Batch Evaluation"))
scale_sel = st.sidebar.selectbox("Scale Factor", [2, 4], index=1)
debug_mode = st.sidebar.checkbox("Enable Debug Mode (Save artifacts)", value=False)

# ==========================================
# 3. MAIN DASHBOARD LAYOUT
# ==========================================
st.title("Satellite Image Super-Resolution using SwinIR")
st.markdown("##### Transformer-based Image Restoration for Remote Sensing Applications")
st.markdown("---")

tab_dashboard, tab_model, tab_math = st.tabs(["Dashboard & Inference", "Model Details", "Mathematical Details"])

with tab_dashboard:
    model = load_model(scale_sel)
    
    if mode == "Single Image Inference":
        st.subheader("Single Image Evaluation")
        uploaded_file = st.file_uploader("Upload Satellite Image (Arbitrary Size HR Ground Truth)", type=["png", "jpg", "jpeg"])
        
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            raw_bgr = cv2.imdecode(file_bytes, 1)
            
            h, w = raw_bgr.shape[:2]
            if h <= 64 or w <= 64:
                st.warning(f"⚠️ **Warning:** The uploaded image is very small ({w}x{h}). Downsampling it by {scale_sel}x will destroy almost all structural information, severely limiting the model's ability to reconstruct the image accurately.")
                
            with st.spinner(f"Executing Patch-Based Inference (x{scale_sel}) and Computing Metrics..."):
                metrics, images = process_single_image(raw_bgr, model, scale_sel, debug_mode)
            
            st.markdown("### Performance Metrics (KPIs)")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("PSNR (SwinIR)", f"{metrics['SwinIR_PSNR']:.2f} dB", f"+{metrics['SwinIR_PSNR'] - metrics['Bicubic_PSNR']:.2f} vs Bicubic")
            col2.metric("SSIM (SwinIR)", f"{metrics['SwinIR_SSIM']:.4f}", f"+{metrics['SwinIR_SSIM'] - metrics['Bicubic_SSIM']:.4f} vs Bicubic")
            col3.metric("MSE (Lower is better)", f"{metrics['SwinIR_MSE']:.2f}")
            col4.metric("RMSE (Lower is better)", f"{metrics['SwinIR_RMSE']:.2f}")
            
            st.markdown("---")
            st.markdown("### Visual Comparison")
            img_cols = st.columns(4)
            
            cards = [
                ("Original Image (Ground Truth)", "Original"),
                ("Low Resolution (Downsampled)", "LR"),
                ("Bicubic Upsampling", "Bicubic"),
                ("Super Resolved Image (SwinIR)", "SwinIR")
            ]
            
            for i, (title, key) in enumerate(cards):
                with img_cols[i]:
                    img_array = images[key]
                    res, size = get_image_info(img_array)
                    st.image(img_array, use_container_width=True)
                    st.markdown(f"**{title}**")
                    st.caption(f"Resolution: {res} | Size: {size}")
            
            st.markdown("---")
            
            st.info(f"""
            ### Research Evaluation Report
            - **Input Resolution (LR)**: {get_image_info(images['LR'])[0]}
            - **Output Resolution (SR)**: {get_image_info(images['SwinIR'])[0]}
            - **Scale Factor**: x{scale_sel}
            - **Model Name**: SwinIR Classical SR
            - **Dataset**: Arbitrary User Upload (Sentinel-2 / Landsat equivalent)
            - **PSNR**: {metrics['SwinIR_PSNR']:.2f} dB
            - **SSIM**: {metrics['SwinIR_SSIM']:.4f}
            - **MSE**: {metrics['SwinIR_MSE']:.2f}
            - **RMSE**: {metrics['SwinIR_RMSE']:.2f}
            - **Inference Time**: {metrics['Inference_Time_sec']:.3f} seconds
            - **Quality Assessment**: {metrics['Quality']}
            """)
            
            if debug_mode:
                st.success("Debug Mode Enabled: Heatmap and artifacts have been saved to `debug_output/` folder.")
                
            st.markdown("### Exports")
            dl_col1, dl_col2, dl_col3 = st.columns(3)
            
            # Enhanced Image
            sr_bgr = cv2.cvtColor(images["SwinIR"], cv2.COLOR_RGB2BGR)
            is_success, buffer = cv2.imencode(".png", sr_bgr)
            dl_col1.download_button("Download Enhanced Image", data=buffer.tobytes(), file_name="enhanced_swinir.png", mime="image/png", use_container_width=True)
            
            # CSV
            comp_df = pd.DataFrame({
                "Model": ["Bicubic Interpolation", "SwinIR Transformer"],
                "PSNR (dB)": [metrics["Bicubic_PSNR"], metrics["SwinIR_PSNR"]],
                "SSIM": [metrics["Bicubic_SSIM"], metrics["SwinIR_SSIM"]],
                "MSE": [metrics["Bicubic_MSE"], metrics["SwinIR_MSE"]],
                "RMSE": [metrics["Bicubic_RMSE"], metrics["SwinIR_RMSE"]]
            })
            csv_data = comp_df.to_csv(index=False).encode('utf-8')
            dl_col2.download_button("Download Metrics CSV", data=csv_data, file_name="evaluation_metrics.csv", mime="text/csv", use_container_width=True)
            
            # PDF Report
            pdf_path = "temp_report.pdf"
            report_info = {
                "Model Name": "SwinIR Classical SR",
                "Scale Factor": scale_sel,
                "Dataset": "Arbitrary User Upload",
                "Input Resolution": get_image_info(images['LR'])[0],
                "Output Resolution": get_image_info(images['SwinIR'])[0],
                "Inference Time": f"{metrics['Inference_Time_sec']:.3f} s",
                "Quality Assessment": f"SwinIR PSNR: {metrics['SwinIR_PSNR']:.2f} dB. {metrics['Quality']}"
            }
            generate_pdf_report(comp_df, report_info, pdf_path)
            with open(pdf_path, "rb") as pdf_file:
                PDFbyte = pdf_file.read()
            dl_col3.download_button("Download Evaluation Report PDF", data=PDFbyte, file_name="SwinIR_Research_Report.pdf", mime="application/pdf", use_container_width=True)


    elif mode == "Batch Evaluation":
        st.subheader("Batch Evaluation")
        uploaded_files = st.file_uploader("Upload a batch of HR Satellite Images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
        
        if uploaded_files and st.button("Run Batch Evaluation"):
            st.info(f"Found {len(uploaded_files)} images. Starting processing...")
            batch_results = []
            progress_bar = st.progress(0)
            max_process = min(len(uploaded_files), 100) 
            
            monitor = HardwareMonitor()
            monitor.start()
            
            for i in range(max_process):
                uploaded_file = uploaded_files[i]
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                raw_bgr = cv2.imdecode(file_bytes, 1)
                
                t0 = time.time()
                metrics, images = process_single_image(raw_bgr, model, scale_sel, debug_mode)
                
                batch_results.append({
                    "Filename": uploaded_file.name,
                    "PSNR": metrics["SwinIR_PSNR"],
                    "SSIM": metrics["SwinIR_SSIM"],
                    "MSE": metrics["SwinIR_MSE"],
                    "RMSE": metrics["SwinIR_RMSE"],
                    "Inference Time": metrics["Inference_Time_sec"]
                })
                
                progress_bar.progress((i + 1) / max_process)
                
                with st.expander(f"Visual Comparison: {uploaded_file.name}"):
                    img_cols = st.columns(4)
                    cards = [("Original Image", "Original"), ("Low Res", "LR"), ("Bicubic", "Bicubic"), ("SwinIR", "SwinIR")]
                    for j, (title, key) in enumerate(cards):
                        with img_cols[j]:
                            img_array = images[key]
                            res, size = get_image_info(img_array)
                            st.image(img_array, use_container_width=True)
                            st.markdown(f"**{title}**")
                            st.caption(f"Resolution: {res} | Size: {size}")
                
            monitor.stop()
            df_batch = pd.DataFrame(batch_results)
            st.success("Batch Evaluation Complete!")
            st.markdown("### Batch Average KPIs")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Average PSNR", f"{df_batch['PSNR'].mean():.2f} dB")
            col2.metric("Average SSIM", f"{df_batch['SSIM'].mean():.4f}")
            col3.metric("Average MSE", f"{df_batch['MSE'].mean():.2f}")
            col4.metric("Average RMSE", f"{df_batch['RMSE'].mean():.2f}")
            
            st.dataframe(df_batch, use_container_width=True)
            
            # Batch CSV and PDF
            dl_col1, dl_col2 = st.columns(2)
            csv_data = df_batch.to_csv(index=False).encode('utf-8')
            dl_col1.download_button("Download Batch Metrics CSV", data=csv_data, file_name="batch_metrics.csv", mime="text/csv", use_container_width=True)
            
            pdf_path = "temp_batch_report.pdf"
            report_info = {
                "Model Name": "SwinIR Classical SR",
                "Scale Factor": scale_sel,
                "Dataset": "Arbitrary User Upload (Batch)",
                "Quality Assessment": f"Batch Average PSNR: {df_batch['PSNR'].mean():.2f} dB. Processed {len(df_batch)} images."
            }
            generate_pdf_report(df_batch, report_info, pdf_path)
            with open(pdf_path, "rb") as pdf_file:
                dl_col2.download_button("Download Batch Report PDF", data=pdf_file.read(), file_name="Batch_Evaluation_Report.pdf", mime="application/pdf", use_container_width=True)

with tab_model:
    st.subheader("Model Architecture: SwinIR")
    st.markdown("**SwinIR** integrates the Swin Transformer into image restoration tasks.")
    st.markdown("""
    ### What is SwinIR?
    SwinIR integrates the highly successful **Swin Transformer** into the low-level vision task of image restoration. Unlike traditional Convolutional Neural Networks (CNNs) like ResNet or standard SRCNN, SwinIR relies on self-attention mechanisms to model long-range dependencies across the image, meaning it can understand structural context rather than just local pixel correlations.

    ### Core Architectural Features:
    - **Window Attention**: Computes self-attention within local windows, making the computational complexity linear with respect to image size.
    - **Patch-Based Inference Engine**: Our implementation dynamically extracts overlapping image patches. This ensures arbitrary image sizes from Sentinel-2 or Landsat sensors can be reconstructed seamlessly without running out of GPU/CPU memory constraints.
    - **Shifted Windows**: Connects adjacent windows in consecutive layers to enable cross-window connections, drastically improving feature extraction.
    - **Residual Swin Transformer Blocks (RSTB)**: Deep feature extraction relies on stacked RSTBs that employ residual learning to preserve low-frequency information while passing high-frequency details deep into the network.
    
    ### Why it Excels in Remote Sensing
    Satellite imagery is characterized by dense, repetitive geometric patterns (urban grids, agricultural rows) and complex organic textures (canopies, water bodies). CNNs often blur these boundaries due to static kernel sizes. SwinIR's dynamic attention weights adaptively focus on relevant structures, recovering sharper edges and finer textures seamlessly.
    """)

with tab_math:
    st.header("Performance Metrics Explanation")
    
    st.subheader("1. Peak Signal-to-Noise Ratio (PSNR)")
    st.latex(r"PSNR = 10 \cdot \log_{10}\left(\frac{MAX_I^2}{MSE}\right)")
    
    st.subheader("2. Mean Squared Error (MSE)")
    st.latex(r"MSE = \frac{1}{N} \sum_{i=1}^{N} (I_i - K_i)^2")
    
    st.subheader("3. Root Mean Squared Error (RMSE)")
    st.latex(r"RMSE = \sqrt{MSE}")
    
    st.subheader("4. Structural Similarity Index Measure (SSIM)")
    st.latex(r"SSIM(x, y) = \frac{(2\mu_x\mu_y + c_1)(2\sigma_{xy} + c_2)}{(\mu_x^2 + \mu_y^2 + c_1)(\sigma_x^2 + \sigma_y^2 + c_2)}")

st.markdown("---")
st.caption("Developed using Python, PyTorch, OpenCV, Streamlit")
