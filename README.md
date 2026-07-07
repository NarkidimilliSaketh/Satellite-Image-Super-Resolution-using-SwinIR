# Satellite Image Super-Resolution using SwinIR

This project provides an end-to-end framework for super-resolving low-resolution satellite images using the state-of-the-art **SwinIR** (Swin Transformer for Image Restoration) architecture. It is specifically designed to simulate optical payload upgrades for remote sensing by converting low-resolution telemetry downlinks into highly detailed imagery.

## Key Research Features

- **Transformer Architecture**: Leverages SwinIR's self-attention mechanism to model long-range structural dependencies, outperforming traditional CNNs on complex geographic textures.
- **Dynamic Scale Support**: Seamlessly switch between **x2** and **x4** upscaling factors. Pretrained weights are automatically downloaded and mapped on-the-fly.
- **Patch-Based Inference Engine**: Mathematically slices, pads, and stitches arbitrary-sized images (e.g., massive Sentinel-2/Landsat captures), entirely preventing Out-Of-Memory (OOM) bottlenecks on standard CPUs/GPUs.
- **Interactive Web Dashboard**: A Streamlit interface that supports single-image analytics and automated batch evaluation for entire directories.
- **Automated Research Reporting**: Generates downloadable, presentation-ready PDF Evaluation Reports detailing Input/Output Resolutions, Scale Factors, inference times, and empirical KPIs (PSNR, SSIM, MSE, RMSE).
- **Physical Degradation Simulation**: Implements PyTorch anti-aliased bicubic interpolation to accurately mimic MATLAB optical downsampling, completely eliminating checkerboard artifacts.
- **Debug Mode**: Toggleable runtime diagnostics that dump intermediate upscaling tensors and pixel-wise Difference Heatmaps directly to disk.

## Setup Instructions

### 1. Prerequisites
- Python 3.11+
- Windows OS (Linux/macOS supported, but installation commands vary)

### 2. Installation
Open your terminal and initialize the virtual environment:
```bash
python -m venv venv
.\venv\Scripts\activate
```

Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

The entire evaluation, visualization, and inference pipeline has been consolidated into the unified Streamlit Dashboard for ease of use.

### Launch the Dashboard
```bash
streamlit run app.py
```
This will launch the Web UI at `http://localhost:8501`. 

### Operating Modes
1. **Single Image Inference**: 
   - Upload any arbitrary-sized satellite image.
   - The engine treats this as the High-Resolution (HR) ground truth, mathematically degrades it to Low-Resolution (LR), and uses SwinIR to reconstruct it.
   - You will see live PSNR/SSIM KPIs, hardware metrics, and side-by-side visual comparisons.
   - **Outputs**: Download the enhanced image, raw CSV metrics, or the automated PDF report.

2. **Batch Evaluation**:
   - Upload an entire folder of satellite images.
   - The engine processes the entire batch asynchronously, generating a statistical distribution of the dataset's performance.
   - **Outputs**: Download a comprehensive Batch Evaluation PDF and aggregated CSV dataset.

3. **Debug Mode**:
   - Check "Enable Debug Mode" in the sidebar before running inference.
   - A local folder named `debug_output/` will be generated in your repository.
   - It will contain the raw HR, LR, Bicubic, and SwinIR artifacts, as well as a colored **Difference Heatmap** showing exact deviation from ground truth.

## Project Structure
- `app.py`: Core Streamlit UI, Inference Engine, and Patching Logic.
- `models/`: SwinIR transformer architecture definitions and weight loaders.
- `config.py`: Centralized hyperparameter and model path configuration.
- `metrics.py`: Mathematical implementations for PSNR, SSIM, MSE, and RMSE.
- `utils.py`: Tensor conversions and HTTP download helpers.
- `report_generator.py`: FPDF2 logic for generating dynamic research PDFs.
- `hardware_monitor.py`: Real-time psutil thread for tracking CPU/RAM bottlenecks.
- `train.py` & `dataset.py`: Stubbed framework for fine-tuning on custom datasets (e.g., EuroSAT, ISRO Bhuvan). Note: Requires manual restoration of `losses.py` if training is desired.

---
*Developed using Python • PyTorch • OpenCV • Streamlit • Plotly*
<img width="1909" height="927" alt="Screenshot (303)" src="https://github.com/user-attachments/assets/a295ddc5-79fc-4336-b59e-abda47ee2344" />
<img width="1920" height="929" alt="Screenshot (304)" src="https://github.com/user-attachments/assets/aea3968b-da1a-4f8c-a9d8-2ccf75ef1d2a" />
<img width="1901" height="941" alt="Screenshot (302)" src="https://github.com/user-attachments/assets/d2af3065-f37c-49b9-8f70-d4341bf8cef8" />

