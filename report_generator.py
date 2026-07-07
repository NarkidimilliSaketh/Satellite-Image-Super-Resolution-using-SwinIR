import pandas as pd
from fpdf import FPDF
import datetime

class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Satellite Image Super-Resolution: Evaluation Report', 0, 1, 'C')
        self.ln(5)
        
    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_csv(metrics_df: pd.DataFrame, output_path: str):
    """Exports metrics DataFrame to CSV."""
    metrics_df.to_csv(output_path, index=False)

def generate_pdf_report(metrics_df: pd.DataFrame, report_info: dict, output_path: str):
    """Generates a professional PDF report containing the metrics and summary."""
    pdf = PDFReport()
    pdf.add_page()
    
    # 1. Project Information
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "1. Project Information", ln=True)
    pdf.set_font("Arial", '', 10)
    
    info_text = (
        f"Model: {report_info.get('Model Name', 'SwinIR Classical SR')}\n"
        f"Framework: PyTorch\n"
        f"Scale Factor: x{report_info.get('Scale Factor', 4)}\n"
        f"Dataset: {report_info.get('Dataset', 'Arbitrary Satellite Image')}\n"
        f"Date Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    pdf.multi_cell(0, 6, info_text)
    pdf.ln(5)
    
    # 2. Performance Metrics
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "2. Performance Metrics", ln=True)
    pdf.set_font("Arial", '', 10)
    
    if 'Input Resolution' in report_info:
        pdf.cell(0, 6, f"Input Resolution (LR): {report_info['Input Resolution']}", ln=True)
        pdf.cell(0, 6, f"Output Resolution (SR): {report_info['Output Resolution']}", ln=True)
        pdf.cell(0, 6, f"Inference Time: {report_info.get('Inference Time', 'N/A')}", ln=True)
        pdf.ln(3)
    
    if 'Model' in metrics_df.columns:
        for index, row in metrics_df.iterrows():
            pdf.cell(0, 6, f"--- {row['Model']} ---", ln=True)
            for col in metrics_df.columns:
                if col != 'Model':
                    val = row[col]
                    if isinstance(val, float):
                        pdf.cell(0, 6, f"{col}: {val:.4f}", ln=True)
                    else:
                        pdf.cell(0, 6, f"{col}: {val}", ln=True)
            pdf.ln(3)
    else:
        avg_psnr = metrics_df['PSNR'].mean() if 'PSNR' in metrics_df.columns else 0
        avg_ssim = metrics_df['SSIM'].mean() if 'SSIM' in metrics_df.columns else 0
        avg_mse = metrics_df['MSE'].mean() if 'MSE' in metrics_df.columns else 0
        avg_rmse = metrics_df['RMSE'].mean() if 'RMSE' in metrics_df.columns else 0
        
        pdf.cell(0, 6, f"Average PSNR: {avg_psnr:.2f} dB", ln=True)
        pdf.cell(0, 6, f"Average SSIM: {avg_ssim:.4f}", ln=True)
        pdf.cell(0, 6, f"Average MSE: {avg_mse:.2f}", ln=True)
        pdf.cell(0, 6, f"Average RMSE: {avg_rmse:.2f}", ln=True)
    
    pdf.ln(5)
    
    # 3. Research Summary & Conclusion
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "3. Research Summary & Conclusion", ln=True)
    pdf.set_font("Arial", '', 10)
    
    summary_clean = str(report_info.get('Quality Assessment', '')).encode('latin-1', 'replace').decode('latin-1')
    pdf.multi_cell(0, 6, summary_clean)
    
    pdf.output(output_path)
    return output_path
