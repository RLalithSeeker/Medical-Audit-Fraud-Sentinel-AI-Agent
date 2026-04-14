"""
Vaidya-RAD: Clinical PDF Report Generator
============================================
Production-grade audit report matching NHA/FHIR diagnostic report structure.
- Color-coded case flags (RED/YELLOW/GREEN)
- X-ray thumbnail embedding
- GradCAM heatmap embedding
- Per-pathology confidence bars
- Training metrics summary
- Audit statistics dashboard
"""
import os
import cv2
import numpy as np
from fpdf import FPDF
from datetime import datetime
from config import PATHOLOGIES, PACKAGE_MAPPING, GRADCAM_DIR


class AuditPDF(FPDF):
    """NHA-compliant audit report with professional formatting."""

    def header(self):
        self.set_font('Arial', 'B', 16)
        self.set_fill_color(20, 20, 80)
        self.set_text_color(255, 255, 255)
        self.cell(0, 12, '  VAIDYA-RAD  |  PPD/CPD REVIEWER ASSISTANT', 0, 1, 'C', fill=True)
        self.set_fill_color(200, 40, 40)
        self.set_font('Arial', 'B', 9)
        self.cell(0, 6, 'WARNING: STRICTLY ASSISTIVE. DOES NOT DIAGNOSE OR DETERMINE MEDICAL NECESSITY.', 0, 1, 'C', fill=True)
        self.set_text_color(0, 0, 0)
        self.ln(3)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 7)
        self.set_text_color(128, 128, 128)
        self.cell(
            0, 10,
            f'Vaidya-RAD AI Medical Audit System  |  Confidential  |  Page {self.page_no()}  |  {datetime.now().strftime("%Y-%m-%d %H:%M")}',
            0, 0, 'C'
        )

    def add_metadata_page(self, device_info, n_train, n_val, train_losses, val_losses, val_aucs, eval_results):
        """First page: system metadata + training summary."""
        self.set_font('Arial', 'B', 13)
        self.cell(0, 8, 'SYSTEM & TRAINING SUMMARY', 0, 1)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

        self.set_font('Arial', '', 10)
        self.cell(0, 6, f'Report Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', 0, 1)
        self.cell(0, 6, f'Compute Device: {device_info}', 0, 1)
        self.cell(0, 6, f'Model: EfficientNet-B0 + Multi-Task Head (14 pathologies)', 0, 1)
        self.cell(0, 6, f'Dataset: NIH Chest X-ray ({n_train + n_val} images, {n_train} train / {n_val} val)', 0, 1)
        self.ln(3)

        # Training metrics
        self.set_font('Arial', 'B', 11)
        self.cell(0, 7, 'Training Metrics:', 0, 1)
        self.set_font('Arial', '', 10)
        self.cell(0, 6, f'  Final Train Loss: {train_losses[-1]:.4f}', 0, 1)
        self.cell(0, 6, f'  Final Val Loss: {val_losses[-1]:.4f}', 0, 1)
        self.cell(0, 6, f'  Best Val AUC: {max(val_aucs):.4f}', 0, 1)
        self.ln(3)

        # Per-pathology AUC table
        self.set_font('Arial', 'B', 11)
        self.cell(0, 7, 'Per-Pathology Performance (Validation Set):', 0, 1)
        self.ln(1)

        # Table header
        self.set_font('Arial', 'B', 8)
        self.set_fill_color(40, 40, 100)
        self.set_text_color(255, 255, 255)
        self.cell(45, 6, 'Pathology', 1, 0, 'C', fill=True)
        self.cell(20, 6, 'AUC', 1, 0, 'C', fill=True)
        self.cell(25, 6, 'Threshold', 1, 0, 'C', fill=True)
        self.cell(25, 6, 'Sensitivity', 1, 0, 'C', fill=True)
        self.cell(25, 6, 'Specificity', 1, 0, 'C', fill=True)
        self.cell(20, 6, 'N+', 1, 1, 'C', fill=True)
        self.set_text_color(0, 0, 0)

        # Table rows
        self.set_font('Arial', '', 8)
        for r in eval_results:
            auc = r['AUC']
            if auc >= 0.75:
                self.set_fill_color(200, 255, 200)
            elif auc >= 0.60:
                self.set_fill_color(255, 255, 200)
            else:
                self.set_fill_color(255, 220, 220)

            self.cell(45, 5, r['Pathology'], 1, 0, 'L', fill=True)
            self.cell(20, 5, f"{auc:.3f}", 1, 0, 'C', fill=True)
            self.cell(25, 5, f"{r['Threshold']:.3f}", 1, 0, 'C', fill=True)
            self.cell(25, 5, f"{r['Sensitivity']:.3f}", 1, 0, 'C', fill=True)
            self.cell(25, 5, f"{r['Specificity']:.3f}", 1, 0, 'C', fill=True)
            self.cell(20, 5, str(r['N_Positive']), 1, 1, 'C', fill=True)

        macro_auc = np.mean([r['AUC'] for r in eval_results])
        self.set_font('Arial', 'B', 9)
        self.cell(45, 6, 'Macro Average', 1, 0, 'R')
        self.cell(20, 6, f'{macro_auc:.3f}', 1, 0, 'C')
        self.cell(95, 6, '', 1, 1, 'C')

    def add_charts_page(self, training_plot_path, auc_plot_path):
        """Page with embedded training curves and AUC chart."""
        self.add_page()
        self.set_font('Arial', 'B', 13)
        self.cell(0, 8, 'TRAINING VISUALIZATIONS', 0, 1)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

        if os.path.exists(training_plot_path):
            self.image(training_plot_path, x=10, w=190)
            self.ln(5)

        if os.path.exists(auc_plot_path):
            if self.get_y() > 160:
                self.add_page()
            self.image(auc_plot_path, x=10, w=190)

    def add_audit_entry(self, idx, image_path, probs, fraud_score, flag, detected, reason, plain_english, claimed_package, gradcam_path=None):
        """Add one patient audit case to the report."""
        if self.get_y() > 210:
            self.add_page()

        # Flag color bar
        color_map = {'GREEN': (30, 160, 30), 'YELLOW': (200, 180, 0), 'RED': (200, 20, 20)}
        r, g, b = color_map.get(flag, (128, 128, 128))
        status_icons = {'GREEN': 'PASS', 'YELLOW': 'REVIEW', 'RED': 'INCONSISTENCY ALERT'}

        self.set_font('Arial', 'B', 10)
        self.set_fill_color(r, g, b)
        self.set_text_color(255, 255, 255)
        self.cell(0, 7,
                  f'  Case #{idx+1}  |  {os.path.basename(image_path)}  |  {status_icons.get(flag, "?")}  |  Mismatch Score: {fraud_score:.2f}',
                  0, 1, 'L', fill=True)
        self.set_text_color(0, 0, 0)
        self.ln(1)

        y_start = self.get_y()

        # X-ray thumbnail
        if os.path.exists(image_path):
            try:
                tmp_path = f'_tmp_xray_{idx}.jpg'
                img = cv2.imread(image_path)
                if img is not None:
                    img = cv2.resize(img, (120, 120))
                    cv2.imwrite(tmp_path, img)
                    self.image(tmp_path, x=10, y=y_start, w=28, h=28)
                    os.remove(tmp_path)
            except Exception:
                pass

        # GradCAM thumbnail
        if gradcam_path and os.path.exists(gradcam_path):
            try:
                self.image(gradcam_path, x=40, y=y_start, w=45, h=28)
            except Exception:
                pass

        # Text info
        info_x = 88 if gradcam_path else 42
        self.set_xy(info_x, y_start)
        
        # PPD/CPD Plain English Summary
        self.set_font('Arial', 'I', 8)
        self.set_text_color(50, 50, 120)
        self.multi_cell(0, 4, f'AI Interpretation: {plain_english}')
        
        self.set_x(info_x)
        self.set_text_color(0, 0, 0)
        self.set_font('Arial', 'B', 8)
        self.cell(0, 5, f'Claimed Package: {claimed_package}', 0, 1)
        
        if flag == 'RED':
            self.set_x(info_x)
            self.set_text_color(200, 0, 0)
            self.set_font('Arial', 'B', 8)
            self.multi_cell(0, 4, f'Correlation Flag: {reason}')
            self.set_text_color(0, 0, 0)
        else:
            self.set_x(info_x)
            self.set_font('Arial', '', 8)
            self.cell(0, 5, f'Correlation: {reason}', 0, 1)

        # Top confidence bars (inline)
        self.set_x(info_x)
        above = [(PATHOLOGIES[i], probs[i]) for i in range(14) if probs[i] > 0.08]
        for name, conf in sorted(above, key=lambda x: -x[1])[:4]:
            self.set_font('Arial', '', 6)
            self.set_x(info_x)
            self.cell(22, 3.5, name[:14], 0, 0)
            bar_w = min(conf * 50, 50)
            intensity = min(255, int(conf * 500))
            self.set_fill_color(intensity, max(0, 200 - intensity), 50)
            self.cell(bar_w, 3.5, f'{conf:.2f}', 0, 0, 'C', fill=True)
            self.cell(50 - bar_w, 3.5, '', 0, 1)

        self.set_y(max(self.get_y(), y_start + 30))
        self.ln(1)
        self.set_draw_color(200, 200, 200)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_draw_color(0, 0, 0)
        self.ln(2)

    def add_summary_page(self, audit_results, train_losses, val_losses, val_aucs):
        """Final summary dashboard page."""
        self.add_page()
        self.set_font('Arial', 'B', 14)
        self.cell(0, 10, 'AUDIT SUMMARY DASHBOARD', 0, 1, 'C')
        self.ln(5)

        flags = [r['flag'] for r in audit_results]
        n_green = flags.count('GREEN')
        n_yellow = flags.count('YELLOW')
        n_red = flags.count('RED')
        total = len(flags)

        # Summary boxes
        self.set_font('Arial', 'B', 11)
        box_w = 45

        self.set_fill_color(200, 255, 200)
        self.cell(box_w, 15, f'GREEN: {n_green}', 1, 0, 'C', fill=True)
        self.cell(5, 15, '', 0, 0)
        self.set_fill_color(255, 255, 200)
        self.cell(box_w, 15, f'YELLOW: {n_yellow}', 1, 0, 'C', fill=True)
        self.cell(5, 15, '', 0, 0)
        self.set_fill_color(255, 200, 200)
        self.cell(box_w, 15, f'RED: {n_red}', 1, 0, 'C', fill=True)
        self.cell(5, 15, '', 0, 0)
        self.set_fill_color(220, 220, 255)
        self.cell(box_w, 15, f'TOTAL: {total}', 1, 1, 'C', fill=True)

        self.ln(5)

        # Fraud score distribution
        self.set_font('Arial', 'B', 11)
        self.cell(0, 7, 'Fraud Score Statistics:', 0, 1)
        self.set_font('Arial', '', 10)
        scores = [r['fraud_score'] for r in audit_results]
        self.cell(0, 6, f'  Mean: {np.mean(scores):.3f}  |  Median: {np.median(scores):.3f}  |  Max: {np.max(scores):.3f}', 0, 1)

        # Training info
        self.ln(3)
        self.set_font('Arial', 'B', 11)
        self.cell(0, 7, 'Model Performance:', 0, 1)
        self.set_font('Arial', '', 10)
        self.cell(0, 6, f'  Final Train/Val Loss: {train_losses[-1]:.4f} / {val_losses[-1]:.4f}', 0, 1)
        self.cell(0, 6, f'  Best Validation AUC: {max(val_aucs):.4f}', 0, 1)

        # Red flag cases detail
        red_cases = [r for r in audit_results if r['flag'] == 'RED']
        if red_cases:
            self.ln(5)
            self.set_font('Arial', 'B', 11)
            self.set_text_color(180, 0, 0)
            self.cell(0, 7, f'RED FLAG CASES ({len(red_cases)}):', 0, 1)
            self.set_text_color(0, 0, 0)
            self.set_font('Arial', '', 9)
            for rc in red_cases:
                self.cell(0, 5, f"  - {rc['image']}  |  Score: {rc['fraud_score']:.2f}  |  {rc['reason']}", 0, 1)
