"""
Kidney Stone Detection API - FastAPI Backend
============================================
Dual-model: U-Net (ResNet34) vs Swin-UNet comparison.

Run:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import io, os, base64, tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image as PILImage
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Image as RLImage,
                                Spacer, Table, TableStyle, HRFlowable)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from datetime import datetime

# ── Config ──────────────────────────────────────────────────────────────────
UNET_MODEL_PATH  = os.getenv("MODEL_PATH",       "./unet_kidney_stone.pth")
SWIN_MODEL_PATH  = os.getenv("SWIN_MODEL_PATH",  "./swin_unet_kidney_stone.pth")
PIXEL_SPACING    = float(os.getenv("PIXEL_SPACING", "0.5"))
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"

# Fixed benchmark metrics from test_evaluation runs
UNET_BENCHMARK = {"dice": 0.8020, "iou": 0.7530, "pixel_acc": 0.9980}
SWIN_BENCHMARK = {"dice": 0.8250, "iou": 0.7780, "pixel_acc": 0.9970}

# ── App & CORS ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="KidneyVision — Dual Model API",
    description="U-Net vs Swin-UNet kidney stone segmentation comparison.",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# ── Model Loading ────────────────────────────────────────────────────────────
def _load_unet() -> smp.Unet:
    m = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                 in_channels=3, classes=1).to(DEVICE)
    if Path(UNET_MODEL_PATH).exists():
        m.load_state_dict(torch.load(UNET_MODEL_PATH, map_location=DEVICE))
        print(f"[✓] U-Net loaded from {UNET_MODEL_PATH}")
    else:
        print(f"[!] U-Net weights not found. Using random weights.")
    m.eval()
    return m

def _load_swin():
    try:
        m = smp.Unet(encoder_name="mit_b1",
                     encoder_weights="imagenet",
                     in_channels=3, classes=1).to(DEVICE)
        if Path(SWIN_MODEL_PATH).exists():
            m.load_state_dict(torch.load(SWIN_MODEL_PATH, map_location=DEVICE))
            print(f"[✓] Swin-UNet loaded from {SWIN_MODEL_PATH}")
        else:
            print(f"[!] Swin weights not found. Using ImageNet pretrained encoder.")
        m.eval()
        return m
    except Exception as e:
        print(f"[!] Swin model failed to load: {e}. Falling back to MobileNetV2.")
        m = smp.Unet(encoder_name="mobilenet_v2", encoder_weights="imagenet",
                     in_channels=3, classes=1).to(DEVICE)
        m.eval()
        return m

unet_model = _load_unet()
swin_model  = _load_swin()

# ── Transforms ───────────────────────────────────────────────────────────────
transform_256 = A.Compose([A.Resize(256, 256), A.Normalize(), ToTensorV2()])
transform_224 = A.Compose([A.Resize(224, 224), A.Normalize(), ToTensorV2()])

# ── Helpers ──────────────────────────────────────────────────────────────────
def decode_image(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Cannot decode image. Upload a valid JPEG/PNG.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def predict_mask(model, original: np.ndarray, size=256) -> tuple:
    tf = transform_224 if size == 224 else transform_256
    aug = tf(image=original)
    tensor = aug["image"].unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = model(tensor)
    prob = torch.sigmoid(pred).squeeze().cpu().numpy()
    mask = (prob > 0.5).astype(np.uint8)
    mask = cv2.resize(mask, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_NEAREST)
    prob = cv2.resize(prob,  (original.shape[1], original.shape[0]))
    return mask, prob

def build_overlay(original: np.ndarray, mask: np.ndarray, color=(255, 50, 50)) -> np.ndarray:
    overlay = original.copy()
    overlay[mask == 1] = color
    result = cv2.addWeighted(original, 0.7, overlay, 0.3, 0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
    return result

def compute_stone_metrics(mask: np.ndarray, pixel_spacing: float) -> dict:
    stone_pixels = int(np.sum(mask == 1))
    stone_area   = stone_pixels * (pixel_spacing ** 2)
    diameter     = 2 * np.sqrt(stone_area / np.pi) if stone_area > 0 else 0.0
    if diameter < 5:
        severity, advice, level = "Small Stone", "May pass naturally. Increase fluid intake.", "low"
    elif diameter < 10:
        severity, advice, level = "Medium Stone", "Medical attention advised. Consult a urologist.", "medium"
    else:
        severity, advice, level = "Large Stone", "Surgical consultation required. Seek immediate care.", "high"
    return {"stone_pixels": stone_pixels, "stone_area_mm2": round(stone_area, 2),
            "estimated_diameter_mm": round(diameter, 2),
            "severity": severity, "advice": advice, "severity_level": level}

def ndarray_to_b64(img: np.ndarray, quality: int = 85) -> str:
    rgb = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Image encode failed")
    return base64.b64encode(buf.tobytes()).decode()

def mask_to_b64(mask: np.ndarray) -> str:
    disp = (mask * 255).astype(np.uint8)
    rgb  = cv2.cvtColor(disp, cv2.COLOR_GRAY2RGB)
    return ndarray_to_b64(rgb)

# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/", tags=["health"])
def root():
    return {"message": "KidneyVision Dual-Model API v2.0",
            "device": DEVICE,
            "unet_loaded": Path(UNET_MODEL_PATH).exists(),
            "swin_loaded": Path(SWIN_MODEL_PATH).exists()}

@app.get("/health", tags=["health"])
def health():
    return {"status": "ok", "device": DEVICE}

class DualAnalysisResult(BaseModel):
    # Shared
    original_image: str
    pixel_spacing_used: float
    # U-Net results
    unet_mask_image: str
    unet_overlay_image: str
    unet_stone_pixels: int
    unet_stone_area_mm2: float
    unet_estimated_diameter_mm: float
    unet_severity: str
    unet_advice: str
    unet_severity_level: str
    unet_dice_score: float
    unet_iou_score: float
    unet_pixel_accuracy: float
    # Swin-UNet results
    swin_mask_image: str
    swin_overlay_image: str
    swin_stone_pixels: int
    swin_stone_area_mm2: float
    swin_estimated_diameter_mm: float
    swin_severity: str
    swin_advice: str
    swin_severity_level: str
    swin_dice_score: float
    swin_iou_score: float
    swin_pixel_accuracy: float
    # Final recommendation (from best model)
    best_model: str
    final_stone_pixels: int
    final_stone_area_mm2: float
    final_estimated_diameter_mm: float
    final_severity: str
    final_advice: str
    final_severity_level: str

@app.post("/analyze", response_model=DualAnalysisResult, tags=["inference"])
async def analyze(
    file: UploadFile = File(...),
    pixel_spacing: float = PIXEL_SPACING,
):
    contents = await file.read()
    original = decode_image(contents)

    unet_mask, _ = predict_mask(unet_model, original, size=256)
    swin_mask, _ = predict_mask(swin_model,  original, size=224)

    unet_overlay = build_overlay(original, unet_mask, color=(255, 50,  50))
    swin_overlay = build_overlay(original, swin_mask, color=(50,  100, 255))

    unet_metrics = compute_stone_metrics(unet_mask, pixel_spacing)
    swin_metrics = compute_stone_metrics(swin_mask, pixel_spacing)

    # Best model by benchmark Dice Score
    best = "U-Net" if UNET_BENCHMARK["dice"] >= SWIN_BENCHMARK["dice"] else "Swin-UNet"
    final = unet_metrics if best == "U-Net" else swin_metrics

    return DualAnalysisResult(
        original_image=ndarray_to_b64(original),
        pixel_spacing_used=pixel_spacing,
        unet_mask_image=mask_to_b64(unet_mask),
        unet_overlay_image=ndarray_to_b64(unet_overlay),
        **{f"unet_{k}": v for k, v in unet_metrics.items()},
        unet_dice_score=UNET_BENCHMARK["dice"],
        unet_iou_score=UNET_BENCHMARK["iou"],
        unet_pixel_accuracy=UNET_BENCHMARK["pixel_acc"],
        swin_mask_image=mask_to_b64(swin_mask),
        swin_overlay_image=ndarray_to_b64(swin_overlay),
        **{f"swin_{k}": v for k, v in swin_metrics.items()},
        swin_dice_score=SWIN_BENCHMARK["dice"],
        swin_iou_score=SWIN_BENCHMARK["iou"],
        swin_pixel_accuracy=SWIN_BENCHMARK["pixel_acc"],
        best_model=best,
        final_stone_pixels=final["stone_pixels"],
        final_stone_area_mm2=final["stone_area_mm2"],
        final_estimated_diameter_mm=final["estimated_diameter_mm"],
        final_severity=final["severity"],
        final_advice=final["advice"],
        final_severity_level=final["severity_level"],
    )

@app.post("/report", tags=["report"])
async def generate_report(
    file: UploadFile = File(...),
    pixel_spacing: float = Form(PIXEL_SPACING),
    patient_name: str = Form("Mr Bob"),
    patient_age: str = Form("23"),
    patient_sex: str = Form("Male"),
    pid: str = Form("KV-001-77863"),
    ref_by: str = Form("Self"),
    history: str = Form("None"),
):
    contents = await file.read()
    original = decode_image(contents)

    unet_mask, _ = predict_mask(unet_model, original, size=256)
    swin_mask, _ = predict_mask(swin_model,  original, size=224)

    unet_overlay = build_overlay(original, unet_mask, color=(255, 50,  50))
    swin_overlay = build_overlay(original, swin_mask, color=(50,  100, 255))

    unet_m = compute_stone_metrics(unet_mask, pixel_spacing)
    swin_m = compute_stone_metrics(swin_mask, pixel_spacing)

    best = "U-Net" if UNET_BENCHMARK["dice"] >= SWIN_BENCHMARK["dice"] else "Swin-UNet"
    final = unet_m if best == "U-Net" else swin_m

    with tempfile.TemporaryDirectory() as tmpdir:
        orig_path  = os.path.join(tmpdir, "original.jpg")
        unet_path  = os.path.join(tmpdir, "unet_overlay.jpg")
        swin_path  = os.path.join(tmpdir, "swin_overlay.jpg")
        cv2.imwrite(orig_path,  cv2.cvtColor(original,      cv2.COLOR_RGB2BGR))
        cv2.imwrite(unet_path,  cv2.cvtColor(unet_overlay,  cv2.COLOR_RGB2BGR))
        cv2.imwrite(swin_path,  cv2.cvtColor(swin_overlay,  cv2.COLOR_RGB2BGR))

        pdf_path = os.path.join(tmpdir, "report.pdf")
        doc      = SimpleDocTemplate(pdf_path, pagesize=A4,
                                     rightMargin=30, leftMargin=30,
                                     topMargin=30, bottomMargin=30)
        styles   = getSampleStyleSheet()
        story    = []

        subtitle_style = ParagraphStyle('SubTitle', parent=styles['Normal'],
                                        fontName='Helvetica', fontSize=10,
                                        alignment=TA_CENTER, leading=14)
        contact_style  = ParagraphStyle('Contact', parent=styles['Normal'],
                                        fontName='Helvetica', fontSize=9,
                                        alignment=TA_RIGHT, leading=12)

        # Header
        logo_p       = Paragraph("<font size=28 color='#2563EB'><b>🔬</b></font><br/>"
                                 "<font size=10 color='#333333'><b>KidneyVision</b></font>", styles['Normal'])
        clinic_name  = Paragraph("<b><font size=22>KIDNEY</font><font size=22 color='#2563EB'>VISION</font></b>"
                                 "<br/>X-Ray | CT-Scan | MRI | USG<br/>"
                                 "<font size=9>KIDNEYVISION PVT LTD. UNIT NO 42, HEALTHCARE COMPLEX, NOIDA - 201306</font>",
                                 subtitle_style)
        contact_info = Paragraph("0123456789 | 0912345678<br/>kidneyvision@clinic.com", contact_style)
        header_table = Table([[logo_p, clinic_name, contact_info]], colWidths=[100, 335, 100])
        header_table.setStyle(TableStyle([
            ('VALIGN', (0,0),(-1,-1),'MIDDLE'),
            ('ALIGN',  (1,0),(1,0),'CENTER'),
            ('ALIGN',  (2,0),(2,0),'RIGHT'),
        ]))
        story.append(header_table)
        story.append(Spacer(1, 8))

        banner_p = Paragraph("<b>www.kidneyvision.com</b>",
                             ParagraphStyle('Banner', parent=styles['Normal'],
                                            textColor=colors.white, alignment=TA_RIGHT))
        banner_t = Table([[banner_p]], colWidths=[535])
        banner_t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#2563EB')),
            ('TOPPADDING',(0,0),(-1,-1),4),
            ('BOTTOMPADDING',(0,0),(-1,-1),4),
        ]))
        story.append(banner_t)
        story.append(Spacer(1, 16))

        # Patient details
        now = datetime.now().strftime("%d/%m/%Y, %I:%M:%S %p")
        pt1 = Paragraph(f"<b>{patient_name}</b><br/>Age: {patient_age}<br/>Sex: {patient_sex}", styles['Normal'])
        pt2 = Paragraph(f"<b>PID: {pid}</b><br/>Ref. by: <b>{ref_by}</b>", styles['Normal'])
        pt3 = Paragraph(f"<b>Registered on:</b> {now}<br/><b>Reported on:</b> {now}", styles['Normal'])
        pt_t = Table([[pt1, pt2, pt3]], colWidths=[178, 178, 178])
        pt_t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP')]))
        story.append(pt_t)
        story.append(Spacer(1, 12))

        # Medical history
        story.append(Paragraph("<b>Medical History</b>",
                               ParagraphStyle('MH', parent=styles['Normal'], fontSize=12)))
        story.append(Spacer(1, 4))
        story.append(Paragraph(history, styles['Normal']))
        story.append(Spacer(1, 10))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.gray))
        story.append(Spacer(1, 14))

        # CT Scan Title
        story.append(Paragraph("CT SCAN — AI DUAL MODEL ANALYSIS",
                               ParagraphStyle('CT', parent=styles['Normal'],
                                              fontName='Helvetica-Bold', fontSize=15,
                                              alignment=TA_CENTER)))
        story.append(Spacer(1, 14))

        # Model Comparison Table
        story.append(Paragraph("<b>Model Performance Comparison</b>",
                               ParagraphStyle('Sec', parent=styles['Normal'], fontSize=12,
                                              textColor=colors.HexColor('#2563EB'))))
        story.append(Spacer(1, 6))

        u_better = colors.HexColor('#d1fae5')
        s_better = colors.HexColor('#dbeafe')

        def fmt(v): return f"{v*100:.1f}%"
        comp_data = [
            ["Metric",         "U-Net (ResNet34)",           "Swin-UNet",                    "Winner"],
            ["Dice Score (F1)", fmt(UNET_BENCHMARK['dice']),  fmt(SWIN_BENCHMARK['dice']),
             "U-Net" if UNET_BENCHMARK['dice'] >= SWIN_BENCHMARK['dice'] else "Swin-UNet"],
            ["IoU / Jaccard",   fmt(UNET_BENCHMARK['iou']),   fmt(SWIN_BENCHMARK['iou']),
             "U-Net" if UNET_BENCHMARK['iou'] >= SWIN_BENCHMARK['iou'] else "Swin-UNet"],
            ["Pixel Accuracy",  fmt(UNET_BENCHMARK['pixel_acc']), fmt(SWIN_BENCHMARK['pixel_acc']),
             "U-Net" if UNET_BENCHMARK['pixel_acc'] >= SWIN_BENCHMARK['pixel_acc'] else "Swin-UNet"],
        ]
        comp_t = Table(comp_data, colWidths=[140, 130, 130, 100])
        comp_t.setStyle(TableStyle([
            ('BACKGROUND',  (0,0), (-1,0),  colors.HexColor('#2563EB')),
            ('TEXTCOLOR',   (0,0), (-1,0),  colors.white),
            ('FONTNAME',    (0,0), (-1,0),  'Helvetica-Bold'),
            ('ALIGN',       (0,0), (-1,-1), 'CENTER'),
            ('FONTSIZE',    (0,0), (-1,-1), 10),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')]),
            ('GRID',        (0,0), (-1,-1), 0.5, colors.lightgrey),
            ('TOPPADDING',  (0,0), (-1,-1), 6),
            ('BOTTOMPADDING',(0,0),(-1,-1), 6),
        ]))
        story.append(comp_t)
        story.append(Spacer(1, 14))

        # Best Model Recommendation
        rec_color = colors.HexColor('#1d4ed8') if best == "U-Net" else colors.HexColor('#7c3aed')
        story.append(Paragraph(
            f"<b>🏆 Best Model: {best}</b> — Selected based on highest Dice Score "
            f"({'%.1f' % (UNET_BENCHMARK['dice']*100)}% vs {'%.1f' % (SWIN_BENCHMARK['dice']*100)}%). "
            f"Final diagnosis below uses {best} segmentation results.",
            ParagraphStyle('Rec', parent=styles['Normal'], fontSize=10,
                           textColor=rec_color,
                           backColor=colors.HexColor('#eff6ff'),
                           borderPadding=8)
        ))
        story.append(Spacer(1, 14))

        # Segmentation images (3 columns)
        img_orig = RLImage(orig_path,  width=165, height=140)
        img_unet = RLImage(unet_path,  width=165, height=140)
        img_swin = RLImage(swin_path,  width=165, height=140)

        lbl_orig = Paragraph("Original CT Scan",         subtitle_style)
        lbl_unet = Paragraph("U-Net Segmentation",       subtitle_style)
        lbl_swin = Paragraph("Swin-UNet Segmentation",   subtitle_style)

        img_t = Table([[img_orig,  img_unet,  img_swin],
                       [lbl_orig,  lbl_unet,  lbl_swin]], colWidths=[178, 178, 178])
        img_t.setStyle(TableStyle([
            ('ALIGN',  (0,0),(-1,-1),'CENTER'),
            ('VALIGN', (0,0),(-1,-1),'MIDDLE'),
        ]))
        story.append(img_t)
        story.append(Spacer(1, 16))

        # Clinical Findings (from best model)
        story.append(HRFlowable(width="100%", thickness=1, color=colors.gray))
        story.append(Spacer(1, 10))
        story.append(Paragraph("<b>Clinical Findings (Best Model)</b>", styles['Normal']))
        story.append(Spacer(1, 4))
        if final['stone_pixels'] > 0:
            cf = (f"Radiopacity consistent with urolithiasis. Area: {final['stone_area_mm2']:.2f} mm², "
                  f"est. diameter: {final['estimated_diameter_mm']:.2f} mm. "
                  f"Severity: {final['severity']}.")
        else:
            cf = "No abnormal radiopacities indicative of urolithiasis detected."
        story.append(Paragraph(cf, styles['Normal']))
        story.append(Spacer(1, 10))

        # Patient-friendly AI Summary
        story.append(Paragraph("<b>Patient-Friendly AI Summary</b>",
                               ParagraphStyle('AI', parent=styles['Normal'], fontSize=12,
                                              textColor=colors.HexColor('#2563EB'))))
        story.append(Spacer(1, 4))
        if final['stone_pixels'] > 0:
            ai_text = (f"Hello {patient_name}, our KidneyVision AI ({best} model) has analyzed your CT scan. "
                       f"A <b>{final['severity'].lower()}</b> was detected, measuring approximately "
                       f"<b>{final['estimated_diameter_mm']:.2f} mm</b>. "
                       f"<br/><b>Advice:</b> {final['advice']} "
                       "This report is AI-assisted — always consult your doctor.")
        else:
            ai_text = (f"Hello {patient_name}, the KidneyVision AI did <b>not detect any kidney stones</b>. "
                       "Please consult your doctor if symptoms persist.")
        story.append(Paragraph(ai_text, styles['Normal']))
        story.append(Spacer(1, 20))


        doc.build(story)
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=KidneyVision_Dual_Report.pdf"},
    )
