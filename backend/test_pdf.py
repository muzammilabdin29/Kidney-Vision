import os
from datetime import datetime
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image as RLImage, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT, TA_LEFT

def generate_test_pdf():
    pdf_path = "test_report.pdf"
    doc = SimpleDocTemplate(pdf_path, pagesize=A4, rightMargin=30, leftMargin=30, topMargin=30, bottomMargin=30)
    styles = getSampleStyleSheet()
    story = []

    # Custom Styles
    title_style = ParagraphStyle(
        name='TitleStyle', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=24,
        alignment=TA_CENTER, textColor=colors.black
    )
    title_blue = ParagraphStyle(
        name='TitleBlue', parent=title_style,
        textColor=colors.HexColor('#2563EB')
    )
    subtitle_style = ParagraphStyle(
        name='SubTitle', parent=styles['Normal'],
        fontName='Helvetica', fontSize=10,
        alignment=TA_CENTER, leading=14
    )
    contact_style = ParagraphStyle(
        name='Contact', parent=styles['Normal'],
        fontName='Helvetica', fontSize=9,
        alignment=TA_RIGHT, leading=12
    )
    bold_style = ParagraphStyle(
        name='BoldStyle', parent=styles['Normal'],
        fontName='Helvetica-Bold'
    )
    
    # 1. Header Table
    logo_p = Paragraph("<font size=28 color='#2563EB'><b>🔬</b></font><br/><font size=10 color='#333333'><b>KidneyVision</b></font>", styles['Normal'])
    
    clinic_name = Paragraph("<b><font size=22>KIDNEY</font><font size=22 color='#2563EB'>VISION</font></b><br/>X-Ray | CT - Scan | MRI | USG<br/><font size=9>KIDNEYVISION PVT LTD. UNIT NO 42, HEALTHCARE COMPLEX, NOIDA - 201306</font>", subtitle_style)
    
    contact_info = Paragraph("0123456789 | 0912345678<br/>kidneyvision@clinic.com", contact_style)

    header_table = Table([
        [logo_p, clinic_name, contact_info]
    ], colWidths=[100, 335, 100])
    
    header_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ALIGN', (0, 0), (0, 0), 'LEFT'),
        ('ALIGN', (1, 0), (1, 0), 'CENTER'),
        ('ALIGN', (2, 0), (2, 0), 'RIGHT'),
    ]))
    
    story.append(header_table)
    story.append(Spacer(1, 10))
    
    # 2. Blue Banner
    banner_p = Paragraph("<b>www.kidneyvision.com</b>", ParagraphStyle(name='Banner', parent=styles['Normal'], textColor=colors.white, alignment=TA_RIGHT))
    banner_table = Table([[banner_p]], colWidths=[535])
    banner_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#2563EB')),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(banner_table)
    story.append(Spacer(1, 20))
    
    # 3. Patient Details
    pt_col1 = Paragraph("<b>Mr Bob</b><br/>Age: 23<br/>Sex: Male", styles['Normal'])
    pt_col2 = Paragraph("<b>PID: KV-001-77863</b><br/>Ref. by: <b>Dr. Sarah Smith</b>", styles['Normal'])
    now = datetime.now().strftime("%d/%m/%Y, %I:%M:%S %p")
    pt_col3 = Paragraph(f"<b>Registered on:</b> {now}<br/><b>Reported on:</b> {now}", styles['Normal'])
    
    pt_table = Table([[pt_col1, pt_col2, pt_col3]], colWidths=[178, 178, 178])
    pt_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(pt_table)
    story.append(Spacer(1, 15))
    
    # 4. Medical History
    story.append(Paragraph("<b>Medical History</b>", ParagraphStyle(name='MH', parent=styles['Normal'], fontSize=12)))
    story.append(Spacer(1, 5))
    story.append(Paragraph("Patient reports lower back pain and hematuria.", styles['Normal']))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.gray))
    story.append(Spacer(1, 20))
    
    # 5. CT SCAN Title
    story.append(Paragraph("CT SCAN", ParagraphStyle(name='CT', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=16, alignment=TA_CENTER)))
    story.append(Spacer(1, 20))
    
    # 6. Body text
    story.append(Paragraph("<b>Part</b>", styles['Normal']))
    story.append(Paragraph("CT Kidney Plain", styles['Normal']))
    story.append(Spacer(1, 10))
    
    story.append(Paragraph("<b>Technique</b>", styles['Normal']))
    story.append(Paragraph("Non-contrast CT scan for initial kidney imaging.", styles['Normal']))
    story.append(Spacer(1, 10))
    
    story.append(Paragraph("<b>Findings</b>", styles['Normal']))
    story.append(Paragraph("AI model detected a kidney stone. Stone area is estimated at 24.5 mm² with a diameter of 5.6 mm.", styles['Normal']))
    story.append(Spacer(1, 10))
    
    story.append(Paragraph("<b>Impression</b>", styles['Normal']))
    story.append(Paragraph("Medium Stone. Medical attention advised. Consult a urologist.", styles['Normal']))
    story.append(Spacer(1, 20))
    
    # 7. Images (Placeholder sizes)
    # Using small rects as image placeholders for test
    try:
        # If test_result.png exists, use it twice just to see layout
        img_path = r"c:\Users\muzam\Downloads\KidneyVision\backend\test_result.png"
        if os.path.exists(img_path):
            img1 = RLImage(img_path, width=250, height=200)
            img2 = RLImage(img_path, width=250, height=200)
        else:
            img1 = Paragraph("<b>Image 1 Missing</b>", styles['Normal'])
            img2 = Paragraph("<b>Image 2 Missing</b>", styles['Normal'])
    except Exception:
        img1 = Paragraph("<b>Image 1 Error</b>", styles['Normal'])
        img2 = Paragraph("<b>Image 2 Error</b>", styles['Normal'])
        
    img_table = Table([[img1, img2]], colWidths=[267, 267])
    img_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(img_table)
    story.append(Spacer(1, 30))
    
    # 8. Footer
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#475569')))
    story.append(Spacer(1, 10))
    

    
    doc.build(story)
    print(f"Successfully created {pdf_path}")

if __name__ == "__main__":
    generate_test_pdf()
