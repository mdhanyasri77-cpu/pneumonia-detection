from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import os
from datetime import datetime
from config import Config

class ReportGenerator:
    def __init__(self):
        self.config = Config()
        self.styles = getSampleStyleSheet()
        self.setup_custom_styles()
    
    def setup_custom_styles(self):
        """Setup custom styles for the report"""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            alignment=TA_CENTER,
            textColor=colors.darkblue
        ))
        
        # Subtitle style
        self.styles.add(ParagraphStyle(
            name='CustomSubtitle',
            parent=self.styles['Heading2'],
            fontSize=16,
            spaceAfter=12,
            textColor=colors.darkgreen
        ))
        
        # Normal text style
        self.styles.add(ParagraphStyle(
            name='CustomNormal',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=6,
            alignment=TA_LEFT
        ))
    
    def generate_medical_report(self, patient_info, prediction_result, image_path=None):
        """Generate a comprehensive medical report"""
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pneumonia_report_{timestamp}.pdf"
        filepath = os.path.join(self.config.REPORTS_DIR, filename)
        
        # Create the PDF document
        doc = SimpleDocTemplate(filepath, pagesize=A4)
        story = []
        
        # Title
        title = Paragraph("PNEUMONIA DETECTION MEDICAL REPORT", self.styles['CustomTitle'])
        story.append(title)
        story.append(Spacer(1, 20))
        
        # Patient Information Section
        story.append(Paragraph("PATIENT INFORMATION", self.styles['CustomSubtitle']))
        
        patient_data = [
            ['Patient Name:', patient_info.get('name', 'N/A')],
            ['Age:', patient_info.get('age', 'N/A')],
            ['Gender:', patient_info.get('gender', 'N/A')],
            ['Date of Examination:', datetime.now().strftime("%B %d, %Y")],
            ['Report ID:', f"RPT-{timestamp}"]
        ]
        
        patient_table = Table(patient_data, colWidths=[2*inch, 3*inch])
        patient_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.lightgrey),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('BACKGROUND', (0, 0), (0, -1), colors.grey),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(patient_table)
        story.append(Spacer(1, 20))
        
        # X-ray Analysis Results
        story.append(Paragraph("X-RAY ANALYSIS RESULTS", self.styles['CustomSubtitle']))
        
        result_data = [
            ['Classification:', prediction_result['prediction']],
            ['Confidence Score:', f"{prediction_result['confidence']:.2%}"],
            ['Raw Probability:', f"{prediction_result['raw_probability']:.4f}"],
            ['Analysis Date:', datetime.now().strftime("%B %d, %Y at %I:%M %p")]
        ]
        
        # Add all class probabilities if available
        if 'all_probabilities' in prediction_result:
            probs = prediction_result['all_probabilities']
            result_data.extend([
                ['Normal Probability:', f"{probs['Normal']:.2%}"],
                ['Viral Pneumonia Probability:', f"{probs['Viral']:.2%}"],
                ['Bacterial Pneumonia Probability:', f"{probs['Bacterial']:.2%}"]
            ])
        
        result_table = Table(result_data, colWidths=[2*inch, 3*inch])
        result_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.lightblue),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('BACKGROUND', (0, 0), (0, -1), colors.darkblue),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.whitesmoke),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(result_table)
        story.append(Spacer(1, 20))
        
        # Add X-ray image if available
        if image_path and os.path.exists(image_path):
            story.append(Paragraph("X-RAY IMAGE", self.styles['CustomSubtitle']))
            img = Image(image_path, width=4*inch, height=4*inch)
            story.append(img)
            story.append(Spacer(1, 20))
        
        # Medical Recommendations
        story.append(Paragraph("MEDICAL RECOMMENDATIONS", self.styles['CustomSubtitle']))
        
        prediction = prediction_result['prediction']
        
        if prediction == 'Bacterial':
            story.append(Paragraph("The AI analysis indicates signs of bacterial pneumonia. Please consider the following precautions:", 
                                  self.styles['CustomNormal']))
            
            for i, precaution in enumerate(self.config.PNEUMONIA_PRECAUTIONS, 1):
                story.append(Paragraph(f"· {precaution}", self.styles['CustomNormal']))
                
            story.append(Paragraph("Bacterial pneumonia typically requires antibiotic treatment. Consultation with a healthcare provider is strongly recommended.", 
                                  self.styles['CustomNormal']))
                                  
        elif prediction == 'Viral':
            story.append(Paragraph("The AI analysis indicates signs of viral pneumonia. Please consider the following precautions:", 
                                  self.styles['CustomNormal']))
            
            for i, precaution in enumerate(self.config.PNEUMONIA_PRECAUTIONS, 1):
                story.append(Paragraph(f"· {precaution}", self.styles['CustomNormal']))
                
            story.append(Paragraph("Viral pneumonia may require antiviral medications and supportive care. Consultation with a healthcare provider is recommended.", 
                                  self.styles['CustomNormal']))
        else:
            story.append(Paragraph("The AI analysis indicates normal chest X-ray findings. Continue maintaining good respiratory health.", 
                                  self.styles['CustomNormal']))
        
        story.append(Spacer(1, 15))
        
        # Diet Recommendations
        story.append(Paragraph("RECOMMENDED DIET PLAN", self.styles['CustomSubtitle']))
        story.append(Paragraph("For optimal recovery and immune system support:", self.styles['CustomNormal']))
        
        for i, diet_item in enumerate(self.config.RECOMMENDED_DIETS, 1):
            story.append(Paragraph(f"• {diet_item}", self.styles['CustomNormal']))
        
        story.append(Spacer(1, 20))
        
        # Medical Disclaimer
        story.append(Paragraph("MEDICAL DISCLAIMER", self.styles['CustomSubtitle']))
        disclaimer_text = self.config.DISCLAIMER.strip()
        story.append(Paragraph(disclaimer_text, self.styles['CustomNormal']))
        
        # Footer
        story.append(Spacer(1, 30))
        footer_text = f"This report was generated by AI-Powered Pneumonia Detection System on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}"
        story.append(Paragraph(footer_text, self.styles['CustomNormal']))
        
        # Build the PDF
        doc.build(story)
        
        return filepath
    
    def generate_summary_report(self, evaluation_metrics):
        """Generate a model performance summary report"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"model_performance_report_{timestamp}.pdf"
        filepath = os.path.join(self.config.REPORTS_DIR, filename)
        
        doc = SimpleDocTemplate(filepath, pagesize=A4)
        story = []
        
        # Title
        title = Paragraph("MODEL PERFORMANCE SUMMARY REPORT", self.styles['CustomTitle'])
        story.append(title)
        story.append(Spacer(1, 20))
        
        # Performance Metrics
        story.append(Paragraph("PERFORMANCE METRICS", self.styles['CustomSubtitle']))
        
        metrics_data = [
            ['Metric', 'Value'],
            ['Accuracy', f"{evaluation_metrics['accuracy']:.4f} ({evaluation_metrics['accuracy']:.2%})"],
            ['Precision', f"{evaluation_metrics['precision']:.4f} ({evaluation_metrics['precision']:.2%})"],
            ['Recall', f"{evaluation_metrics['recall']:.4f} ({evaluation_metrics['recall']:.2%})"]
        ]
        
        metrics_table = Table(metrics_data, colWidths=[2*inch, 3*inch])
        metrics_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(metrics_table)
        story.append(Spacer(1, 20))
        
        # Classification Report
        story.append(Paragraph("DETAILED CLASSIFICATION REPORT", self.styles['CustomSubtitle']))
        classification_text = evaluation_metrics['classification_report']
        story.append(Paragraph(classification_text, self.styles['CustomNormal']))
        
        # Build the PDF
        doc.build(story)
        
        return filepath
