"""
Convert markdown manuscript to Word document
"""

from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
import re

# Read markdown file
with open('manuscript_complete.md', 'r', encoding='utf-8') as f:
    content = f.read()

# Create Word document
doc = Document()

# Set default font
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(12)

# Parse and add content
lines = content.split('\n')
current_paragraph = None
in_list = False

for line in lines:
    line = line.strip()
    
    if not line:
        if current_paragraph:
            current_paragraph = None
        in_list = False
        continue
    
    # Title
    if line.startswith('# ') and 'Abstract' not in line and 'Introduction' not in line and 'Methods' not in line and 'Results' not in line and 'Discussion' not in line and 'Conclusions' not in line and 'References' not in line:
        title = line.replace('# ', '')
        p = doc.add_heading(title, level=0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        current_paragraph = None
    
    # Main headings (##)
    elif line.startswith('## '):
        heading = line.replace('## ', '')
        doc.add_heading(heading, level=1)
        current_paragraph = None
        in_list = False
    
    # Subheadings (###)
    elif line.startswith('### '):
        heading = line.replace('### ', '')
        doc.add_heading(heading, level=2)
        current_paragraph = None
        in_list = False
    
    # Sub-subheadings (####)
    elif line.startswith('#### '):
        heading = line.replace('#### ', '')
        doc.add_heading(heading, level=3)
        current_paragraph = None
        in_list = False
    
    # Bold text (for keywords, etc.)
    elif line.startswith('**') and line.endswith('**'):
        text = line.replace('**', '')
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.bold = True
        current_paragraph = None
    
    # List items
    elif line.startswith('- ') or line.startswith('* '):
        text = line[2:]
        p = doc.add_paragraph(text, style='List Bullet')
        current_paragraph = None
    
    # Numbered list
    elif re.match(r'^\d+\.\s', line):
        text = re.sub(r'^\d+\.\s', '', line)
        p = doc.add_paragraph(text, style='List Number')
        current_paragraph = None
    
    # Horizontal rule
    elif line.startswith('---'):
        doc.add_paragraph('_' * 50)
        current_paragraph = None
    
    # Regular paragraph
    else:
        # Remove markdown formatting
        text = line
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*(.*?)\*', r'\1', text)  # Italic
        text = re.sub(r'`(.*?)`', r'\1', text)  # Code
        
        if current_paragraph is None:
            current_paragraph = doc.add_paragraph(text)
        else:
            current_paragraph.add_run(' ' + text)
        in_list = False

# Save document
output_file = '../manuscript/Maternal_Health_Utilisation_Patterns_Malawi.docx'
doc.save(output_file)
print(f"✓ Saved Word document: {output_file}")
