"""In-memory Excel workbook export, with literal text cells (no formulas)."""
from io import BytesIO
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


def excel_report(sheets):
    stream=BytesIO()
    with pd.ExcelWriter(stream,engine='openpyxl') as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer,sheet_name=name[:31],index=True)
            ws=writer.sheets[name[:31]]; ws.freeze_panes='B2'; ws.auto_filter.ref=ws.dimensions
            for row in ws.iter_rows():
                for cell in row:
                    if cell.data_type=='f': cell.data_type='s'
                    if cell.row==1:
                        cell.fill=PatternFill('solid',fgColor='172F48'); cell.font=Font(color='FFFFFF',bold=True); cell.alignment=Alignment(wrap_text=True)
                    elif isinstance(cell.value,float): cell.number_format='0.0000'
            for col in ws.columns:
                width=min(52,max(12,max(len(str(c.value or '')) for c in col)+2))
                ws.column_dimensions[get_column_letter(col[0].column)].width=width
    return stream.getvalue()
