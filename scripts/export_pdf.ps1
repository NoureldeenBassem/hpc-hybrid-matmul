# export_pdf.ps1 - opens report\Report.docx in Microsoft Word, updates the table
# of contents and all fields (page numbers), and saves report\Report.pdf.
#
#   powershell -ExecutionPolicy Bypass -File scripts\export_pdf.ps1
param(
    [string]$Docx = (Join-Path $PSScriptRoot "..\report\Report.docx"),
    [string]$Pdf  = (Join-Path $PSScriptRoot "..\report\Report.pdf")
)
$Docx = (Resolve-Path $Docx).Path
$Pdf  = [System.IO.Path]::GetFullPath($Pdf)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx)
    # compact table of contents: built-in styles "TOC 1" (-20) and "TOC 2" (-21)
    foreach ($id in -20, -21) {
        $st = $doc.Styles.Item($id)
        $st.Font.Name = "Calibri"
        $st.Font.Size = 11
        $st.ParagraphFormat.SpaceBefore = 3
        $st.ParagraphFormat.SpaceAfter = 0
        $st.ParagraphFormat.LineSpacingRule = 0      # single
        $st.ParagraphFormat.FirstLineIndent = 0
    }
    $doc.Styles.Item(-20).Font.Bold = $true
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Save()
    # 17 = wdExportFormatPDF
    $doc.ExportAsFixedFormat($Pdf, 17)
    Write-Output ("pages: " + $doc.ComputeStatistics(2))
    $doc.Close()
} finally {
    $word.Quit()
}
Write-Output "PDF written to $Pdf"
