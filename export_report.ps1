param([string]$InputFile=(Join-Path $PSScriptRoot 'reports\Mixed_PINN_Final_Report_KO.docx'))
$ErrorActionPreference='Stop'
$reportInput=(Resolve-Path -LiteralPath $InputFile).Path
$reportPdf=[System.IO.Path]::ChangeExtension($reportInput,'.pdf')
$reportWord=$null
$reportDocument=$null
try {
  $reportWord=New-Object -ComObject Word.Application
  $reportWord.Visible=$false
  $reportWord.DisplayAlerts=0
  $reportDocument=$reportWord.Documents.Open($reportInput,$false,$true)
  $reportDocument.Repaginate()
  $reportDocument.ExportAsFixedFormat($reportPdf,17)
  Write-Output ('Exported PDF: '+[System.IO.Path]::GetFileName($reportPdf))
} finally {
  if ($null -ne $reportDocument) { $reportDocument.Close(0); [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($reportDocument) }
  if ($null -ne $reportWord) { $reportWord.Quit(); [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($reportWord) }
}
