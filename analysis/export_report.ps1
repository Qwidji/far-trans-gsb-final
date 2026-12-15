$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskWord = New-Object -ComObject Word.Application
$taskWord.Visible = $false
$taskWord.DisplayAlerts = 0
try {
    $taskDocument = $taskWord.Documents.Open((Join-Path $taskRoot 'paper\final_report.docx'), $false, $true)
    try { $taskDocument.ExportAsFixedFormat((Join-Path $taskRoot 'paper\final_report.pdf'), 17) }
    finally { $taskDocument.Close($false) }
} finally {
    $taskWord.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($taskWord) | Out-Null
}
