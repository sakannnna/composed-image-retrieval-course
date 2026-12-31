$ErrorActionPreference='Stop'
$dir=(Get-Location).Path
$wd=New-Object -ComObject Word.Application
$wd.Visible=$false;$wd.DisplayAlerts=0
try{
 $dc=$wd.Documents.Open("$dir\talk.docx",$false,$true,$false)
 $dc.Repaginate()
 $dc.ExportAsFixedFormat("$dir\talk.pdf",17)
 $dc.Close(0)
}finally{$wd.Quit(0)}
& $py render.py talk.pdf w 810 3 355
