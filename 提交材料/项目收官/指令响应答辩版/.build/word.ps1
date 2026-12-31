$ErrorActionPreference='Stop'
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$word.DisplayAlerts=0
try{$doc=$word.Documents.Open((Resolve-Path -LiteralPath 'talk.docx').Path,$false,$true);$doc.Repaginate();$doc.ExportAsFixedFormat((Join-Path (Get-Location) 'talk.pdf'),17);$doc.ComputeStatistics(2);$doc.Close(0)}finally{$word.Quit(0)}
python -B -X utf8 -c "import pypdf;print([(i+1,p.extract_text()[:24],p.extract_text()[-41:]) for i,p in enumerate(pypdf.PdfReader('talk.pdf').pages)])"
