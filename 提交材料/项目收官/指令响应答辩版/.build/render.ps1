param([string]$filename="draft.pptx",[string]$pdf="preview.pdf")
$ErrorActionPreference='Stop'
$app=New-Object -ComObject PowerPoint.Application
$pre=$app.Presentations.Open((Resolve-Path -LiteralPath $filename).Path,-1,0,0)
try {
$pre.SaveAs((Join-Path (Get-Location) $pdf),32)
$errorsList=@()
foreach ($page in $pre.Slides){
$n=$page.SlideIndex
$page.Export((Join-Path (Get-Location) "pg$n.png"),'PNG',1280,720)
foreach($shape in $page.Shapes){
if ($shape.HasTextFrame -and $shape.TextFrame.HasText) {
$t=$shape.TextFrame.TextRange
if(($t.BoundWidth -gt $shape.Width+2) -or ($t.BoundHeight -gt $shape.Height+3) -or ($t.BoundLeft+$t.BoundWidth -gt 956)){$errorsList+= "$n $($shape.Name) $($t.BoundWidth) / $($shape.Width)  $($t.BoundHeight) / $($shape.Height)"}
}
}
}
$errorsList | Set-Content checks.txt
Write-Output "pages $n"
$errorsList
}finally{$pre.Close()}
