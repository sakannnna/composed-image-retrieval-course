param([string]$name="raw",[string]$file="proof",[int]$test=0)
$ErrorActionPreference='Stop'
$dir=(Get-Location).Path
$pp=New-Object -ComObject PowerPoint.Application
$deck=$pp.Presentations.Open("$dir\$name.pptx", -1, 0, 0)
try{
 $deck.SaveAs("$dir\$file.pdf",32)
 if ($test -eq 1){
  $c=($deck.Slides.Item(6).Shapes | Where-Object {$_.HasChart -eq -1}|Select-Object -First 1)
  $c.Width=$c.Width-10
  $tb=($deck.Slides.Item(12).Shapes|Where-Object {$_.HasTable -eq -1}|Select-Object -First 1).Table
  $tb.Cell(1,1).Shape.TextFrame.TextRange.Text='测试首格'
  $tb.Cell(3,4).Shape.TextFrame.TextRange.Text='测试末格'
  $deck.Slides.Item(2).CustomLayout.Shapes.Item(1).Left+=1
  $deck.SaveCopyAs("$dir\check-write.pptx",24)
  $tc=$pp.Presentations.Open("$dir\check-write.pptx",-1,0,0)
  $tb=($tc.Slides.Item(12).Shapes|Where-Object {$_.HasTable -eq -1}|Select-Object -First 1).Table
  $tb.Cell(1,1).Shape.TextFrame.TextRange.Text
  $tb.Cell(3,4).Shape.TextFrame.TextRange.Text
  $tc.Close()
 }
}finally{$deck.Saved=-1;$deck.Close()}


