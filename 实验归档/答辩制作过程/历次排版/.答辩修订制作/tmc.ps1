param([int]$rate=0)
$voice=New-Object -ComObject SAPI.SpVoice
$voice.Voice=$voice.GetVoices("Language=804").Item(0)
$voice.Rate=$rate
$duration=@()
$i=0
foreach($line in (Get-Content -Encoding utf8 candidate.txt|Select-Object -First 12)){
$i++;$text=$line.Split('|')[2].Replace('LinCIR','林瑟').Replace('SEARLE','瑟尔').Replace('MagicLens','麦吉克兰斯').Replace('CLIP','克利普')
$stream=New-Object -ComObject SAPI.SpMemoryStream
$voice.AudioOutputStream=$stream
[void]$voice.Speak($text)
$duration+= [Math]::Round($stream.GetData().Length / $stream.Format.GetWaveFormatEx().AvgBytesPerSec,1)
}
$duration -join ', '
($duration|Measure-Object -Sum).Sum


