param($W,$Rate)
Add-Type -AssemblyName System.Speech
$d = Get-Content -Raw -Encoding UTF8 "$W\script2.json" | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = [int]$Rate; $i = 0
$cal = "We keep the two sensors apart and let the network decide for every pixel how much of each one to use. The decoder then combines the features at each scale and adds the cloudy image back to give the final result that we compare with the clear target image in the test set."
$s.SetOutputToWaveFile("$W\tts2\cal.wav"); $s.Speak($cal); $s.SetOutputToNull()
foreach ($c in $d) { foreach ($b in $c.l) { $s.SetOutputToWaveFile("$W\tts2\b$i.wav"); $s.Speak(($b[1] -replace '\*','' -replace 'SEN12MS-CR','Sen twelve M S C R' -replace 'ATT-CR','A T T C R' -replace 'CR-Former-L','C R Former L' -replace 'CRAFT-CR','craft C R')); $s.SetOutputToNull(); $i++ } }
$s.Dispose()
