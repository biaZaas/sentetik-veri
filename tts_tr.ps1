# Türkçe metni Windows OneCore sesiyle (ör. Microsoft Tolga) WAV dosyasına çevirir.
# Kullanım: powershell -NoProfile -ExecutionPolicy Bypass -File tts_tr.ps1 -Text "Merhaba" -Out cikti.wav [-Rate 1.0]
#          (Türkçe karakterlerin bozulmaması için metin -TextFile ile UTF-8 dosyadan da verilebilir)
param([string]$Text, [string]$TextFile, [Parameter(Mandatory)][string]$Out, [double]$Rate = 1.0)
$ErrorActionPreference = "Stop"
if ($TextFile) { $Text = [System.IO.File]::ReadAllText($TextFile, [System.Text.Encoding]::UTF8).Trim() }
if (-not $Text) { throw "-Text ya da -TextFile gerekli" }
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, [Type]$t) { $task = $asTask.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(); $task.Result }

$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.Language -eq 'tr-TR' } | Select-Object -First 1
if (-not $voice) { throw "tr-TR ses bulunamadı" }
$synth.Voice = $voice
$synth.Options.SpeakingRate = $Rate
$stream = Await ($synth.SynthesizeTextToStreamAsync($Text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
$reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
$n = [uint32]$stream.Size
$null = Await ($reader.LoadAsync($n)) ([uint32])
$bytes = New-Object byte[] $n
$reader.ReadBytes($bytes)
[System.IO.File]::WriteAllBytes($Out, $bytes)
Write-Output "$($voice.DisplayName) -> $Out ($n bayt)"
