# Run in Windows PowerShell from the repository root. Synthesize only spoken text.
$ErrorActionPreference = 'Stop'
$speaker = New-Object -ComObject SAPI.SpVoice
$speaker.Voice = $speaker.GetVoices('Language=804').Item(0)
$speaker.Rate = 0
$sections = [ordered]@{}
foreach ($line in Get-Content -Encoding UTF8 report/REPORT_project_story.md) {
    if ($line -match '^## (\d+:\d+)–') {
        $section = $Matches[1]
        $sections[$section] = ''
    }
    if ($line.StartsWith('> ')) {
        $sections[$section] += $line.Substring(2) + [Environment]::NewLine
    }
}
foreach ($start in $sections.Keys) {
    $stream = New-Object -ComObject SAPI.SpMemoryStream
    $speaker.AudioOutputStream = $stream
    $null = $speaker.Speak($sections[$start])
    $bytes = $stream.GetData().Length
    $bytesPerSecond = $stream.Format.GetWaveFormatEx().AvgBytesPerSec
    [PSCustomObject]@{
        Start = $start
        Seconds = [Math]::Round($bytes / $bytesPerSecond, 1)
        Voice = $speaker.Voice.GetDescription()
    }
}
