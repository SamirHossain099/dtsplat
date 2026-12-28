# Sample the dedicated GPU memory of running SC-GS trainings (Windows performance counter
# "GPU Process Memory \ Dedicated Usage", the figure Task Manager shows per process) every 15 s.
# Appends "time,run,GB" to out\revision\scgs_gpu_mem.csv and stops when queue_scgs.py is gone.
# Usage: sample_gpu_mem.ps1 [pattern of the training script, default *train_gui.py*]

$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$out = "$root\out\revision\scgs_gpu_mem.csv"
$pattern = if ($args.Count) { $args[0] } else { "*train_gui.py*" }
if (-not (Test-Path $out)) { "time,run,GB" | Out-File $out -Encoding utf8 }
$idle = 0
while ($idle -lt 8) {
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
    $train = $procs | Where-Object { $_.CommandLine -like $pattern }
    $queue = $procs | Where-Object { $_.CommandLine -like "*queue_scgs.py*" }
    if (-not $queue -and -not $train) { $idle++ } else { $idle = 0 }
    foreach ($p in $train) {
        $run = Split-Path ($p.CommandLine -replace '.*--model_path\s+(\S+).*', '$1') -Leaf
        try {
            $c = Get-Counter "\GPU Process Memory(pid_$($p.ProcessId)_*)\Dedicated Usage" -ErrorAction Stop
            $gb = ($c.CounterSamples | Measure-Object CookedValue -Sum).Sum / 1GB
            if ($gb -gt 0) { "{0},{1},{2:F3}" -f (Get-Date -Format "MM-dd HH:mm:ss"), $run, $gb | Out-File $out -Append -Encoding utf8 }
        } catch { }
    }
    Start-Sleep -Seconds 15
}
"sampler stopped at $(Get-Date -Format 'MM-dd HH:mm')"
