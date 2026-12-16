# Event-based watcher: blocks until the agent loop produces an event, then prints it and exits.
# Events: new commit (.git/logs/HEAD), loop log line (.agent-logs-loop.out), findings-*.md change.
param([int]$TimeoutSec = 3600)
$repo = Split-Path -Parent $PSScriptRoot
$targets = @(
  @{ Dir = "$repo\.git\logs"; Filter = "HEAD" },
  @{ Dir = $repo; Filter = ".agent-logs-loop.out" },
  @{ Dir = "$repo.agent-logs"; Filter = "*.jsonl" },
  @{ Dir = $repo; Filter = "findings-*.md" }
)
$watchers = foreach ($t in $targets) {
  $w = New-Object System.IO.FileSystemWatcher $t.Dir, $t.Filter
  $w.NotifyFilter = [IO.NotifyFilters]'LastWrite,Size,FileName'
  $w.EnableRaisingEvents = $true
  Register-ObjectEvent $w Changed -SourceIdentifier ("fsw-" + [guid]::NewGuid()) | Out-Null
  Register-ObjectEvent $w Created -SourceIdentifier ("fsw-" + [guid]::NewGuid()) | Out-Null
  $w
}
$e = Wait-Event -Timeout $TimeoutSec
if ($e) {
  Start-Sleep -Milliseconds 1500   # let git/agent finish writing the burst
  Write-Output ("EVENT " + $e.SourceEventArgs.ChangeType + ": " + $e.SourceEventArgs.Name)
} else { Write-Output "TIMEOUT" }
Get-EventSubscriber | Unregister-Event; Get-Event | Remove-Event
$watchers | ForEach-Object { $_.Dispose() }
