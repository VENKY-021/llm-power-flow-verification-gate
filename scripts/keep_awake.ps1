# Keeps Windows from sleeping while the paper runs (no permanent setting is changed).
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED; the request ends automatically when this process exits.
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$flags = [uint32]2147483651   # 0x80000003: ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
# (on Modern Standby laptops the display timeout puts the whole system into standby, so the display must be held too)
while ($true) {
    [Win32.Power]::SetThreadExecutionState($flags) | Out-Null
    if (Test-Path "$PSScriptRoot\..\notes\STOP_KEEP_AWAKE") { break }
    Start-Sleep -Seconds 60
}
[Win32.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null   # ES_CONTINUOUS only: release
