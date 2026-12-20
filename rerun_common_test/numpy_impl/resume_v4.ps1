# Run at login: relaunches unfinished training (RNN-LSTM v4 and the CNN/CNN-LSTM distillation runs).
# Finished folds exit immediately; interrupted ones resume from their last saved epoch.
$here = "E:\ASL_Translation_App_WSASL\rerun_common_test\numpy_impl"
$root = "E:\ASL_Translation_App_WSASL\rerun_common_test"
$startup = Join-Path ([Environment]::GetFolderPath("Startup")) "resume_asl_training.cmd"
$v4 = @(Get-ChildItem "$root\results_gislr_sd_v4\fold_RNN-LSTM_*.json" -ErrorAction SilentlyContinue).Count
$kd = @(Get-ChildItem "$root\results_gislr_sd_kd\fold_*.json" -ErrorAction SilentlyContinue).Count
if ($v4 -ge 5 -and $kd -ge 10) { Remove-Item $startup -ErrorAction SilentlyContinue; exit }
$running = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*train2.py*" }).Count
if ($running -gt 0) { exit }
Start-Sleep -Seconds 60
Add-Content "$root\results_gislr_sd_v4\logs\restarts.txt" "relaunched $(Get-Date)"
if ($v4 -lt 5) { & "$here\launch_v4.ps1" }
if ($kd -lt 10) { & "$here\launch_kd.ps1" }
