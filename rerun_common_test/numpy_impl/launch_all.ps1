# Detached launch: keeps training after the terminal is closed.
$py = (Get-Command python).Source
$here = "E:\ASL_Translation_App_WSASL\rerun_common_test\numpy_impl"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:PRE = "1"; $env:AUG = "1"; $env:PRE_EPOCHS = "25"
$jobs = @(@("..\results_gislr_sd", "RNN-LSTM"), @("..\results_gislr_v3", "CNN"), @("..\results_gislr_v3", "CNN-LSTM"))
foreach ($j in $jobs) {
  foreach ($f in 1..5) {
    $env:FOLD = "$f"
    $log = "$here\$($j[0])\logs\$($j[1])_fold$f.log"
    Start-Process -FilePath $py -ArgumentList "train2.py", "train", $j[0], $j[1] -WorkingDirectory $here `
      -RedirectStandardOutput $log -RedirectStandardError "$log.err" -WindowStyle Hidden
  }
}
Start-Process -FilePath $py -ArgumentList "keepawake.py", "..\results_gislr_sd", "..\results_gislr_v3" -WorkingDirectory $here -WindowStyle Hidden
