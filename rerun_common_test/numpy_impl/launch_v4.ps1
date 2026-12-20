# Detached relaunch of the v4 runs (velocity features, 35 pre-training epochs).
$py = (Get-Command python).Source
$here = "E:\ASL_Translation_App_WSASL\rerun_common_test\numpy_impl"
$out = "..\results_gislr_sd_v4"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:PRE = "1"; $env:AUG = "1"; $env:PRE_EPOCHS = "35"; $env:VEL = "1"
foreach ($m in @("RNN-LSTM")) {
  foreach ($f in 1..5) {
    $env:FOLD = "$f"
    $log = "$here\$out\logs\${m}_fold$f.log"
    Start-Process -FilePath $py -ArgumentList "train2.py", "train", $out, $m -WorkingDirectory $here `
      -RedirectStandardOutput $log -RedirectStandardError "$log.err" -WindowStyle Hidden
  }
}
Start-Process -FilePath $py -ArgumentList "keepawake.py", $out -WorkingDirectory $here -WindowStyle Hidden
