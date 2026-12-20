# Distillation runs for CNN and CNN-LSTM: reuse the finished 25-epoch pre-training of each fold,
# fine-tune with the same fold's RNN-LSTM as teacher (alpha 0.5, temperature 2). 221 features.
$py = (Get-Command python).Source
$here = "E:\ASL_Translation_App_WSASL\rerun_common_test\numpy_impl"
$out = "..\results_gislr_sd_kd"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:PRE = "1"; $env:AUG = "1"; $env:VEL = "0"
$env:PRE_FROM = "..\results_gislr_sd"; $env:KD_TEACHER = "..\results_gislr_sd"
foreach ($m in @("CNN-LSTM", "CNN")) {
  foreach ($f in 1..5) {
    $env:FOLD = "$f"
    $log = "$here\$out\logs\${m}_fold$f.log"
    Start-Process -FilePath $py -ArgumentList "train2.py", "train", $out, $m -WorkingDirectory $here `
      -RedirectStandardOutput $log -RedirectStandardError "$log.err" -WindowStyle Hidden
  }
}
Start-Process -FilePath $py -ArgumentList "keepawake.py", $out -WorkingDirectory $here -WindowStyle Hidden
