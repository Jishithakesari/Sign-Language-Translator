# Extra RNN-LSTM fine-tuning runs (different seed) from each fold's existing pre-training, for the ensemble.
$py = (Get-Command python).Source
$here = "E:\ASL_Translation_App_WSASL\rerun_common_test\numpy_impl"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:PRE = "1"; $env:AUG = "1"; $env:FT_SEED = "2000"
Remove-Item Env:\KD_TEACHER -ErrorAction SilentlyContinue
foreach ($c in @(@("..\results_gislr_sd_rnnc", "..\results_gislr_sd", "0"), @("..\results_gislr_sd_v4c", "..\results_gislr_sd_v4", "1"))) {
  $env:PRE_FROM = $c[1]; $env:VEL = $c[2]
  foreach ($f in 1..5) {
    $env:FOLD = "$f"
    $log = "$here\$($c[0])\logs\RNN-LSTM_fold$f.log"
    Start-Process -FilePath $py -ArgumentList "train2.py", "train", $c[0], "RNN-LSTM" -WorkingDirectory $here `
      -RedirectStandardOutput $log -RedirectStandardError "$log.err" -WindowStyle Hidden
  }
}
