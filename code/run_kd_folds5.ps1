# Knowledge distillation on your 5 folds (folds5_split.csv).
#  Teacher: ConvNeXt-Tiny (28 M parameters, ImageNet-pretrained):
#   1. Train the teacher per fold on that fold's TRAIN images only (best checkpoint by
#      validation), same 320 px and strong augmentation as the student. It never sees
#      the fold's test images.
#   2. Train the same slim MobileNetV3 (0.93 M) as the 93.0 % model, same settings, plus
#      distillation from the matching fold's teacher, with two KD settings:
#        T=4, alpha=0.3 (70 % teacher, 30 % true label)   and   T=4, alpha=0.5 (50/50).
#  3. Comparison table vs the plain student (93.0 %) and FeatherNetX. The KD setting
#     (alpha) to report is chosen by validation F1, never by test.
# Finished parts are skipped when restarted.  Usage (venv active, inside kd_package):
#   .\run_kd_folds5.ps1
$common = @("--split", "folds5", "--recipe", "strong", "--image-size", "320")

function Done($name) { return [bool](Get-ChildItem "outputs_folds5\original\$name\*\summary.json" -ErrorAction SilentlyContinue) }
function Run($title, $argList) {
    Write-Host "`n=== $title ===" -ForegroundColor Cyan
    python train.py @argList
    if ($LASTEXITCODE -ne 0) { Write-Host "Failed: $title" -ForegroundColor Red; exit $LASTEXITCODE }
}

foreach ($teacher in @("convnext_tiny")) {
    if (-not (Done "$($teacher)__strong__320px")) {
        Run "teacher: $teacher, 5 folds" (@("--model", $teacher) + $common)
    }
    $teacherRun = (Get-ChildItem "outputs_folds5\original\$($teacher)__strong__320px\*\summary.json" |
                   Sort-Object { $_.Directory.Name } | Select-Object -Last 1).Directory.FullName
    Write-Host "Teacher run: $teacherRun"
    foreach ($alpha in @("0.3", "0.5")) {
        if (-not (Done "mobilenet_v3_small_slim__kd-$($teacher)_T4_a$($alpha)__strong__320px")) {
            Run "student + KD from $teacher (T=4, alpha=$alpha), 5 folds" (@("--model", "mobilenet_v3_small_slim",
                "--kd", "--teacher", $teacher, "--teacher-run", $teacherRun, "--temperature", "4", "--alpha", $alpha) + $common)
        }
    }
}

Write-Host "`n=== comparison ===" -ForegroundColor Cyan
python rescore.py --split folds5
python compare_kd.py --split folds5
Write-Host "`nDone. Comparison table: outputs_folds5\kd_comparison.csv" -ForegroundColor Green
