param(
    [ValidateSet("all", "ACM", "DBLP", "IMDB")]
    [string]$Dataset = "all",
    [ValidateSet("all", "random", "degree", "dice", "marginal")]
    [string]$Mask = "all",
    [int]$Device = 0,
    [int]$Epochs = 100,
    [int]$Seed = 0,
    [string]$RunName = ("run_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
)

# Activate the Python environment first. Conversion is a separate step.
$ErrorActionPreference = "Stop"
if ($RunName -notmatch "^[a-zA-Z0-9_-]+$") { throw "Invalid RunName: use letters, digits, _ or -." }
if ($Epochs -lt 1) { throw "Epochs must be positive." }
$datasets = if ($Dataset -eq "all") { @("ACM", "DBLP", "IMDB") } else { @($Dataset) }
$masks = if ($Mask -eq "all") { @("random", "degree", "dice", "marginal") } else { @($Mask) }
$nodeCounts = @{ ACM = 4019; DBLP = 4057; IMDB = 4500 }
Push-Location $PSScriptRoot
try {
    foreach ($ds in $datasets) {
        foreach ($method in $masks) {
            $id = $ds.ToLower() + "_masked_" + $method
            foreach ($file in @("final_meta_path.npz", "feat.npz", "conversion_manifest.json", ($id + ".query"), ($id + ".gt"))) {
                if (-not (Test-Path -LiteralPath "dataset/$id/$file")) {
                    throw "Missing dataset/$id/$file. Run convert_perturbed_to_transzero.py first."
                }
            }
            $manifest = Get-Content -LiteralPath "dataset/$id/conversion_manifest.json" -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($manifest.nodes -ne $nodeCounts[$ds]) { throw "Unexpected node count for $id." }
        }
    }
    $runRoot = Join-Path $PSScriptRoot "results_masked/$RunName"
    if (Test-Path -LiteralPath $runRoot) { throw "Run directory already exists: $runRoot. Choose another -RunName." }
    New-Item -ItemType Directory -Path $runRoot | Out-Null
    foreach ($ds in $datasets) {
        foreach ($method in $masks) {
            $id = $ds.ToLower() + "_masked_" + $method
            $out = Join-Path $runRoot $id
            New-Item -ItemType Directory -Path $out | Out-Null
            Copy-Item -LiteralPath "dataset/$id/conversion_manifest.json" -Destination $out
            Copy-Item -LiteralPath "dataset/$id/$id.query" -Destination $out
            Copy-Item -LiteralPath "dataset/$id/$id.gt" -Destination $out
            $saveDir = $out.Replace([char]92, [char]47) + "/"
            $trainArgs = @(
                "link_pretrain.py", "--dataset", $id, "--device", "$Device",
                "--seed", "$Seed", "--batch_size", "$($nodeCounts[$ds])",
                "--dropout", "0.1", "--hidden_dim", "512", "--hops", "5",
                "--n_heads", "8", "--n_layers", "1", "--pe_dim", "3",
                "--peak_lr", "0.01", "--weight_decay", "0.00001", "--epochs", "$Epochs",
                "--model_name", $id, "--save_path", $saveDir, "--embedding_path", $saveDir
            )
            $trainArgs | ConvertTo-Json | Set-Content -LiteralPath "$out/train_args.json" -Encoding UTF8
            Write-Host "Training $id -> $out"
            & python -u @trainArgs 2>&1 | Tee-Object -FilePath "$out/train.log"
            if ($LASTEXITCODE -ne 0) { throw "Training failed: $id. See $out/train.log" }
            & python -u accuracy_globalsearch.py --dataset $id --embedding_tensor_name $id --EmbeddingPath $saveDir 2>&1 | Tee-Object -FilePath "$out/global_search.log"
            if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $id. See $out/global_search.log" }
        }
    }
    Write-Host "Finished. Results: $runRoot"
} finally {
    Pop-Location
}
