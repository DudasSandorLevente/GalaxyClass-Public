# GalaxyClass installation and usage guide

[English](INSTALLATION_AND_USAGE.md) | [Magyar](INSTALLATION_AND_USAGE.hu.md) | [English README](../README.md)

## 1. Scope

Start with the CPU environment and the data-free checks in sections 2–5. Section 6 exercises the pipeline offline with synthetic data. **Stop there for a smoke test.** Sections 7–18 describe a separate research workflow with the original Galaxy10 DECaLS file, expensive graph generation, human review and a held-out evaluation. The complete public workflow on real data remains untested.

Run each PowerShell block from the checkout root after cloning. Keep the same shell for dependent steps. In a new shell restore `$py`, the run ID and any required approved hashes. Run commands individually, check `$LASTEXITCODE` immediately after each native command and stop on failure. Resume examples are conditional. Never run the whole guide as a script.

Use plain local directories without junctions or symlinks. Before processing data, arrange a trusted record store outside the checkout and all generated trees. Save approvals, exact file hashes, logs, revision and run identifiers there as you go. Protect those records against changes independently of the files they identify. Enter SHA-256 values as 64 lowercase hexadecimal characters without a prefix.

## 2. Verified environment

The verified platform is Windows AMD64 with standard 64-bit CPython 3.13.7, pip 25.2 and Git. The preparation and publication code relies on Windows locking and file semantics. Linux, macOS, CUDA, other architectures and other Python versions have no verification here.

| Component | Pinned version |
| --- | --- |
| PyTorch / PyTorch Geometric | 2.15.0+cpu / 2.8.1 |
| NumPy / SciPy / scikit-learn | 2.5.4 / 1.18.1 / 1.9.1 |
| opencv-python / h5py / joblib | 5.0.0.93 / 3.16.0 / 1.6.0 |
| Matplotlib / IPython / ipykernel | 3.11.2 / 9.18.1 / 7.4.0 |
| TensorBoard / psutil / pytest | 2.22.0 / 7.2.2 / 9.2.0 |

## 3. Obtain the repository

Once the `master` branch is available in the [GalaxyClass repository](https://github.com/DudasSandorLevente/GalaxyClass-Public), clone it into a new directory from a short, writable parent path. Check the revision against your intended release.

```powershell
$url = 'https://github.com/DudasSandorLevente/GalaxyClass-Public.git'
git clone -c core.autocrlf=false --branch master $url GalaxyClass
if ($LASTEXITCODE -ne 0) { throw 'Clone failed' }
Set-Location -LiteralPath .\GalaxyClass -ErrorAction Stop
git config --local --get core.autocrlf
git rev-parse --is-shallow-repository
git rev-parse HEAD
git status --short
```

In trial 60706, setting `core.autocrlf=false` at clone time preserved byte-for-byte copies of tracked files on Windows. Automatic line-ending conversion can change physical checkout bytes while leaving stored Git blobs intact. This setting applies only to this clone. The project may also run with other line-ending settings.

Expect `false` twice, a commit ID and empty status. Keep the full history for source provenance and verification of earlier commits. ZIP archives lack Git history and shallow clones can omit required objects.

## 4. Install the Windows CPU environment

Check the Python launcher selection first. If necessary use the full path of a verified 3.13.7 interpreter for both commands. Use a new checkout with no existing `.venv`.

```powershell
py -3.13 -I -B -c "import platform,struct,sys; print(sys.executable, platform.python_version(), platform.machine(), struct.calcsize('P')*8)"
```

Continue only for `3.13.7 AMD64 64`.

```powershell
if (Test-Path -LiteralPath .venv) { throw 'Environment already exists' }
py -3.13 -I -B -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
$py = '.\.venv\Scripts\python.exe'
& $py -B -m pip --version
```

Confirm pip 25.2 in this environment. The [direct requirements](../requirements.txt) describe the dependencies. Use the complete [80-package snapshot](../requirements-win-amd64-py313-cpu.freeze.txt) and the official PyTorch CPU wheel selected via `https://download.pytorch.org/whl/cpu`. The filename is `torch-2.15.0+cpu-cp313-cp313-win_amd64.whl`. The URL encodes the plus sign as `%2B`.

```powershell
$wheel = 'https://download-r2.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp313-cp313-win_amd64.whl'
$wheelHash = '086f79c78c941b428410dc15f898ce2420a4580ae6983ea314692d71ce76c619'
$wheelDir = Join-Path .venv ('wheel-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $wheelDir -ErrorAction Stop | Out-Null
& $py -I -B -m pip --isolated --disable-pip-version-check --no-cache-dir download --only-binary=:all: --index-url https://pypi.org/simple --no-deps --dest $wheelDir $wheel --progress-bar off
if ($LASTEXITCODE -ne 0) { throw 'Download failed' }
$archive = Join-Path $wheelDir 'torch-2.15.0+cpu-cp313-cp313-win_amd64.whl'
$actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256 -ErrorAction Stop).Hash
if ($actual -ne $wheelHash) { throw 'Wheel SHA-256 mismatch' }
$pinnedWheel = "${wheel}#sha256=${wheelHash}"
& $py -I -B -m pip --isolated --disable-pip-version-check --no-cache-dir install --only-binary=:all: --index-url https://pypi.org/simple -r requirements-win-amd64-py313-cpu.freeze.txt $pinnedWheel --progress-bar off
if ($LASTEXITCODE -ne 0) { throw 'Installation failed' }
& $py -I -B -c "from importlib.metadata import distribution; import json,sys; d=json.loads(distribution('torch').read_text('direct_url.json')); assert d['url']==sys.argv[1] and d['archive_info']['hashes']['sha256']==sys.argv[2]; print('Recorded torch wheel matches')" $wheel $wheelHash
if ($LASTEXITCODE -ne 0) { throw 'Wheel record mismatch' }
& $py -I -B -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
& $py -I -B -c "from importlib.metadata import version; from pathlib import Path; pins=dict(line.split('==') for line in Path('requirements-win-amd64-py313-cpu.freeze.txt').read_text(encoding='utf-8').splitlines() if line.strip() and not line.startswith('#')); assert len(pins)==80 and all(version(k)==v for k,v in pins.items()); print('80/80 versions match')"
if ($LASTEXITCODE -ne 0) { throw 'Version check failed' }
```

Run the block as a unit. Stop if the downloaded file fails the SHA-256 check. During installation pip downloads the wheel again and verifies it against the `#sha256` URL fragment. The final checks verify the digest recorded by pip and all 80 versions. Keep the wheel source and hash with your environment record. The snapshot pins versions and does not provide archive hashes for every package. A direct URL entry for torch in a local freeze is expected.

## 5. Quick start without the dataset

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m pip check
& $py -B -c "import platform,sys; print(sys.executable,platform.python_version(),platform.machine())"
& $py -B -c "import cv2,h5py,IPython,ipykernel,joblib,matplotlib,numpy,pytest,scipy,sklearn,torch,torch_geometric,psutil,tensorboard; print(torch.__version__,torch.version.cuda,torch_geometric.__version__,sklearn.__version__,tensorboard.__version__,pytest.__version__)"
& $py -B -c "from source.GalaxyGNN import GalaxyGNN; n=sum(p.numel() for p in GalaxyGNN().parameters() if p.requires_grad); print(n); assert n==6954"
& $py -B -m scripts.prepare_canonical_dataset --help
& $py -B -m scripts.prepare_public_quality_plan --help
& $py -B -m scripts.train_galaxy_gnn start --help
& $py -B -m scripts.evaluate_galaxy_gnn evaluate --help
```

Expect no broken requirements, the project interpreter, `2.15.0+cpu None 2.8.1 1.9.1 2.22.0 9.2.0`, **6954** trainable parameters and usage text. Instantiation requires no inference.

## 6. Synthetic end-to-end integration

The [integration test](../tests/test_public_cli_workflow.py) works offline after installation. Use the successful Windows regression layout `env/a7<unique>/t` under the checkout. Keep evaluator scratch space outside protected `.venv`. **Pytest can empty its base directory.** Allocate a fresh target for each invocation.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf8'
function New-GalaxyTestBase {
    $parent = Join-Path $PWD.Path ('env\a7' + [guid]::NewGuid().ToString('N').Substring(0,8))
    New-Item -ItemType Directory -Path $parent -ErrorAction Stop | Out-Null
    Join-Path $parent 't'
}
$base = New-GalaxyTestBase
& $py -B -m pytest -p no:cacheprovider --basetemp $base --tb=short -rs -v tests/test_public_cli_workflow.py
```

Expect one passing test. It builds a temporary Git project with 80 synthetic RGB images. The fixture supplies test identities internally to the preparation parsers. There is no public flag to relax dataset checks. Four exclusions leave 54 training, 11 validation and 11 test examples. The test generates and validates ten real graph batches, interrupts training after a committed epoch, resumes to two epochs, checks TensorBoard events and evaluates all 11 held-out examples. These results have no scientific performance interpretation.

For an optional unfiltered repository regression in the same shell use a separate base.

```powershell
$base = New-GalaxyTestBase
& $py -B -m pytest -p no:cacheprovider --basetemp $base --tb=short -rs -v
```

On one verified Windows system the isolated test took about 145 seconds. The historical full regression (60704A7) took about 61 minutes 58 seconds in pytest. Of 2295 cases collected, 2286 passed and 9 symlink tests were skipped due to insufficient privileges (`WinError 1314`). There were no failures, errors or deselections. Times and privilege-dependent skips can vary.

Both checks below apply to commit `0130a13fce9efa82c1355c15d39d06dfb03b5bd5`.

- **60705-R1B, latest full regression.** Pytest collected 2295 cases. 2286 passed and 9 were skipped due to Windows symlink privileges (`WinError 1314`). There were 0 failures, errors or deselections in total and 11 751 warnings. Exit code was 0 and runtime was 4198.91 seconds.
- **60706, independent installation trial.** On the same Windows AMD64 machine, a separate clone and fresh virtual environment (CPython 3.13.7, pip 25.2) matched 80/80 versions. `pip check` and Quick Start passed (6954 trainable parameters). The synthetic CLI integration passed 1 test and the historical Git fixture passed 15 tests. No new P0 or P1 issues surfaced.

## 7. Obtain and verify Galaxy10 DECaLS

Download the original `Galaxy10_DECals.h5` from [Zenodo record 10845026](https://zenodo.org/records/10845026) separately. It is absent from the repository. Create `galaxy` if needed and place the file there without overwriting existing data. The `Galaxy10_DECals_NoDuplicated.h5` variant and other repackaged copies have different identities. Renaming them cannot satisfy the contract.

```powershell
$dataset = Get-Item -LiteralPath 'galaxy/Galaxy10_DECals.h5' -ErrorAction Stop
$digest = (Get-FileHash -LiteralPath $dataset.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
$dataset.Length
$digest
if ($dataset.Length -ne 2735267419 -or $digest -ne '19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571') {
    throw 'Unexpected Galaxy10 DECaLS identity'
}
```

Keep the original immutable. The following populations are acceptance criteria for this specific file. They have yet to be demonstrated in a complete public production run.

| Population | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Canonical | 12415 | 2660 | 2661 | 17736 |
| Quality v1 | 12413 | 2659 | 2661 | 17733 |

## 8. Prepare the canonical dataset

```powershell
& $py -B -m scripts.prepare_canonical_dataset --execute
```

The command verifies the HDF5 input, creates the canonical split indices and fits metadata preprocessing on training rows alone. Expect `cache/splits/dataset_splits.npz` and `cache/splits/metadata_preprocessing.joblib`. Keep `cache/canonical.lock`. Record the JSON counts and SHA-256 values outside the checkout.

Preparation commands refuse overwrites and have no partial resume. Before reusing existing results, verify their origin, complete inventory and hashes against trusted records. Never load an untrusted joblib file. An interruption can leave staging files or an incomplete pair, especially when publishing into an existing directory. Inspect both destinations and `cache/.canonical-*` before proceeding.

## 9. Apply quality filtering

```powershell
& $py -B -m scripts.prepare_quality_dataset --execute
```

This stage needs the original HDF5, canonical lock and canonical pair. It verifies the pair against regenerated artifacts and scans every image. Under `constant-rgb-v1` an image is excluded if all its pixels have the same RGB triplet. The three channels need not equal each other.

| HDF5 index | Original split | Position in split | Label |
| ---: | --- | ---: | ---: |
| 12659 | train | 7634 | 7 |
| 11492 | train | 11863 | 6 |
| 15422 | validation | 1079 | 8 |

Indices and positions are zero-based. Filtering preserves split membership and retained order. Preprocessing is fitted again using only retained training rows. Check the quality counts in section 7 and save the JSON hashes. The new `cache/splits/quality_v1/` contains `dataset_splits.npz`, `metadata_preprocessing.joblib` and `dataset_manifest.json`. Preserve the canonical originals. Inspect `cache/.quality-*` and the target after interruption.

## 10. Prepare and approve a public graph plan

```powershell
git status --short
git rev-parse HEAD
& $py -B -m scripts.prepare_public_quality_plan --execute --output cache/plan.json --reference-id quality-public-001
Get-FileHash -Algorithm SHA256 -LiteralPath cache/plan.json
```

Require a clean checkout before generation. The planner repeats the image audit, checks input artifacts and verifies the creator revision and source identities against Git history. It creates a new schema v2 plan for `quality-v1-generated-v1` without generating graphs. Choose a meaningful, nonblank reference ID to identify the planned build. Use `cache/plan.json` or a fresh `cache/plan-NAME.json` and keep that path consistent throughout. Use only ASCII letters, digits, underscores and hyphens for `NAME`. Inspect `cache/.plan-*` after interruption.

| Optional integer flag | Default | Constraint |
| --- | ---: | --- |
| `--batch-size` | 25 | Positive graph count per stored batch |
| `--neuron-count` | 80 | At least 2 |
| `--blur` | 5 | Positive and odd |
| `--bottom` | 50 | 0–254 |
| `--top` | 255 | Above bottom, at most 255 |
| `--window-half-size` | 4 | Positive |
| `--density-window` | 4 | Positive |

**Human review required.** Check the revision, reference ID, HDF5 and artifact digests, exclusions, split fingerprints, parameters and expected counts. At 25 graphs per batch expect 497 train, 107 validation and 107 test batches. Approve the exact plan bytes and save their SHA-256 independently. A parameter change requires a new plan and review. Keep the clean checkout at the approved commit. The historical production reference identifies a different cache and cannot approve a public build.

## 11. Monitor resources

In a separate PowerShell terminal at the root, choose a single sample, twelve samples or continuous observation. Use `--path` with an existing directory on each relevant volume.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m scripts.monitor_resources --once --path .
& $py -B -m scripts.monitor_resources --interval 5 --count 12 --path .
& $py -B -m scripts.monitor_resources --interval 5 --path .
```

The interval is in seconds. Ctrl+C in this terminal stops only the monitor. It reports system samples and takes no automatic action. `UNKNOWN` means a reading was unavailable.

| Metric | Suggested at start | Warning | Critical |
| --- | --- | --- | --- |
| Available physical RAM | ≥ 4 GiB | < 3 GiB | < 2 GiB |
| Windows commit charge / commit limit | ≤ 80% | > 85% | > 95% |
| Free disk space | ≥ 8 GiB | < 8 GiB | < 256 MiB |

Windows commit tracks memory commitments against the system limit separately from physical RAM availability. These are operational thresholds. Production minimum requirements, peak use, total cache size and generation time remain unverified.

## 12. Generate or resume the graph cache

Use only a trusted local writer. Begin with an absent or empty `cache/graphs_v2_quality_v1_public`. Before starting, select a new log in your external record store. The example uses a unique file under your home directory, assuming it is outside the checkout. Protect and retain the output throughout generation.

```powershell
$Plan = Read-Host 'Approved plan SHA-256 from the external record'
$log = Join-Path $HOME ('writer-' + [guid]::NewGuid().ToString('N') + '.log')
$log
& $py -B -m scripts.build_quality_graph_cache --execute --plan cache/plan.json --plan-sha256 $Plan | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw 'Inspect writer state before continuing' }
```

The exclusive `_runs/writer.lock` coordinates access. Keep the file after release. The immutable `_runs/manifest.json` binds initialization to the build. The evolving `_runs/batches.json` ledger binds that manifest and records batch identities. Each split has a `config.json` and serialized `batch_*.pt` files.

1. For each ledger update, `next-ledger-sha256=` announces the intended bytes before publication. `ledger-sha256=` confirms the verified publication. Retain both lines in sequence, including initialization.
2. A pending ledger identifies a batch awaiting completion. The committed ledger records it in `batches` and clears `pending`. Both transitions have their own digest announcements and confirmations.
3. Require a zero exit and the final `verified 711 batches; ledger-sha256=...` line for the default plan. Preserve that **final verified digest** separately with the plan ID and log. An intermediate confirmation cannot establish completion.

To interrupt, use Ctrl+C once in the writer terminal and wait for exit. Preserve the log, lock and files. Before resuming, match the on-disk state to an independently recorded writer digest for that exact transition. If interrupted between announcement and confirmation, check which recorded state actually reached disk. A local digest can help compare known records. It cannot supply lost trust.

```powershell
$ResumeLedger = Read-Host 'Externally recorded SHA-256 matching the interrupted ledger'
$log = Join-Path $HOME ('resume-' + [guid]::NewGuid().ToString('N') + '.log')
& $py -B -m scripts.build_quality_graph_cache --execute --plan cache/plan.json --plan-sha256 $Plan --resume $ResumeLedger | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw 'Resume failed' }
```

Resume requires completed initialization, matching provenance, the original approved plan and a consistent verified inventory. The writer verifies accepted batches and reconciles a pinned pending batch, regenerating missing pending bytes when appropriate. Require the same final verification after resume. Without a trusted matching record, stop and preserve the incomplete build.

## 13. Audit a reference candidate and obtain human approval

After the writer exits, use the same clean checkout, original dataset, both split sets and complete public cache.

```powershell
$FinalLedger = Read-Host 'Final verified ledger SHA-256 from the trusted writer record'
& $py -B -m scripts.prepare_public_quality_reference --execute --plan cache/plan.json --plan-sha256 $Plan --ledger-sha256 $FinalLedger --output cache/reference-candidate.json
if ($LASTEXITCODE -ne 0) { throw 'Candidate audit failed' }
Get-FileHash -LiteralPath cache/reference-candidate.json -Algorithm SHA256
```

The plan describes expected generation. Only the completed writer ledger can bind the actual serialized batches in this protocol. The auditor checks provenance, inventory and byte identities before loading trusted batches, then checks structure, order and population. Deserialization with `weights_only=False` can execute code. A hash from an unknown producer offers no safety guarantee. Even a trusted digest establishes byte identity only within its chain of custody. This audit does not independently recompute every graph or establish scientific correctness.

Review the new candidate and JSON summary against the approved plan, trusted writer evidence and expected populations. Inspect `cache/.candidate-*` and the target after interruption. Never overwrite an earlier candidate. After explicit human approval, save the approved file digest separately from **both** the reference and the cache. Keep the file unchanged at the candidate path used below.

## 14. Validate the complete public cache

```powershell
$Ref = Read-Host 'Approved reference SHA-256 from the external record'
& $py -B -m scripts.validate_graph_cache --cache-dir cache/graphs_v2_quality_v1_public --quality-dir cache/splits/quality_v1 --references cache/reference-candidate.json --reference-sha256 $Ref
```

Run separately from the writer. Preserve the report and exit code. Continue only on exit 0, `PASS` and `full_cache_accepted=true`. This acceptance applies to the specified public profile. Historical cache and original physical inventory claims are outside its scope.

## 15. Prepare a local training configuration

Use the [public example](../configs/training.public.example.json) after successful validation. Run this once per new run, with a fresh local filename for subsequent runs. The example uses a local drive path, converts separators to forward slashes and preserves the template's JSON numeric types. Exclusive creation prevents accidental replacement. The parent `cache` already exists at this stage.

```powershell
$root = $PWD.Path.Replace('\','/')
$RunId = 'public-' + [guid]::NewGuid().ToString('N')
$configPath = Join-Path $PWD.Path 'cache/training.public.json'
$template = Get-Content -Raw -Encoding UTF8 -LiteralPath 'configs/training.public.example.json'
$content = $template.Replace('C:/GalaxyClass',$root).Replace('public-quality-seed42-001',$RunId)
$parsed = $content | ConvertFrom-Json -ErrorAction Stop
if ($parsed.data.root -ne $root -or $parsed.run_id -ne $RunId) { throw 'Unexpected template' }
$bytes = [Text.UTF8Encoding]::new($false).GetBytes($content)
$stream = [IO.File]::Open($configPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
try { $stream.Write($bytes,0,$bytes.Length) } finally { $stream.Dispose() }
& $py -B -c "from pathlib import Path; from source.TrainingConfig import load_run_config; import sys; print(load_run_config(Path(sys.argv[1])).run_id)" $configPath
```

Confirm the printed ID and review the BOM-free UTF-8 file. Keep the same ID, paths and config for resume. Check that `data.references` identifies the approved candidate. Record the config digest and ID alongside the independent reference digest.

- **Model.** GalaxyGNN uses two 64-channel graph convolutions, global mean pooling, four metadata features and a 32-unit hidden classifier. Each node has three features. The output covers ten classes.
- **Numerics.** CPU float32, two intra-op threads, one inter-op thread, deterministic algorithms with errors enabled, highest float32 matrix multiplication precision and deterministic MKLDNN. The model, Python, NumPy, Torch, sampler and generator seeds are all 42.
- **Optimization.** Training and validation mini-batches are 16 and 64. Training uses balanced class weights from training data, Adam with learning rate 0.001, betas 0.9 and 0.999, epsilon 1e-8, zero weight decay, gradient norm clipping at 1.0 and no scheduler.
- **Selection.** The limit is 100 epochs. Early stopping uses patience 20 and requires improvement greater than 0.001 to reset patience. Best checkpoint selection maximizes exact validation macro F1, breaking ties by lower unweighted validation cross-entropy and then earlier epoch.
- **Integrity and monitoring.** Keep `full_batch_hash` true and TensorBoard mode `required`. Preserve the source revision, runtime and validated inputs. Keep training output separate from the dataset and cache subdirectories.

## 16. Start, inspect and resume training

Start only with a new run ID and the approved external reference hash. This can be a long CPU workload.

```powershell
& $py -B -m scripts.train_galaxy_gnn start --config $configPath --reference-sha256 $Ref
```

For inspection, including after Ctrl+C, restore the original values if using a new shell.

```powershell
$configPath = Join-Path $PWD.Path 'cache/training.public.json'
$RunId = (Get-Content -Raw -Encoding UTF8 -LiteralPath $configPath | ConvertFrom-Json).run_id
& $py -B -m scripts.train_galaxy_gnn status --runs-root runs --run-id $RunId
```

Read `lifecycle`, `head` and any diagnostic detail. Status is a snapshot that can race an active writer. After interruption, wait for the process to release its locks. Resume requires an accepted bootstrap, a valid nonterminal commit chain, compatible source, runtime, configuration and data, and an available writer lock. Uncommitted epoch work is discarded from the scientific record.

```powershell
& $py -B -m scripts.train_galaxy_gnn resume --config $configPath --reference-sha256 $Ref
```

Use this for an eligible interrupted run. A `FAILED` run additionally requires `--allow-failed` after diagnosis. That flag cannot repair inconsistent state. Resume is blocked if the initial checkpoint is missing, the HEAD is terminal or the run is `COMPLETED`. Never extend the epoch limit in place. Use a fresh run for a changed experiment.

## 17. Monitor with TensorBoard

From another terminal restore `$RunId` as in section 16. Use a real attempt directory from the listing.

```powershell
$attempts = Join-Path $PWD.Path "runs/$RunId/attempts"
Get-ChildItem -LiteralPath $attempts -Directory
$attemptId = Read-Host 'Enter the attempt directory name'
$eventDir = Join-Path $attempts "$attemptId/tensorboard"
if (-not (Test-Path -LiteralPath $eventDir -PathType Container)) { throw 'Missing event directory' }
.\.venv\Scripts\tensorboard.exe --logdir $eventDir --host 127.0.0.1 --port 6006
```

Open `http://127.0.0.1:6006` locally. Check `epoch/validation/metrics/macro_f1` across attempts. Ctrl+C stops the viewer. The required event writer runs during training independently of the browser. Committed epoch records remain authoritative if graphs lag or an attempt ends early.

## 18. Evaluate the held-out test set independently

Wait for `COMPLETED` and a consistent terminal training HEAD. Freeze the trusted run before collecting evidence. Review its manifest, resolved configuration, accepted commit chain and validation selection against the original training records. Status alone cannot establish provenance. At trusted completion, record these file digests outside the run, together with the approved reference digest.

```powershell
$run = Join-Path $PWD.Path "runs/$RunId"
$headFile = Join-Path $run 'state/HEAD.json'
$accepted = Get-Content -Raw -Encoding UTF8 -LiteralPath $headFile | ConvertFrom-Json
$bestFile = Join-Path $run $accepted.best_checkpoint.path
$bestDigest = (Get-FileHash -LiteralPath $bestFile -Algorithm SHA256).Hash.ToLowerInvariant()
if ($bestDigest -ne $accepted.best_checkpoint.sha256) { throw 'Checkpoint mismatch' }
Get-FileHash -LiteralPath (Join-Path $run 'manifest.json'),$headFile,$bestFile -Algorithm SHA256 | Format-List Path,Hash
```

Verify the checkpoint path and digest against the audited best epoch, which may precede the final epoch. The training HEAD digest covers the exact bytes of `state/HEAD.json`. Git HEAD identifies a source commit. Never reconstruct trust by hashing an unknown run at evaluation time.

**Output isolation matters.** Here `data.root` spans the checkout, so even a relative `Evaluations` inside it overlaps protected data. Use a new absolute directory under an existing writable parent outside the checkout. The example assumes your home directory allows this. Avoid aliases and any ancestor or descendant overlap with data, references, caches, quality artifacts, source, environment or training roots.

```powershell
$Ref = Read-Host 'Approved reference SHA-256'
$Manifest = Read-Host 'Retained training manifest.json SHA-256'
$Head = Read-Host 'Retained training state/HEAD.json SHA-256'
$Best = Read-Host 'Retained best checkpoint SHA-256'
$outputRoot = Join-Path $HOME ('GalaxyClass-evaluations-' + [guid]::NewGuid().ToString('N'))
& $py -B -m scripts.evaluate_galaxy_gnn evaluate --runs-root runs --run-id $RunId --output-root $outputRoot --reference-sha256 $Ref --manifest-sha256 $Manifest --head-sha256 $Head --best-checkpoint-sha256 $Best
```

The evaluator uses the selected checkpoint on the held-out test split with default batch size 4 and one cached batch. Require exit 0, `PASS` and full test coverage (2661 expected for this dataset). Preserve the JSON response separately. Compare the published file's byte length and SHA-256 with `report_size_bytes` and `report_sha256` at `report_path`. The report includes coverage, loss, classification metrics, provenance, runtime and integrity information. Keep test results out of tuning and model selection.

## 19. Storage map

| Location | Contents |
| --- | --- |
| `galaxy/` | Original HDF5 input |
| `cache/splits/` and `quality_v1/` beneath it | Canonical pair, filtered pair and quality manifest |
| `cache/` | Plan, candidate, local training config and persistent canonical lock |
| `cache/graphs_v2_quality_v1_public/` | Split configs, graph batches and `_runs/` control files |
| `runs/<run_id>/` | Resolved `config.json`, `manifest.json`, `state/status.json` and `state/HEAD.json` |
| Under the run | `checkpoints/`, `commits/`, `records/`, `metrics/` and `attempts/<attempt_id>/tensorboard/` |
| External evaluation root | `<run_id>/<evaluation_id>.json` |
| Separate trusted record store | Approved digests, writer transitions, environment, review and validation records |

Keep generated data, logs and local configurations out of source control. Preserve the complete accepted run and its dependencies when archiving.

## 20. Troubleshooting and safe recovery

| Symptom | Action |
| --- | --- |
| Wrong Python, wheel tag, build or digest | Stop. Check launcher selection, AMD64, the CPython 3.13 wheel and official URL. Isolate a suspect environment. |
| `pip check` fails | Review conflicts against the entire freeze. Recreate in a fresh location with the pinned versions before using serialized artifacts. |
| HDF5 size or digest differs | Verify record, filename and download completeness. Preserve the suspect copy separately. |
| Existing or partial artifacts | Inspect staging and destination together. Keep trusted complete sets intact. If consistency cannot be established, restart in a separate clean checkout. |
| Dirty checkout or revision mismatch | Inspect `git status --short` and `git diff`. Preserve edits and use a clean checkout at the approved revision. |
| Writer lock busy | Identify the active owner and wait. A persistent lock file alone does not imply a running writer. Never remove it to force access. |
| Lost ledger record or rejected validation | Recover independent records and inspect the first failed check. Without trustworthy evidence, isolate the build and generate a fresh one under a reviewed plan. Block training until acceptance. |
| Resume rejected | Check lifecycle, last accepted commit, runtime, inputs and config. Preserve all prior checkpoints. Start a new run if incompatible. |
| Evaluation publication rejected | Check protected roots, aliases, parent permissions and existing reports. Review publication status before retrying with a separate output directory. |
| Windows `WinError 1314` | Symlink creation privileges were unavailable for nine test cases. Record skips and repeat those checks in a suitably authorized environment for coverage. |
| PyTorch or PyG warnings | The verified run reported `torch.jit.script` and `typing._eval_type` deprecation warnings. Inspect new warnings and actual exit codes separately. TensorBoard may report reduced functionality without TensorFlow. |
| Low RAM, high commit or low disk | Postpone startup or interrupt the workload in its own terminal before exhaustion. Preserve state, restore capacity and check resume eligibility. |

## 21. Reproducibility limits

The historical 603–604 scientific baseline belongs to its original artifacts and provenance. The public `quality-v1-generated-v1` profile creates a new cache with its own approval chain. Matching counts, seeds and parameters alone cannot guarantee identical graphs or metrics.

The synthetic integration demonstrates execution, state recovery and integrity checks at small scale. Full real-data preparation, graph generation, training and evaluation through the public chain remain to be demonstrated. Maintain train-only fitting, complete train and validation coverage and validation-only selection. Test-byte integrity checks are permitted before final evaluation. Reserve predictive test use for the independent final assessment.

## 22. Further reading and attribution

See the [project overview and scientific background](../README.md), [third-party notices and required credits](../THIRD_PARTY_NOTICES.md) and [software license](../LICENSE). The [environment notes](ENVIRONMENT_SETUP.md) describe earlier setup work. Use section 4 here for the verified public installation procedure.

Cite **W. Henry Leung and Jo Bovy (2024), Galaxy10 DECaLS, v1, Zenodo**, [DOI 10.5281/zenodo.10845026](https://doi.org/10.5281/zenodo.10845026). See also the [astroNN dataset documentation](https://astronn.readthedocs.io/en/latest/galaxy10.html). The dataset carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain notices, credit the creators and source, link the license and indicate changes. Review derived artifacts before distribution.

Display [Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/) with applicable survey images and include the full current survey acknowledgment in scientific publications. Credit Galaxy Zoo volunteers and cite the relevant Galaxy Zoo 2 and Galaxy Zoo DECaLS papers listed in the third-party notices.
