# GalaxyClass – Python-környezet helyreállítása

## Rögzített környezet

Az auditált helyi környezet Windows AMD64 platformon fut, 64 bites CPython 3.13.7 és standard `.venv` használatával. A pip verziója 25.2, a PyTorch buildje `2.15.0+cpu`, a PyTorch Geometric verziója 2.8.1, a scikit-learn verziója 1.9.1. A monitorozás közvetlen függősége a TensorBoard 2.22.0 és a psutil 7.2.2.

- A [requirements.txt](../requirements.txt) a közvetlen forrás-, notebook-, kernel- és tesztfüggőségeket rögzíti.
- A [teljes verziópillanatkép](../requirements-win-amd64-py313-cpu.freeze.txt) a `pip freeze --all` alapján 80 csomagot rögzít. Az 59802 hét csomagot adott hozzá a korábbi 73 verziójának megőrzésével. A teljes freeze verziólista, az 59802 wheel-hashreferenciái külön bizonyítékban szerepelnek.

## Helyreállítás új munkapéldányban

PowerShellben, a projekt gyökeréből előbb ellenőrizd a venv létrehozásához kiválasztott interpretert. Az első parancsnak 3.13.7-es, 64 bites, AMD64-es Pythont kell mutatnia. Ha több 3.13-as telepítés van, a `py -3.13` helyett az ellenőrzött alapinterpreter teljes útvonalát használd. Az alábbi parancsok új, még nem létező `.venv` környezethez valók.

```powershell
py -3.13 -c "import platform, struct, sys; print(sys.executable, platform.python_version(), platform.machine(), struct.calcsize('P') * 8)"
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip --version
```

A csomagtelepítés előtt gondoskodj a pip 25.2-es verziójáról és a Windows AMD64, CPython 3.13 környezethez illő `torch==2.15.0+cpu` wheel igazolt forrásáról. A jelenlegi telepítés eredeti PyTorch-wheel-forrása nyitott kérdés. A projekt nem rögzít csomagindex-URL-t. A teljes újratelepítés tiszta környezetben még nincs ellenőrizve.

Az igazolt forrás rendelkezésre állásakor a közvetlen függőségek telepítéséhez a `requirements.txt` használható. A teljes verziókombináció helyreállításakor ugyanezeket a verziókat a freeze fájlhoz kell igazítani. A CPU-buildet külön ellenőrizd a telepítés után. Minden pip és Python parancsot a projekt explicit interpreterével futtass.

## VS Code és ellenőrzés

A VS Code **Python: Select Interpreter** parancsában válaszd a projekt `.venv\Scripts\python.exe` fájlját. A notebook **Select Kernel** menüjében is ezt a Python-környezetet válaszd. A mentett `python3` kernelnév önmagában nem azonosítja az élő interpretert. A `main.ipynb` történeti metaadata Python 3.12.7-et jelez. A történeti notebookok teljes futtathatósága továbbra sincs igazolva.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import cv2, h5py, IPython, ipykernel, joblib, matplotlib, numpy, pytest, scipy, sklearn, torch, torch_geometric; print(torch.__version__, torch.version.cuda, torch_geometric.__version__, sklearn.__version__)"
```

Az importpróba várt verzióértékei sorrendben `2.15.0+cpu`, `None`, `2.8.1` és `1.9.1`. A `load_metadata_preprocessing()` ellenőrzi a mentett `metadata_preprocessing.joblib` scikit-learn-verzióját, ezért a meglévő artefaktum használatához az 1.9.1-es verzió megőrzése szükséges. A helyi HDF5 és a két split-artefaktum kezelését a [projektkontextus](PROJECT_CONTEXT.md#helyi-adatok-és-mentések) írja le.

## TensorBoard kompatibilitás és helyi megjelenítés

Az 59802 ellenőrzött csomagjai `tensorboard==2.22.0`, `absl-py==2.5.1`, `grpcio==1.86.0`, `Markdown==3.11.4`, `protobuf==7.36.2`, `tensorboard-data-server==0.7.2` és `Werkzeug==3.1.9`. A `psutil==7.2.2` már telepítve volt, és közvetlen függőségként bekerült. A követett requirements és freeze fájlok rögzítik a verziókat.

A felhasználó a hivatalos `https://pypi.org/simple` indexen dry-run feloldást végzett a korábbi freeze constraintjeivel, majd a pontosan kiválasztott hét wheel fájlt letöltötte. A fájlnevek, méretek és SHA-256 értékek egyeztek a független referenciával és a PyPI feloldási tervével. Az izolált probe és a projekt `.venv` ugyanazt a helyi készletet használta, `--no-index --no-deps --no-cache-dir --require-hashes` opciókkal. A parancs az ellenőrzött wheel-készlet és a 73 csomagos kiinduló környezet megléte esetén használható.

```powershell
$evidence = '.venv/PRIVATE_EVIDENCE'
.\.venv\Scripts\python.exe -B -m pip --isolated --disable-pip-version-check --no-cache-dir install --no-index --no-deps --require-hashes --find-links "$evidence/wheels" -r "$evidence/offline-pins.txt"
.\.venv\Scripts\python.exe -B -m pip --disable-pip-version-check check
.\.venv\Scripts\tensorboard.exe --version
```

Mindkét környezetben a `pip check` sikeres volt. A `SummaryWriter` és az `EventAccumulator` importja, a scalarok és képek írása, lezárása és visszaolvasása, valamint a headless Agg confusion matrix renderelése igazolt. A CLI 2.22.0-t jelentett TensorFlow nélküli, csökkentett funkciókészlettel. A tiszta gépes teljes újratelepítés külön ellenőrzésre vár.

Egy meglévő attempt helyi megtekintéséhez a logikai run gyökeréből származó tényleges eseménykönyvtárat add meg. Az alábbi parancs loopback címen, a 6006-os porton szolgál ki. A monitor integrációja eventfájl-visszaolvasással igazolt, a böngészős megjelenítés külön ellenőrzésre vár.

```powershell
$runDir = 'C:\path\to\existing-run'
$attemptId = 'attempt-id'
$eventDir = Join-Path $runDir "attempts/$attemptId/tensorboard"
.\.venv\Scripts\tensorboard.exe --logdir $eventDir --host 127.0.0.1 --port 6006
```

## Pytest-futtatások

A projekt gyökeréből futtasd. A segédfüggvény minden futáshoz saját ideiglenes könyvtárat hoz létre, a pytest `--basetemp` értéke e könyvtár új alkönyvtára. A könyvtár futás után automatikusan törlődik. A `--basetemp` számára ne adj meg adatokat tartalmazó könyvtárat, mert a pytest kiürítheti.

```powershell
function Invoke-GalaxyPytest {
    $pytestFiles = $args
    @'
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory(dir=Path.cwd(), prefix="galaxy-pytest-") as root:
    result = subprocess.run([
        sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "--basetemp", str(Path(root) / "cases"), *sys.argv[1:],
    ])
raise SystemExit(result.returncode)
'@ | .\.venv\Scripts\python.exe -B - @pytestFiles
}

Invoke-GalaxyPytest tests
Invoke-GalaxyPytest tests/test_graph_pipeline.py
Invoke-GalaxyPytest tests/project_data_validation.py
```

Az első parancs a teljes alapcsomagot futtatja projektadatok nélkül. A második a kis szintetikus integrációt választja ki külön. A harmadik csak a helyi HDF5 és a két kanonikus artefaktum csak olvasó validációját futtatja. Ez a fájl az alapértelmezett gyűjtésen kívül van.
