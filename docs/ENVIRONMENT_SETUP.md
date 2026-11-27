# GalaxyClass – Python-környezet helyreállítása

## Rögzített környezet

Az auditált helyi környezet Windows AMD64 platformon fut, 64 bites CPython 3.13.7 és standard `.venv` használatával. A pip verziója 25.2, a PyTorch buildje `2.15.0+cpu`, a PyTorch Geometric verziója 2.8.1, a scikit-learn verziója 1.9.1.

- A [requirements.txt](../requirements.txt) a közvetlen forrás-, notebook-, kernel- és tesztfüggőségeket rögzíti.
- A [teljes verziópillanatkép](../requirements-win-amd64-py313-cpu.freeze.txt) az auditált `.venv` 73 csomagját rögzíti a `pip freeze --all` eredményéből. A wheel-források, a csomagfájlok hashértékei és a feloldási garanciák nem részei a pillanatképnek.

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
