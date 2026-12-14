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

A történeti környezet feltárásakor az eredetileg telepített PyTorch wheel forrása még nyitott kérdés volt. A későbbi 60702E2A telepítési próba Windows AMD64 rendszeren, CPython 3.13.7 és pip 25.2 mellett igazolta a következő CPU wheel használatát a teljes freeze fájllal. Mind a 80 csomag verziója egyezett, a `pip check` és az alapvető működési próba sikerült.

- [Hivatalos PyTorch CPU wheel](https://download-r2.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp313-cp313-win_amd64.whl)
- SHA-256 `086f79c78c941b428410dc15f898ce2420a4580ae6983ea314692d71ce76c619`

A [publikus útmutató](INSTALLATION_AND_USAGE.hu.md) 3–5. fejezete bemutatja a klónra korlátozott `core.autocrlf=false` beállítást, a wheel telepítés előtti SHA-256 ellenőrzését, a hashhez kötött telepítést és a CPU-build ellenőrzését. A 60706 próba azonos gépen, külön klónban és új virtuális környezetben futott. Másik tiszta gépet, egyéb platformot, Python-verziót vagy CUDA-környezetet nem vizsgáltunk.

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

A projekt gyökeréből futtasd a [telepítési és használati útmutató](INSTALLATION_AND_USAGE.hu.md) 6. fejezetének példáit. A 60704A7 teljes Windows-regressziójában bevált elrendezés minden futáshoz új `env/a7<egyedi>/t` könyvtárat használ. Az evaluator ideiglenes kimenetei maradjanak a védett `.venv` könyvtáron kívül. **A pytest kiürítheti a `--basetemp` célkönyvtárát.** Meglévő adatokat tartalmazó útvonalat soha ne adj meg.

Az önálló szintetikus integrációhoz használd a projekt interpreterét, kikapcsolt pytest-gyorsítótárral.

```powershell
$py = '.\.venv\Scripts\python.exe'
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

A teljes, szűrés nélküli regresszióhoz ugyanebben a munkamenetben kérj új ideiglenes könyvtárat.

```powershell
$base = New-GalaxyTestBase
& $py -B -m pytest -p no:cacheprovider --basetemp $base --tb=short -rs -v
```

A korábbi célzott próbákhoz ugyanígy használj futásonként új alapkönyvtárat. A `tests/test_graph_pipeline.py` a kis szintetikus integrációt futtatja. Az alapértelmezett tesztgyűjtésen kívüli `tests/project_data_validation.py` a helyi HDF5 fájlt és a két kanonikus artifactot csak olvassa és ellenőrzi.

Egy ellenőrzött Windows-rendszeren az önálló teszt körülbelül 145 másodpercig futott. A korábbi teljes regresszió (60704A7) pytest-futásideje körülbelül 61 perc 58 másodperc volt. A 2295 összegyűjtött esetből 2286 sikeres volt, 9 szimbolikuslink-próba jogosultság hiányában kimaradt (`WinError 1314`). Nem volt bukás, hiba vagy a kiválasztásból kizárt eset. A futásidők és a jogosultságoktól függő kihagyások eltérhetnek. A történeti regresszióban 2069 esetből 2063 sikeres volt, 6 kimaradt. A szintetikus tesztekből nem következik a teljes produkciós feldolgozás vagy a történeti tudományos eredmények reprodukálhatósága.

Az alábbi két ellenőrzés a `0130a13fce9efa82c1355c15d39d06dfb03b5bd5` commitra vonatkozik.

- **60705-R1B, legutóbbi teljes regresszió.** A pytest 2295 esetet gyűjtött össze. 2286 sikeres volt, 9 a Windows szimbolikuslink-jogosultsága miatt kimaradt (`WinError 1314`). A bukások, hibák és kizárt esetek száma egyaránt 0 volt. 11 751 figyelmeztetés mellett a kilépési kód 0, a futásidő 4198,91 másodperc volt.
- **60706, független telepítési próba.** Ugyanazon a Windows AMD64 gépen, külön klónban, új virtuális környezetben (CPython 3.13.7, pip 25.2) 80/80 verzió egyezett. A `pip check` és a Quick Start sikerült (6954 tanítható paraméter). A szintetikus CLI-integráció 1 tesztje és a történeti Git-fixture 15 tesztje sikerült. Új P0 vagy P1 probléma nem merült fel.
