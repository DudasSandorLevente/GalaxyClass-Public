# GalaxyClass – Telepítési és használati útmutató

[English](INSTALLATION_AND_USAGE.md) | [Magyar](INSTALLATION_AND_USAGE.hu.md) | [Magyar README](../README.hu.md)

## 1. Az útmutató hatóköre

Kezdd a CPU-s környezet beállításával és az adatkészlet nélkül elvégezhető ellenőrzésekkel a 2–5. fejezetben. A 6. fejezetben szintetikus adatokkal, hálózati kapcsolat nélkül próbálhatod ki a teljes folyamatot. **Ha csak a működést szeretnéd ellenőrizni, itt állj meg.** A 7–18. fejezet külön kutatási munkafolyamatot ismertet az eredeti Galaxy10 DECaLS fájllal, erőforrás-igényes gráfgenerálással, emberi felülvizsgálattal és az elkülönített teszthalmazon végzett kiértékeléssel. A teljes publikus folyamatot valódi adatokon még nem próbáltuk ki.

Klónozás után minden PowerShell-blokkot a munkapéldány gyökeréből futtass. Az egymásra épülő lépésekhez használd ugyanazt a terminálmunkamenetet. Új munkamenetben állítsd be ismét a `$py` változót, a futásazonosítót és a szükséges jóváhagyott hasheket. Egyenként futtasd a parancsokat, minden külső program után azonnal ellenőrizd a `$LASTEXITCODE` értékét, és hiba esetén állj meg. A folytatásra szolgáló példákat csak a megadott feltételek mellett használd. Soha ne futtasd a teljes útmutatót egyetlen szkriptként.

Használj közönséges helyi könyvtárakat Windows-könyvtárcsatolások és szimbolikus linkek nélkül. Az adatfeldolgozás előtt jelölj ki megbízható tárolóhelyet a munkapéldányon és az összes generált könyvtárfán kívül. Munka közben ide mentsd a jóváhagyásokat, a fájlok pontos hashértékeit, a naplókat, a revíziót és a futásazonosítókat. A feljegyzéseket az általuk azonosított fájloktól függetlenül védd a módosítástól. Az SHA-256 értékeket előtag nélkül, 64 kisbetűs hexadecimális karakterrel add meg.

## 2. Ellenőrzött környezet

Az ellenőrzött platform Windows AMD64, szabványos 64 bites CPython 3.13.7-tel, pip 25.2-vel és Gittel. Az előkészítés és a fájlok véglegesítése a Windows zárolási és fájlkezelési sajátosságaira épül. A Linux, a macOS, a CUDA, más architektúrák és más Python-verziók használatát nem ellenőriztük.

| Összetevő | Rögzített verzió |
| --- | --- |
| PyTorch / PyTorch Geometric | 2.15.0+cpu / 2.8.1 |
| NumPy / SciPy / scikit-learn | 2.5.4 / 1.18.1 / 1.9.1 |
| opencv-python / h5py / joblib | 5.0.0.93 / 3.16.0 / 1.6.0 |
| Matplotlib / IPython / ipykernel | 3.11.2 / 9.18.1 / 7.4.0 |
| TensorBoard / psutil / pytest | 2.22.0 / 7.2.2 / 9.2.0 |

## 3. A repository beszerzése

Amint a [GalaxyClass repository](https://github.com/DudasSandorLevente/GalaxyClass-Public) `master` ága elérhető, rövid elérési útvonalú, írható szülőkönyvtárból klónozz egy új könyvtárba. Ellenőrizd, hogy a revízió megfelel-e a használni kívánt kiadásnak.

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

A 60706 próbában a klónozáskor beállított `core.autocrlf=false` megőrizte a követett fájlok bájtpontos egyezését Windows alatt. Az automatikus sorvégváltás a munkapéldány fizikai bájtjait módosíthatja a tárolt Git-blobok megváltoztatása nélkül. A beállítás csak erre a klónra vonatkozik. Más sorvégkezeléssel is működhet a projekt.

Sorrendben kétszer a `false` értéket, egy commitazonosítót és üres állapotlistát kell kapnod. Őrizd meg a teljes Git-történetet a forrás eredetének igazolásához és a korábbi commitok ellenőrzéséhez. A ZIP-archívumokból hiányzik a Git-történet, a sekély klónokból pedig hiányozhatnak szükséges Git-objektumok.

## 4. A Windows CPU-környezet telepítése

Először ellenőrizd, melyik interpretert választja a Python-indító. Szükség esetén mindkét parancsban add meg az ellenőrzött 3.13.7-es interpreter teljes útvonalát. Új munkapéldányt használj, amelyben még nincs `.venv` könyvtár.

```powershell
py -3.13 -I -B -c "import platform,struct,sys; print(sys.executable, platform.python_version(), platform.machine(), struct.calcsize('P')*8)"
```

Csak `3.13.7 AMD64 64` eredmény esetén folytasd.

```powershell
if (Test-Path -LiteralPath .venv) { throw 'Environment already exists' }
py -3.13 -I -B -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
$py = '.\.venv\Scripts\python.exe'
& $py -B -m pip --version
```

Ellenőrizd, hogy ebben a környezetben a pip 25.2 fut. A [közvetlen követelmények](../requirements.txt) felsorolják a függőségeket. Használd a [mind a 80 csomagot rögzítő verziópillanatképet](../requirements-win-amd64-py313-cpu.freeze.txt) és a `https://download.pytorch.org/whl/cpu` index alapján kiválasztott hivatalos PyTorch CPU wheel fájlt. A fájl neve `torch-2.15.0+cpu-cp313-cp313-win_amd64.whl`. Az URL-ben a pluszjel kódolt alakja `%2B`.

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

Futtasd egyben a blokkot. Ha a letöltött fájl SHA-256 értéke eltér, állj meg. A telepítéskor a pip ismét letölti a wheelt, és az URL `#sha256` része alapján ellenőrzi. Ezután ellenőrizzük a pip által rögzített hashértéket és mind a 80 verziót. Őrizd meg a wheel forrását és hashét a környezet adataival együtt. A pillanatkép a verziókat rögzíti, az archívumok hashértékeit nem tartalmazza minden csomaghoz. A helyi freeze kimenetében a torch mellett közvetlen URL szerepelhet.

## 5. Gyors kezdés adatkészlet nélkül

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

A függőségellenőrzésnek hibamentesen kell lefutnia. Ezután a projekt interpreterét, a `2.15.0+cpu None 2.8.1 1.9.1 2.22.0 9.2.0` értékeket, **6954** tanítható paramétert és a parancsok súgóját kell látnod. A modell példányosításához nincs szükség inferenciára.

## 6. Szintetikus integráció a teljes folyamaton

Az [integrációs teszt](../tests/test_public_cli_workflow.py) telepítés után hálózati kapcsolat nélkül fut. Használd a sikeres Windows-regressziónál bevált `env/a7<unique>/t` könyvtárszerkezetet a munkapéldányon belül. Az evaluator ideiglenes fájljai maradjanak a védett `.venv` könyvtáron kívül. **A pytest kiürítheti az ideiglenes alapkönyvtárát.** Minden futtatáshoz új célt jelölj ki.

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

Egy sikeres tesztet kell kapnod. A teszt ideiglenes Git-projektet hoz létre 80 szintetikus RGB-képpel. A tesztkörnyezet belsőleg adja át az előkészítő parancsok argumentumfeldolgozóinak a tesztadatok elvárt azonosítóit. Az adatkészlet ellenőrzését publikus kapcsolóval nem lehet enyhíteni. Négy kizárás után 54 tanító-, 11 validációs és 11 tesztminta marad. A teszt ténylegesen előállít és validál tíz gráfköteget, egy véglegesített epoch után megszakítja a tanítást, majd folytatja a második epoch végéig. Ellenőrzi a TensorBoard-eseményeket, és kiértékeli mind a 11 elkülönített tesztmintát. Ezekből az eredményekből nem vonható le tudományos következtetés a modell teljesítményéről.

Ha a repository teljes, szűrés nélküli regresszióját is futtatni szeretnéd, ugyanabban a munkamenetben használj külön ideiglenes alapkönyvtárat.

```powershell
$base = New-GalaxyTestBase
& $py -B -m pytest -p no:cacheprovider --basetemp $base --tb=short -rs -v
```

Egy ellenőrzött Windows-rendszeren az önálló teszt körülbelül 145 másodpercig futott. A korábbi teljes regresszió (60704A7) pytest-futásideje körülbelül 61 perc 58 másodperc volt. A 2295 összegyűjtött esetből 2286 sikeres volt, 9 szimbolikuslink-próba jogosultság hiányában kimaradt (`WinError 1314`). Nem volt bukás, hiba vagy a kiválasztásból kizárt eset. A futásidők és a jogosultságoktól függő kihagyások eltérhetnek.

Az alábbi két ellenőrzés a `0130a13fce9efa82c1355c15d39d06dfb03b5bd5` commitra vonatkozik.

- **60705-R1B, legutóbbi teljes regresszió.** A pytest 2295 esetet gyűjtött össze. 2286 sikeres volt, 9 a Windows szimbolikuslink-jogosultsága miatt kimaradt (`WinError 1314`). A bukások, hibák és kizárt esetek száma egyaránt 0 volt. 11 751 figyelmeztetés mellett a kilépési kód 0, a futásidő 4198,91 másodperc volt.
- **60706, független telepítési próba.** Ugyanazon a Windows AMD64 gépen, külön klónban, új virtuális környezetben (CPython 3.13.7, pip 25.2) 80/80 verzió egyezett. A `pip check` és a Quick Start sikerült (6954 tanítható paraméter). A szintetikus CLI-integráció 1 tesztje és a történeti Git-fixture 15 tesztje sikerült. Új P0 vagy P1 probléma nem merült fel.

## 7. A Galaxy10 DECaLS beszerzése és ellenőrzése

Az eredeti `Galaxy10_DECals.h5` fájlt külön töltsd le a [Zenodo 10845026-os rekordjából](https://zenodo.org/records/10845026). A repository nem tartalmazza az adatkészletet. Szükség esetén hozd létre a `galaxy` könyvtárat, és helyezd el benne a fájlt a meglévő adatok felülírása nélkül. A `Galaxy10_DECals_NoDuplicated.h5` változat és az egyéb újracsomagolt példányok fájlazonossága eltér az elvárttól. Az átnevezésük nem teszi őket megfelelő bemenetté.

```powershell
$dataset = Get-Item -LiteralPath 'galaxy/Galaxy10_DECals.h5' -ErrorAction Stop
$digest = (Get-FileHash -LiteralPath $dataset.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
$dataset.Length
$digest
if ($dataset.Length -ne 2735267419 -or $digest -ne '19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571') {
    throw 'Unexpected Galaxy10 DECaLS identity'
}
```

Az eredeti fájlt őrizd meg változatlanul. Az alábbi létszámok erre a konkrét fájlra vonatkozó elfogadási feltételek. Teljes publikus produkciós futással még nem igazoltuk őket.

| Populáció | Train | Validation | Test | Összesen |
| --- | ---: | ---: | ---: | ---: |
| Kanonikus | 12415 | 2660 | 2661 | 17736 |
| Quality v1 | 12413 | 2659 | 2661 | 17733 |

## 8. Kanonikus adat-előkészítés

```powershell
& $py -B -m scripts.prepare_canonical_dataset --execute
```

A parancs ellenőrzi a HDF5 bemenetet, előállítja a kanonikus splitindexeket, és kizárólag a train split sorain illeszti a metaadat-előfeldolgozót. A várt kimenet a `cache/splits/dataset_splits.npz` és a `cache/splits/metadata_preprocessing.joblib` fájl. Őrizd meg a `cache/canonical.lock` fájlt. A JSON-kimenetben szereplő létszámokat és SHA-256 értékeket a munkapéldányon kívül rögzítsd.

Az előkészítő parancsok megtagadják a felülírást, és nem folytathatók részállapotból. Meglévő eredmények újrafelhasználása előtt ellenőrizd az eredetüket, a teljes fájlleltárt és a hasheket a megbízható feljegyzések alapján. Ismeretlen vagy megbízhatatlan eredetű joblib fájlt soha ne tölts be. Megszakítás után ideiglenes fájlok vagy hiányos fájlpár maradhat vissza, különösen meglévő könyvtárba történő véglegesítéskor. Továbblépés előtt vizsgáld meg mindkét célfájlt és a `cache/.canonical-*` alatti állományokat.

## 9. Quality szűrés

```powershell
& $py -B -m scripts.prepare_quality_dataset --execute
```

Ehhez a lépéshez az eredeti HDF5 fájl, a kanonikus zárfájl és a kanonikus fájlpár szükséges. A parancs újra előállított artifactokkal veti össze a fájlpárt, majd minden képet megvizsgál. A `constant-rgb-v1` szabály kizárja azokat a képeket, amelyeken minden képpont RGB-hármasa azonos. A három csatorna értéke egymástól eltérhet.

| HDF5-index | Eredeti split | Spliten belüli pozíció | Címke |
| ---: | --- | ---: | ---: |
| 12659 | train | 7634 | 7 |
| 11492 | train | 11863 | 6 |
| 15422 | validation | 1079 | 8 |

Az indexek és a pozíciók számozása nullától indul. A szűrés megőrzi a megmaradó minták splitbesorolását és sorrendjét. Az előfeldolgozó újraillesztése kizárólag a train split megmaradt sorain történik. Ellenőrizd a quality létszámokat a 7. fejezet alapján, és mentsd el a JSON-kimenetben szereplő hasheket. Az új `cache/splits/quality_v1/` könyvtár tartalma a `dataset_splits.npz`, a `metadata_preprocessing.joblib` és a `dataset_manifest.json` fájl. Őrizd meg a kanonikus eredetiket. Megszakítás után vizsgáld meg a `cache/.quality-*` alatti állományokat és a célkönyvtárat.

## 10. A publikus gráfgenerálási terv elkészítése és jóváhagyása

```powershell
git status --short
git rev-parse HEAD
& $py -B -m scripts.prepare_public_quality_plan --execute --output cache/plan.json --reference-id quality-public-001
Get-FileHash -Algorithm SHA256 -LiteralPath cache/plan.json
```

A generálás előtt a Git-munkapéldánynak tisztának kell lennie. A tervező megismétli a képek ellenőrzését, ellenőrzi a bemeneti artifactokat, majd a Git-történet alapján hitelesíti az előállításhoz használt revíziót és a forrásfájlok azonosságát. A `quality-v1-generated-v1` profilhoz új, v2 sémájú tervet készít gráfgenerálás nélkül. A tervezett előállítás azonosítására válassz beszédes, nem üres referenciaazonosítót. Használd a `cache/plan.json` útvonalat vagy egy új `cache/plan-NAME.json` fájlt, és végig maradj ennél az útvonalnál. A `NAME` helyén csak ASCII-betűk, számjegyek, aláhúzásjelek és kötőjelek szerepelhetnek. Megszakítás után vizsgáld meg a `cache/.plan-*` alatti állományokat.

| Opcionális kapcsoló egész értékkel | Alapérték | Megkötés |
| --- | ---: | --- |
| `--batch-size` | 25 | A tárolt kötegenkénti gráfszám pozitív |
| `--neuron-count` | 80 | Legalább 2 |
| `--blur` | 5 | Pozitív páratlan szám |
| `--bottom` | 50 | 0–254 |
| `--top` | 255 | A bottom értékénél nagyobb, legfeljebb 255 |
| `--window-half-size` | 4 | Pozitív |
| `--density-window` | 4 | Pozitív |

**Emberi felülvizsgálat szükséges.** Ellenőrizd a revíziót, a referenciaazonosítót, a HDF5 fájl és az artifactok hashértékeit, a kizárásokat, a splitek ujjlenyomatait, a paramétereket és a várt darabszámokat. Kötegenként 25 gráffal számolva a train splitben 497, a validation splitben 107, a test splitben 107 köteg várható. A terv pontos bájtsorozatát hagyd jóvá, és elkülönítetten őrizd meg az SHA-256 értékét. Paraméterváltozás esetén új terv és új felülvizsgálat szükséges. A munkapéldány maradjon tiszta, a jóváhagyott commiton. A történeti produkciós referencia másik gráfgyorsítótárat azonosít, így nem használható a publikus előállítás jóváhagyására.

## 11. Erőforrás-monitorozás

A projekt gyökeréből, külön PowerShell-terminálban válassz egyszeri lekérdezést, tizenkét mintavételt vagy folyamatos megfigyelést. A `--path` kapcsolóval minden érintett köteten létező könyvtárat adj meg.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m scripts.monitor_resources --once --path .
& $py -B -m scripts.monitor_resources --interval 5 --count 12 --path .
& $py -B -m scripts.monitor_resources --interval 5 --path .
```

Az időközt másodpercben kell megadni. Ebben a terminálban a Ctrl+C csak a monitort állítja le. A monitor rendszerszintű mintákat jelenít meg, automatikusan nem avatkozik be. Az `UNKNOWN` jelzés azt jelenti, hogy az adott mérési érték nem állt rendelkezésre.

| Mutató | Indulási ajánlás | Figyelmeztetés | Kritikus érték |
| --- | --- | --- | --- |
| Elérhető fizikai RAM | ≥ 4 GiB | < 3 GiB | < 2 GiB |
| Windows commit terhelés / commitkorlát | ≤ 80% | > 85% | > 95% |
| Szabad lemezterület | ≥ 8 GiB | < 8 GiB | < 256 MiB |

A Windows commit mutatója a rendszer által vállalt memóriafoglalásokat viszonyítja a rendszerkorláthoz, az elérhető fizikai RAM-tól függetlenül. A táblázat üzemeltetési küszöbértékeket tartalmaz. A produkciós minimumkövetelmények, a csúcsterhelés, a teljes gráfgyorsítótár mérete és a generálás időigénye még nem igazolt.

## 12. A gráfgyorsítótár előállítása és a generálás folytatása

Kizárólag megbízható helyi írót (writer) használj. Induláskor a `cache/graphs_v2_quality_v1_public` könyvtár legyen üres vagy még ne létezzen. Indítás előtt jelölj ki új naplófájlt a külső nyilvántartásban. A példa egyedi fájlt használ a felhasználói saját könyvtárban, feltételezve, hogy az a munkapéldányon kívül található. A teljes generálás során védd és őrizd meg a kimenetet.

```powershell
$Plan = Read-Host 'Approved plan SHA-256 from the external record'
$log = Join-Path $HOME ('writer-' + [guid]::NewGuid().ToString('N') + '.log')
$log
& $py -B -m scripts.build_quality_graph_cache --execute --plan cache/plan.json --plan-sha256 $Plan | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw 'Inspect writer state before continuing' }
```

A hozzáférést a `_runs/writer.lock` kizárólagos zár hangolja össze. A zár feloldása után is őrizd meg a fájlt. A változtathatatlan `_runs/manifest.json` az inicializálást az adott előállításhoz köti. A folyamatosan frissülő `_runs/batches.json` ledger ehhez a manifesthez kapcsolódik, és rögzíti a kötegek azonosító adatait. Minden splithez egy `config.json` és szerializált `batch_*.pt` fájlok tartoznak.

1. A writer minden ledgerfrissítés előtt a `next-ledger-sha256=` jelzéssel közli a véglegesíteni kívánt bájtok hashét. A `ledger-sha256=` az ellenőrzött véglegesítést igazolja vissza. Mindkét sort őrizd meg az eredeti sorrendben, az inicializálást is beleértve.
2. A függőben lévő (pending) ledger azonosítja a még befejezésre váró köteget. A véglegesített (committed) ledger a `batches` mezőben rögzíti a köteget, és törli a `pending` mező értékét. Mindkét állapotváltáshoz külön hashközlés és visszaigazolás tartozik.
3. Az alapértelmezett tervnél követeld meg a nulla kilépési kódot és a `verified 711 batches; ledger-sha256=...` zárósort. A **végleges, ellenőrzött ledgerhash-t** a terv azonosítójával és a naplóval együtt elkülönítetten őrizd meg. Köztes visszaigazolás nem bizonyítja a befejezést.

Megszakításhoz a writer termináljában egyszer nyomd meg a Ctrl+C billentyűkombinációt, és várd meg a kilépést. Őrizd meg a naplót, a zárfájlt és az állományokat. Folytatás előtt egyeztesd a lemezen lévő állapotot az adott átmenethez a writer kimenetéből függetlenül rögzített hashértékkel. Ha a megszakítás a közlés és a visszaigazolás között történt, ellenőrizd, melyik rögzített állapot került ténylegesen lemezre. A helyben számított hash segíthet az ismert értékekkel való összevetésben. Elveszett külső bizalmi hash nem pótolható a helyi ledger utólagos önhitelesítésével.

```powershell
$ResumeLedger = Read-Host 'Externally recorded SHA-256 matching the interrupted ledger'
$log = Join-Path $HOME ('resume-' + [guid]::NewGuid().ToString('N') + '.log')
& $py -B -m scripts.build_quality_graph_cache --execute --plan cache/plan.json --plan-sha256 $Plan --resume $ResumeLedger | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) { throw 'Resume failed' }
```

A folytatás feltétele a befejezett inicializálás, az egyező eredetadatok, az eredeti jóváhagyott terv és a konzisztens, ellenőrzött leltár. A writer ellenőrzi az elfogadott kötegeket, egyezteti a rögzített hash alapján hitelesített függő köteg állapotát, és szükség esetén újragenerálja annak hiányzó bájtjait. Folytatás után ugyanazt a végső ellenőrzést követeld meg. Ha nincs megbízható, egyező feljegyzés, állj meg, és őrizd meg a félkész állapotot.

## 13. A referenciajelölt független ellenőrzése és emberi jóváhagyása

A writer kilépése után ugyanazt a tiszta munkapéldányt, az eredeti adatkészletet, mindkét splitkészletet és a teljes publikus gráfgyorsítótárat használd.

```powershell
$FinalLedger = Read-Host 'Final verified ledger SHA-256 from the trusted writer record'
& $py -B -m scripts.prepare_public_quality_reference --execute --plan cache/plan.json --plan-sha256 $Plan --ledger-sha256 $FinalLedger --output cache/reference-candidate.json
if ($LASTEXITCODE -ne 0) { throw 'Candidate audit failed' }
Get-FileHash -LiteralPath cache/reference-candidate.json -Algorithm SHA256
```

A terv a generálás elvárt menetét írja le. Ebben a protokollban csak a writer lezárt ledgere köti a ténylegesen szerializált kötegeket az előállításhoz. Az ellenőrző eszköz a megbízható kötegek betöltése előtt ellenőrzi az eredetet, a leltárt és a bájtazonosságot, majd a szerkezetet, a sorrendet és a populációt vizsgálja. A `weights_only=False` beállítással végzett deszerializáció kódot futtathat. Ismeretlen előállítótól származó hash nem nyújt biztonsági garanciát. Még a megbízható hash is csak az igazolt kezelés és megőrzés láncán belül bizonyítja a bájtazonosságot. Az ellenőrzés nem számítja újra függetlenül az összes gráfot, és nem igazolja a tudományos helyességet.

Vesd össze az új referenciajelöltet és a JSON-összesítést a jóváhagyott tervvel, a writer megbízható bizonyítékaival és a várt populációkkal. Megszakítás után vizsgáld meg a `cache/.candidate-*` alatti állományokat és a célfájlt. Korábbi jelöltet soha ne írj felül. Kifejezett emberi jóváhagyás után a jóváhagyott fájl hashét **a referenciától és a gráfgyorsítótártól egyaránt** elkülönítve mentsd el. A fájlt változatlanul hagyd az alább használt útvonalon.

## 14. A teljes publikus gráfgyorsítótár validálása

```powershell
$Ref = Read-Host 'Approved reference SHA-256 from the external record'
& $py -B -m scripts.validate_graph_cache --cache-dir cache/graphs_v2_quality_v1_public --quality-dir cache/splits/quality_v1 --references cache/reference-candidate.json --reference-sha256 $Ref
```

A validátort a writertől elkülönítve futtasd. Őrizd meg a jelentést és a kilépési kódot. Csak 0 kilépési kód, `PASS` és `full_cache_accepted=true` együttes teljesülése esetén folytasd. Az elfogadás a megadott publikus profilra vonatkozik. A történeti gráfgyorsítótár és az eredeti fizikai leltár igazolása kívül esik ennek az ellenőrzésnek a hatókörén.

## 15. Helyi tanítási konfiguráció előkészítése

Sikeres validálás után használd a [publikus mintát](../configs/training.public.example.json). Új futásonként egyszer hajtsd végre ezt a lépést, minden további futáshoz új helyi fájlnevet választva. A példa helyi meghajtó útvonalát használja, az elválasztókat perjelre cseréli, és megőrzi a JSON-minta számtípusait. A kizárólag új fájlt létrehozó megnyitás megakadályozza a véletlen felülírást. A `cache` szülőkönyvtár ebben a szakaszban már létezik.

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

Ellenőrizd a kiírt azonosítót, és nézd át a BOM nélküli UTF-8 fájlt. Folytatáskor tartsd meg ugyanazt az azonosítót, az útvonalakat és a konfigurációt. Ellenőrizd, hogy a `data.references` a jóváhagyott referenciajelöltre mutat-e. A konfiguráció hashét és a futásazonosítót a független referenciahash mellett rögzítsd.

- **Modell.** A GalaxyGNN két 64 csatornás gráfkonvolúciót, globális átlagoló összevonást, négy metaadat-jellemzőt és egy 32 egységből álló rejtett réteggel rendelkező osztályozót használ. Minden csomópontnak három jellemzője van. A kimenet tíz osztályt fed le.
- **Numerikus beállítások.** CPU, float32, két műveleten belüli és egy műveletek közötti végrehajtási szál, determinisztikus algoritmusok kötelező hibaadással, a legnagyobb float32 mátrixszorzási pontosság és determinisztikus MKLDNN. A modell, a Python, a NumPy, a Torch, a mintavételező és a generátor véletlenmagja egyaránt 42.
- **Optimalizálás.** A tanítási és validációs minikötegek mérete rendre 16 és 64. A tanítás a tanítóadatokból számított kiegyensúlyozott osztálysúlyokat használja. Az Adam tanulási rátája 0.001, a két bétaérték 0.9 és 0.999, az epszilon 1e-8, a súlycsökkentés nulla. A gradiensnorma felső korlátja 1.0. Nincs tanulásiráta-ütemező.
- **Modellkiválasztás.** A felső határ 100 epoch. A korai leállítás türelmi ideje 20 epoch, a számláló újraindításához 0.001-nél nagyobb javulás szükséges. A legjobb checkpoint kiválasztásakor a pontosan számított validációs makro-F1 maximuma dönt. Egyezés esetén a kisebb súlyozatlan validációs keresztentrópia, további egyezéskor a korábbi epoch élvez elsőbbséget.
- **Integritás és monitorozás.** A `full_batch_hash` értéke maradjon igaz, a TensorBoard üzemmódja pedig `required`. Őrizd meg a forrásrevíziót, a futtatókörnyezetet és a validált bemeneteket. A tanítás kimeneteit az adatkészlet és a gyorsítótár alkönyvtáraitól elkülönítve tárold.

## 16. A tanítás indítása, ellenőrzése és folytatása

Csak új futásazonosítóval és a jóváhagyott külső referenciahash birtokában indítsd el a tanítást. A művelet hosszú ideig terhelheti a CPU-t.

```powershell
& $py -B -m scripts.train_galaxy_gnn start --config $configPath --reference-sha256 $Ref
```

Az állapot ellenőrzéséhez, akár Ctrl+C után is, új munkamenetben állítsd vissza az eredeti értékeket.

```powershell
$configPath = Join-Path $PWD.Path 'cache/training.public.json'
$RunId = (Get-Content -Raw -Encoding UTF8 -LiteralPath $configPath | ConvertFrom-Json).run_id
& $py -B -m scripts.train_galaxy_gnn status --runs-root runs --run-id $RunId
```

Nézd át a `lifecycle` és a `head` mezőt, valamint az esetleges diagnosztikai részleteket. Az állapotlekérdezés pillanatfelvételt ad, amely aktív író mellett már olvasás közben megváltozhat. Megszakítás után várd meg, amíg a folyamat feloldja a zárait. A folytatáshoz elfogadott kezdeti állapot (bootstrap), érvényes, még nem lezárt commitlánc, kompatibilis forrás, futtatókörnyezet, konfiguráció és adatok, valamint megszerezhető írói zár szükséges. A még nem véglegesített epoch munkája nem kerül be a tudományos eredmények közé.

```powershell
& $py -B -m scripts.train_galaxy_gnn resume --config $configPath --reference-sha256 $Ref
```

Ezzel a paranccsal a feltételeknek megfelelő megszakított futást folytathatod. `FAILED` állapot esetén a hiba feltárása után a `--allow-failed` kapcsoló is szükséges. Ez a kapcsoló nem javítja ki az inkonzisztens állapotot. A folytatás tiltott, ha hiányzik a kezdeti checkpoint, a HEAD végállapotot jelez vagy a futás állapota `COMPLETED`. Meglévő futás epochkorlátját soha ne emeld meg. Módosított kísérlethez indíts új futást.

## 17. Monitorozás TensorBoarddal

Egy másik terminálban állítsd be ismét a `$RunId` változót a 16. fejezet szerint. A listából válassz egy tényleges futási kísérlethez tartozó könyvtárat.

```powershell
$attempts = Join-Path $PWD.Path "runs/$RunId/attempts"
Get-ChildItem -LiteralPath $attempts -Directory
$attemptId = Read-Host 'Enter the attempt directory name'
$eventDir = Join-Path $attempts "$attemptId/tensorboard"
if (-not (Test-Path -LiteralPath $eventDir -PathType Container)) { throw 'Missing event directory' }
.\.venv\Scripts\tensorboard.exe --logdir $eventDir --host 127.0.0.1 --port 6006
```

Nyisd meg helyben a `http://127.0.0.1:6006` címet. Ellenőrizd az `epoch/validation/metrics/macro_f1` értékeit az egyes futási kísérletekben. A Ctrl+C leállítja a megjelenítőt. A kötelező eseményíró tanítás közben a böngészőtől függetlenül fut. Ha a diagramok késnek vagy egy futási kísérlet idő előtt véget ér, továbbra is a véglegesített epochrekordok az irányadók.

## 18. Az elkülönített teszthalmaz független kiértékelése

Várd meg a `COMPLETED` állapotot és a konzisztens, végállapotot jelző tanítási HEAD-et. A bizonyítékok összegyűjtése előtt gondoskodj róla, hogy a megbízható futás állományai már ne változzanak. Vesd össze a manifestet, a feloldott konfigurációt, az elfogadott commitok láncát és a validáció alapján kiválasztott checkpointot a tanítás eredeti feljegyzéseivel. Az állapotjelzés önmagában nem igazolja az eredetet. Az igazolt befejezéskor az alábbi fájlok hashértékeit a futási könyvtáron kívül rögzítsd a jóváhagyott referenciahash mellett.

```powershell
$run = Join-Path $PWD.Path "runs/$RunId"
$headFile = Join-Path $run 'state/HEAD.json'
$accepted = Get-Content -Raw -Encoding UTF8 -LiteralPath $headFile | ConvertFrom-Json
$bestFile = Join-Path $run $accepted.best_checkpoint.path
$bestDigest = (Get-FileHash -LiteralPath $bestFile -Algorithm SHA256).Hash.ToLowerInvariant()
if ($bestDigest -ne $accepted.best_checkpoint.sha256) { throw 'Checkpoint mismatch' }
Get-FileHash -LiteralPath (Join-Path $run 'manifest.json'),$headFile,$bestFile -Algorithm SHA256 | Format-List Path,Hash
```

Vesd össze a checkpoint útvonalát és hashét a legjobb epoch auditált adataival. Ez az epoch megelőzheti az utolsót. A tanítási HEAD hashét a `state/HEAD.json` fájl pontos bájtsorozatából kell képezni. A Git HEAD a forráskód egy commitját azonosítja. Kiértékeléskor soha ne próbáld egy ismeretlen eredetű futás helyi hashelésével utólag megteremteni a bizalmi alapot.

**A kimenet elkülönítése kötelező.** Ebben a példában a `data.root` a teljes munkapéldányra kiterjed, ezért még az azon belüli relatív `Evaluations` útvonal is átfed a védett adatterülettel. A munkapéldányon kívül, létező és írható szülőkönyvtár alatt adj meg egy új könyvtárat abszolút útvonallal. A példa feltételezi, hogy a felhasználói saját könyvtár erre alkalmas. Kerüld az útvonalálneveket. A kimeneti gyökér sem szülőként, sem alkönyvtárként nem fedhet át az adatok, a referenciák, a gyorsítótárak, a quality artifactok, a forráskód, a környezet vagy a tanítás könyvtáraival.

```powershell
$Ref = Read-Host 'Approved reference SHA-256'
$Manifest = Read-Host 'Retained training manifest.json SHA-256'
$Head = Read-Host 'Retained training state/HEAD.json SHA-256'
$Best = Read-Host 'Retained best checkpoint SHA-256'
$outputRoot = Join-Path $HOME ('GalaxyClass-evaluations-' + [guid]::NewGuid().ToString('N'))
& $py -B -m scripts.evaluate_galaxy_gnn evaluate --runs-root runs --run-id $RunId --output-root $outputRoot --reference-sha256 $Ref --manifest-sha256 $Manifest --head-sha256 $Head --best-checkpoint-sha256 $Best
```

A független kiértékelő (evaluator) a kiválasztott checkpointot az elkülönített test spliten használja. Az alapértelmezett kötegméret 4, a gyorsítótárban egy köteg fér el. Követeld meg a 0 kilépési kódot, a `PASS` eredményt és a test split teljes lefedettségét (ennél az adatkészletnél 2661 minta várható). A JSON-választ elkülönítve őrizd meg. Vesd össze a véglegesített fájl bájtban mért hosszát és SHA-256 értékét a `report_size_bytes` és `report_sha256` mezővel a `report_path` útvonalon. A jelentés tartalmazza a lefedettséget, a veszteséget, az osztályozási metrikákat, az eredetadatokat, a futtatókörnyezetet és az integritási információkat. A teszteredményeket ne használd hangoláshoz vagy modellkiválasztáshoz.

## 19. A fájlok és könyvtárak elrendezése

| Hely | Tartalom |
| --- | --- |
| `galaxy/` | Eredeti HDF5 bemenet |
| `cache/splits/` és azon belül `quality_v1/` | Kanonikus fájlpár, szűrt fájlpár és quality manifest |
| `cache/` | Terv, referenciajelölt, helyi tanítási konfiguráció és tartós kanonikus zárfájl |
| `cache/graphs_v2_quality_v1_public/` | Splitkonfigurációk, gráfkötegek és a `_runs/` vezérlőfájljai |
| `runs/<run_id>/` | Feloldott `config.json`, `manifest.json`, `state/status.json` és `state/HEAD.json` |
| A futási könyvtáron belül | `checkpoints/`, `commits/`, `records/`, `metrics/` és `attempts/<attempt_id>/tensorboard/` |
| Külső kiértékelési gyökér | `<run_id>/<evaluation_id>.json` |
| Elkülönített, megbízható nyilvántartás | Jóváhagyott hashek, a writer állapotváltásai, a környezet, a felülvizsgálat és a validálás feljegyzései |

A generált adatok, naplók és helyi konfigurációk maradjanak a verziókezelésen kívül. Archiváláskor az elfogadott futás teljes anyagát és függőségeit őrizd meg.

## 20. Hibaelhárítás és biztonságos helyreállítás

| Jelenség | Teendő |
| --- | --- |
| Hibás Python-verzió, wheel-címke, build vagy hash | Állj meg. Ellenőrizd az indító által kiválasztott interpretert, az AMD64 architektúrát, a CPython 3.13-hoz tartozó wheel fájlt és a hivatalos URL-t. Különítsd el a gyanús környezetet. |
| A `pip check` hibát jelez | Vesd össze az ütközéseket a teljes freeze fájllal. Szerializált artifactok használata előtt új helyen hozd létre ismét a környezetet a rögzített verziókkal. |
| Eltérő HDF5-fájlméret vagy hash | Ellenőrizd a rekordot, a fájlnevet és a letöltés teljességét. A gyanús példányt elkülönítve őrizd meg. |
| Meglévő vagy részleges artifactok | Együtt vizsgáld meg az ideiglenes és a végleges célterületet. A megbízható, teljes készleteket hagyd érintetlenül. Ha a konzisztencia nem igazolható, külön, tiszta munkapéldányban kezdd újra a folyamatot. |
| Nem tiszta munkapéldány vagy eltérő revízió | Vizsgáld meg a `git status --short` és a `git diff` kimenetét. Őrizd meg a módosításokat, és használj tiszta munkapéldányt a jóváhagyott revízión. |
| Foglalt írói zár | Azonosítsd a zárat birtokló aktív folyamatot, és várj. A tartós zárfájl jelenléte önmagában nem jelenti, hogy az író fut. Soha ne távolítsd el a hozzáférés kikényszerítéséhez. |
| Elveszett ledgerfeljegyzés vagy sikertelen validálás | Állítsd helyre a független feljegyzéseket, és vizsgáld meg az első sikertelen ellenőrzést. Megbízható bizonyíték híján különítsd el az eredményt, és felülvizsgált terv alapján állíts elő új gráfgyorsítótárat. Elfogadásig tilos a tanítás. |
| A folytatás elutasítva | Ellenőrizd az életciklus állapotát, az utolsó elfogadott commitot, a futtatókörnyezetet, a bemeneteket és a konfigurációt. Őrizd meg az összes korábbi checkpointot. Inkompatibilitás esetén indíts új futást. |
| Az evaluator nem tudja véglegesíteni a jelentést | Ellenőrizd a védett gyökereket, az útvonalálneveket, a szülőkönyvtár jogosultságait és a meglévő jelentéseket. Ellenőrizd a véglegesítés állapotát, mielőtt külön kimeneti könyvtárral újra próbálkozol. |
| Windows `WinError 1314` | Kilenc tesztesetnél hiányzott a szimbolikus linkek létrehozásához szükséges jogosultság. Rögzítsd a kihagyásokat, és a lefedettség érdekében ismételd meg ezeket a próbákat megfelelő jogosultságú környezetben. |
| PyTorch- vagy PyG-figyelmeztetések | Az ellenőrzött futás a `torch.jit.script` és a `typing._eval_type` elavulásával kapcsolatos figyelmeztetéseket adott. Az új figyelmeztetéseket és a tényleges kilépési kódokat külön vizsgáld meg. TensorFlow nélkül a TensorBoard korlátozott funkcionalitást jelezhet. |
| Kevés RAM, magas commitérték vagy kevés lemezterület | Halaszd el az indítást, vagy még az erőforrások kimerülése előtt szakítsd meg a munkát a saját termináljában. Őrizd meg az állapotot, biztosíts ismét elegendő kapacitást, és ellenőrizd a folytatás feltételeit. |

## 21. A reprodukálhatóság korlátai

A 603–604. lépés történeti tudományos alapmodellje (baseline) az eredeti artifactokhoz és azok igazolt eredetéhez kötődik. A publikus `quality-v1-generated-v1` profil új gráfgyorsítótárat hoz létre saját jóváhagyási lánccal. Az egyező darabszámok, véletlenmagok és paraméterek önmagukban nem garantálják a gráfok vagy a metrikák azonosságát.

A szintetikus integráció kis léptékben igazolja a végrehajtást, az állapot helyreállítását és az integritás-ellenőrzéseket. A teljes publikus folyamatban még igazolni kell a valódi adatok előkészítését, a gráfgenerálást, a tanítást és a kiértékelést. Az előfeldolgozót kizárólag a train spliten illeszd, biztosítsd a train és a validation split teljes lefedettségét, és csak validációs eredmények alapján válassz modellt. A tesztadatok bájtszintű integritása a végső kiértékelés előtt is ellenőrizhető. A test split prediktív használata kizárólag a független végső kiértékelésre korlátozódik.

## 22. További dokumentáció és forrásmegjelölés

Lásd a [projekt áttekintését és tudományos hátterét](../README.hu.md), a [harmadik felekre vonatkozó tájékoztatást és a kötelező forrásmegjelöléseket](../THIRD_PARTY_NOTICES.md), valamint a [szoftver licencét](../LICENSE). A [környezeti feljegyzések](ENVIRONMENT_SETUP.md) korábbi beállítási munkákat ismertetnek. Az ellenőrzött publikus telepítéshez kövesd ennek az útmutatónak a 4. fejezetét.

Az adatkészlet hivatkozásában szerepeljen **W. Henry Leung és Jo Bovy (2024), Galaxy10 DECaLS, v1, Zenodo**, [DOI 10.5281/zenodo.10845026](https://doi.org/10.5281/zenodo.10845026). Lásd még az [astroNN adatkészlet-dokumentációját](https://astronn.readthedocs.io/en/latest/galaxy10.html). Az adatkészlet licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Őrizd meg a közleményeket, tüntesd fel az alkotókat és a forrást, hivatkozz a licencre, és jelezd a változtatásokat. Megosztás előtt vizsgáld át a származtatott artifactokat.

Az érintett égboltfelmérési képekkel együtt jelenítsd meg a [Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/) forrásmegjelölést. Tudományos publikációkban közöld a felmérés teljes, aktuális köszönetnyilvánítását. Ismerd el a Galaxy Zoo önkénteseinek munkáját, és hivatkozz a harmadik felekre vonatkozó tájékoztatóban felsorolt releváns Galaxy Zoo 2 és Galaxy Zoo DECaLS tanulmányokra.
