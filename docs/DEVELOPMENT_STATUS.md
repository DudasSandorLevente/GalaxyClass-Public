# GalaxyClass – Development status

## Átadási állapot

Forrás: GalaxyClass_devflow.pdf, 243 oldal, 514–580. lépés. A korábbi fejlesztési szakaszok a felhasználó szerint lezárultak. Az utolsó lezárt lépés 587. A következő számozott lépés 588, külön egyeztetést követően. Az átállás nem fogyaszt fejlesztési lépésszámot.

## Komponensek és dokumentált eredmények

- 514: Visualization.ipynb: tisztított Neural Gas gráf, lokális sűrűség és élerősség vizualizációja.
- 515–539: PyTorch/PyG környezet, gráfkonverzió, élerősség, GCN, global mean pooling, metaadatok és MLP; GalaxyGNN integráció, címkék és több gráf batch-kezelése. A 3 osztályos kezdeti tesztérték nem végleges; a későbbi modell 10 kimenetet használ. A forward pass nem bizonyít betanított osztályozási teljesítményt.
- 540–549: GalaxyGraphBuilder, automatikus gráfépítés, rétegzett split, metaadat-előfeldolgozás, normalizált metaadatok átadása. A négy mező sorrendje: ascension, declination, scale, redshift. SimpleImputer(strategy="median"), majd StandardScaler; mindkettő fit kizárólag train adatokon. A redshift mezőben 92 NaN szerepelt. A build_galaxy_dataset aktuális dokumentált interfésze (images, labels, metadata, **graph_params).
- 550–564: indexalapú DataHandler.selectByIndices(), iterate_batches(), build_and_cache_dataset(), create_cache_fingerprint(), load_cached_dataset(). Batchenkénti .pt fájlok, konfigurációellenőrzés és folytatható generálás. A 10 gráfos benchmark 4+4+2 felosztású; azonos konfiguráció kihagyja a meglévő batch-eket, eltérőt elutasít. A fingerprint SHA-256, érzékeny az indexsorrendre, batchméretre és gráfparaméterekre. Csak megbízható saját cache tölthető be pickle-alapú módszerrel.
- 565–578: CachedGalaxyDataset, lazy loading, cache-számlálók, LRU és BatchAwareSampler. A sampler seed+epoch alapján keveri a cache-batch-eket és az azokon belüli indexeket; minden index egyszer szerepel. A set_epoch() explicit hívandó; sampler mellett shuffle=True nem használható. PyG DataLoader és GalaxyGNN integráció tesztelve. A teljes train méretű szimulációban 12308 helyett 125 fájlbetöltés, de ez nem teljes adathalmazon mért I/O. A 10 gráfos integrációs tesztben random 5, batch-aware 3 betöltés; futásidőből még nem vonható le megbízható következtetés. A modell tanulására gyakorolt hatás nyitott.
- 579–580: split mentése és veszteségmentes visszatöltése, lásd alább.

## Az 580. lépés ellenőrzött állapota (PDF 234–243. oldal)

`Cache/splits/dataset_splits.npz` (258.18 KB a dokumentált futásban):

| Kulcs | Alak |
|---|---|
| train_indices | (12415,) |
| val_indices | (2660,) |
| test_indices | (2661,) |
| train_metadata | (12415, 4) |
| val_metadata | (2660, 4) |
| test_metadata | (2661, 4) |

Összesen 17736 galaxis. A 580. lépés felhasználó által visszaküldött eredménye:

```text
Index equality test passed!
Metadata equality test passed!
Data type test passed!
Split overlap test passed!
Dataset coverage test passed!
Metadata validity test passed!

=== SUMMARY ===
Train: 12415
Validation: 2660
Test: 2661
Total: 17736

All checks passed!
```

A mentés np.savez_compressed, a visszatöltés np.load(..., allow_pickle=False); meglévő split fájl véletlen felülírása tiltott. A teszt ugyanabban a notebook-munkamenetben történt. Az eredeti HDF5 azonosságának ellenőrzése még nincs megvalósítva.

## Befejezett 581. lépés – A metaadat-előfeldolgozók mentése

- A `Visualization.ipynb` utolsó cellája a `Cache/splits/metadata_preprocessing.joblib` fájlba menti az illesztett `metadata_imputer` és `metadata_scaler` objektumot, a mezősorrendet (`ascension`, `declination`, `scale`, `redshift`) és a scikit-learn verzióját (1.9.1).
- A medián `SimpleImputer` az eredeti HDF5-ből a mentett `train_indices` alapján kiválasztott 12 415 nyers train sorra, a `StandardScaler` az imputált train sorokra illeszkedik. A validation és test adatokon csak transzformáció fut.
- A meglévő mentést külön Python-folyamatban validáltuk. Az illesztett objektumok, a mezősorrend és a verzió ellenőrzése után a train, validation és test `float32` metaadatai elemenként pontosan egyeztek a mentett splittel. A maximális abszolút eltérés mindhárom esetben 0,0.
- A cella idempotens. Meglévő célfájlt visszatölt és ellenőriz, hiányzó célfájlnál az egyezés ellenőrzése után ment. Az elkülönített célfájllal végzett mentés és visszatöltés külön Python-folyamatokban sikerült, mindhárom halmaz pontos egyezésével. A tesztfájlt eltávolítottuk, és az eredeti mentés SHA-256 hashértéke változatlan maradt.

## Befejezett 582. lépés – Önálló visszatöltési validáció

A `Visualization.ipynb` 59. cellája (`step582-split`) önállóan tölti vissza a mentett splitet és az illesztett előfeldolgozókat. Az ellenőrzés a korábbi cellák állapota nélkül fut. A felhasználó által bemutatott notebookfuttatás mentett kimenete (`In[1]`) a projekt `.venv` interpreterét, a Python 3.13.7 és a scikit-learn 1.9.1 verzióját, valamint a sikeres validációt igazolja.

| Halmaz | Alak | Adattípus | Egyezés |
|---|---|---|---|
| Train | `(12415, 4)` | `float32` | Elemenként pontos |
| Validation | `(2660, 4)` | `float32` | Elemenként pontos |
| Test | `(2661, 4)` | `float32` | Elemenként pontos |

A cella a helyi HDF5 nyers metaadatait a mentett indexek eredeti sorrendjében transzformálja. Az illesztett objektumokon csak `transform()` fut. Újraillesztés és artefaktum-újragenerálás nem történt. Mindkét split-artefaktum dokumentált SHA-256 értéke változatlan maradt. Az eredeti HDF5 teljes bájtszintű azonossága továbbra is nyitott kérdés.

## Befejezett 583. lépés – Elkülönített kis mintás gráfcache-ek

A `Visualization.ipynb` önálló 60. cellája (`step583-graph-cache`) a mentett splitből három elkülönített ideiglenes gráfcache-t épít. Az előzetes próba külön Python-folyamatban sikerült. A felhasználó beszámolója szerint a notebookpróba friss kernelben futott és sikerrel zárult. A mentett `In[1]` kimenet a sikeres eredményt és a projekt `.venv` interpreterét rögzíti. A friss kernelre vonatkozó információ forrása a felhasználó beszámolója.

A futtatási környezet Python 3.13.7, NumPy 2.5.4, h5py 3.16.0, OpenCV 5.0.0, PyTorch 2.15.0+cpu és PyG 2.8.1. Az 583. lépés validációs konfigurációja `neuron_count=80`, `blur=5`, `bottom=50`, `top=255`, `window_half_size=4`, `density_window=4`, `batch_size=2`. A teljes gráfgenerálás konfigurációja külön egyeztetendő.

| Halmaz | Indexek mentett sorrendben | Batch-eloszlás |
|---|---|---|
| Train | 4819, 3738, 66 | 2 + 1 |
| Validation | 703, 6627, 417 | 2 + 1 |
| Test | 2272, 10392, 15537 | 2 + 1 |

Mind a kilenc gráf visszatöltése és szerkezeti validációja sikerült. A kiválasztott képek és címkék egyeztek a közvetlen HDF5-beolvasással, a visszatöltött gráfok címkéi és metaadatai a mentett indexsorrendhez tartozó értékekkel egyeztek. Az azonos konfigurációjú újrafuttatás kihagyta a kész batch-eket. Mind a hat negatív teszt sikerült: halmazonként az eltérő batchméretet és a másik halmaz bemenetét elutasította a cache-építő. Az ideiglenes cache-ek törlődtek. A cella futás közben a tíz meglévő cache-fájl listájának, méretének, módosítási idejének és SHA-256 értékének változatlanságát ellenőrizte. A lezáráskor a tíz fájl listája és mérete egyezett a korábbi leltárral, a két split-artefaktum SHA-256 értéke pedig a dokumentált értékekkel. Mind a tíz fájlhoz külön korábbi hash- és időbélyeg-referencia nem áll rendelkezésre, így teljes történeti bájtszintű azonosságuk utólag függetlenül nem igazolható.

A felhasználó által közölt két nem blokkoló figyelmeztetés a mentett notebookkimenetben is szerepel: `TqdmWarning: IProgress not found.` és `FutureWarning: torch.jit.script is deprecated.`

Az 583. lépésben használt fingerprint még nem ellenőrizte a bemeneti HDF5 képtartalmának azonosságát. Az eredeti HDF5 teljes bájtszintű azonossága, a teljes gráfgenerálás futásideje és tárhelyigénye továbbra sincs igazolva. A teljes adathalmaz külön validációt igényel.

## Befejezett 584. lépés – Forrásellenőrzött V2 gráfcache

Az egyetlen támogatott formátum a V2, örökölt kompatibilitási réteg nélkül. A `DataHandler` ugyanabból a nyitott fájlfolyamból olvassa a HDF5 adatokat és számolja a teljes fájl SHA-256 értékét, igény szerint, 1 MiB-os blokkokban. A számítás a teljes fájlt beolvassa, HDF5-kitömörítés nélkül. Az eredmény a változatlanul megnyitott forráshoz újrahasználható. Az észlelhető fájlcsere vagy módosítás hibát eredményez. A feldolgozás feltétele a változatlan HDF5-forrás.

```python
DataHandler.get_source_sha256(self)
DataHandler.check_source_unchanged(self)
create_cache_fingerprint(indices, metadata, batch_size, graph_params, *, source_sha256)
build_and_cache_dataset(data_handler, indices, metadata, cache_dir, batch_size=100, **graph_params)
load_cached_dataset(cache_dir, *, expected_fingerprint)
CachedGalaxyDataset(cache_dir, max_cached_batches=1, *, expected_fingerprint)
```

A `config.json` mezői `format_version` (egész 2), `source_sha256`, `fingerprint`, `batch_size`, `graph_params` és `galaxy_count`. A fingerprint az effektív gráfparamétereket, valamint az `int64` indexek és `float32` metaadatok alakját és sorrendjét is figyelembe veszi. Az építés ugyanazokat az effektív paramétereket használja. A hívó a kívánt HDF5-forrásból és bemenetekből számítsa ki az elvárt fingerprintet. A `GraphCache.py` közös konfiguráció- és batch-validációt biztosít. Az építő kompatibilis részleges cache-t folytathat. A teljes és lazy betöltő minden szükséges batch meglétét megköveteli, az elemszámot a batch megnyitásakor ellenőrzi. A lazy betöltés, LRU, számlálók és batch-aware mintavételezés szerződése megmaradt.

| Pytest-futtatás | Sikeres | Sikertelen | Kihagyott |
|---|---:|---:|---:|
| Kiinduló tesztcsomag elkülönített temp-könyvtárral | 342 | 0 | 0 |
| Célzott V2 regressziók | 27 | 0 | 0 |
| Végleges teljes csomag | 369 | 0 | 0 |

Az alapértelmezett pytest temp-könyvtár sandbox-hozzáférési problémája elkülönített `--basetemp` útvonallal megoldódott. A PyTorch `torch.jit.script` deprecációs figyelmeztetése nem blokkolta a futást. A számlált tesztben az első `DataHandler` több batch és két split során egy teljes hash-elést végzett, az új példány még egyet, összesen kettőt.

A tíz meglévő cache-fájl listája, mérete, módosítási ideje és SHA-256 értéke egyezett a kiinduló leltárral. A két split-artefaktum dokumentált SHA-256 értéke változatlan. A projekt-HDF5 rendelkezésre álló fájlazonossági, méret- és időadatai egyeztek. A teljes projekt-HDF5 hashét nem számítottuk ki.

A `Visualization.ipynb` 60 cellája változatlan maradt. A 42. és 44. cella régi cache-célokat használ. A 43. és 60. cellában régi fingerprint-hívás maradt, a 45–50., 53–55. és 60. cellában pedig elvárt fingerprint nélküli betöltés. A történeti notebook teljes futtathatósága az új API-val nincs igazolva. A notebook átszervezése az 586. lépés feladata.

Az automatizált regressziók elsődleges helye a `tests/`. Az 584. lezárásakor az 585. még nem indult el.

## Befejezett 585. lépés – Datasetlogika és automatizált tesztek

| API | Visszatérési érték és szerződés |
|---|---|
| `create_stratified_split_indices(labels, *, random_state=160)` | Három egydimenziós `int64` tömb train, validation, test sorrendben. Két rétegzett sklearn-hívás a címkék alapján, először `test_size=0.30`, majd a maradékon `test_size=0.50`, azonos random state-tel. A névleges arány 70/15/15, a visszaadott indexsorrend megmarad. |
| `load_dataset_splits(path, *, dataset_size=None)` | Az NPZ hat `train/val/test` index- és metaadattömbje szótárban, az eredeti sorrenddel és dtype-pal. Betöltés `allow_pickle=False` beállítással. Ismert adathalmazméretnél teljes és diszjunkt lefedettséget is ellenőriz. |
| `save_dataset_splits(path, splits, *, dataset_size=None)` | Ellenőrzött, tömörített NPZ-mentés, visszatérési értéke `None`. |
| `fit_metadata_preprocessing(train_metadata)` | Az illesztett `imputer`, `scaler`, `feature_names` és `sklearn_version` mezők szótára. A hívó választja ki a train sorokat. A medián imputer a `float32`-re alakított train adatokra, a scaler az imputált train adatokra illeszkedik. |
| `transform_metadata(raw_metadata, preprocessing)` | Véges, négyoszlopos `float32` tömb a bemeneti sorok sorrendjében, imputálás, majd standardizálás után. |
| `load_metadata_preprocessing(path)` | A négy joblib mező ellenőrzött szótára. Ellenőrzi a típusokat, illesztett állapotot, mezősorrendet és scikit-learn-verziót. Csak megbízható joblib artefaktum használható. |
| `save_metadata_preprocessing(path, preprocessing)` | Ellenőrzött joblib-mentés a meglévő négy mezővel, visszatérési értéke `None`. |
| `DataHandler.get_labels()`, `DataHandler.get_raw_metadata()` | Önálló címketömb eredeti dtype-pal, illetve önálló `float32` metaadattömb. Egyik sem olvas képet. A mezősorrend `ascension`, `declination`, `scale`, `redshift`. |

A meglévő kétutas split és a V2 cache-szerződés változatlan. A transzformáció és a betöltés nem illeszt újra. Az NPZ és a joblib formátuma megmaradt. Az explicit mentések a cél mellett készített ideiglenes fájlt teszik közzé, és a közzétételkor is védik a közben létrejött célfájlt. A Windows átnevezéses útvonala és a hiba utáni takarítás tesztelt. A nem Windowsos hardlinkes útvonal futtatásos validációja nyitott.

| Pytest-futtatás | Sikeres | Sikertelen | Kihagyott |
|---|---:|---:|---:|
| Kiinduló alapcsomag | 369 | 0 | 0 |
| Célzott tesztek | 92 | 0 | 0 |
| Kis szintetikus integráció | 1 | 0 | 0 |
| Végleges alapcsomag | 417 | 0 | 0 |
| Külön kanonikus artefaktum-validáció | 1 | 0 | 0 |

Az alapcsomag 48 új esetet tartalmaz. A célzott és integrációs futtatások az alapcsomaggal átfednek. A számok a ténylegesen begyűjtött pytest esetekre vonatkoznak. A két elfedett, azonos nevű Neural Gas tesztdefiníció rendezése külön technikai adósság. A teljes futás egy PyTorch és 24 PyG deprecációs figyelmeztetést jelzett. [Tesztfuttatási parancsok](ENVIRONMENT_SETUP.md#pytest-futtatások)

A szintetikus integráció HDF5-ből indult, sorrendtartó kiválasztást, train-alapú előfeldolgozást, tényleges gráfépítést és V2 cache-t használt. A teljes és lazy visszatöltés tartalmilag egyezett. A batch-aware mintavétel és a PyG DataLoader megőrizte a címkék és metaadatok párosítását. A GNN `eval()` és `torch.no_grad()` alatt véges `(1, 10)` és `(B, 10)` kimenetet adott.

A külön kanonikus ellenőrzés a joblib betöltése előtt ellenőrizte mindkét artefaktum hashét, majd a diszjunkt, teljes 17 736 elemű indexlefedettséget és a train 12 415, validation 2 660, test 2 661 sort igazolta. A helyi HDF5 nyers metaadataiból transzformált mindhárom `float32` tömb elemenként egyezett a mentett értékekkel. Újraillesztés, képadat-beolvasás, artefaktumírás és projektadatból való gráfépítés nem történt.

A notebook mind a 60 történeti cellája változatlan. Az egyedi split-, előfeldolgozási és mentési logika a `Source/` modulokba, a szükséges általános validáció a tesztekbe került. A történeti cache-cellák V2 API-inkompatibilitása továbbra is fennáll. Az 586. lépés a vizualizációs és használati funkciók megőrzésével szervezi át a notebookot, és még nem indult el.

## Befejezett 586. lépés – Vizualizációs notebook

A `Visualization.ipynb` 60 történeti celláját 11 cella váltotta fel. A történeti változat a `1182cf1` commitból érhető el. Az aktuális notebook használati bemutató, az automatizált regressziók elsődleges helye a `tests/`.

Az öt blokk a konfigurációt, a mentett adatok betöltését, a képi és gráfvizualizációt, az opcionális V2 cache-t és a modell-forwardot mutatja be. A notebook a meglévő Source API-kat használja. A két kanonikus artefaktumot a dokumentált SHA-256 ellenőrzése után csak olvasásra tölti be. A mentett train split közös pozíciói párosítják a HDF5-indexeket és az előfeldolgozott metaadatsorokat. Az összesítés 17 736 galaxist mutat, ebből 12 415 train, 2 660 validation és 2 661 test. A mezősorrend ascension, declination, scale, redshift.

A központi konfiguráció 160-as seedet, öt képet, egy reprezentatív gráfot és két opcionális cache-mintát használ. A bemutató gráfparaméterei: 80 neuron, blur 3, alsó és felső küszöb 50 és 255, 4-es mintavételi, sűrűségi és élerősségi ablak. Az alapértelmezett Run All három ábrát jelenít meg: az RGB-képrácsot, a négy képfeldolgozási állapotot és a tisztítás előtti és utáni gráfot. A lokális sűrűség és a kapcsolaterősség külön színskálát kap. A GNN nem használja a vizualizált kapcsolaterősséget élattribútumként. A 64 rejtett csatornás, tanítatlan modell tíz kimenete az adatfolyamot szemlélteti. A minták és a modell inicializálása reprodukálható, a Neural Gas gráfja sztochasztikus.

Az `ENABLE_V2_CACHE_DEMO` alapértelmezetten kikapcsolt. Bekapcsoláskor a teljes HDF5-öt be kell olvasni a forráshashhez. A V2 építő és a lazy betöltő saját ideiglenes könyvtárat használ. A dataset, a sampler és a DataLoader e könyvtár élettartamán belül adja át a memóriabeli batch-et. A HDF5 és az ideiglenes könyvtár kezelését context managerek végzik, a megjelenített ábrák bezárulnak. A projektadatos opcionális futtatás az 588. lépés része.

### Felhasználói vizuális validáció

A felhasználó négy sikeres VS Code Run All futást végzett a projekt `.venv` Python 3.13.7 kernelével. Az első három előtt kernelt indított újra, a negyediket a harmadikkal azonos kernelben futtatta és azt mentette. Mind a négy futásban megjelent a három ábra, az opcionális cache kikapcsolva maradt, a forward véges `(1, 10)` logitsot adott. A képrács mintái osztály és HDF5-index szerint: 6 / 10578, 0 / 477, 7 / 12925, 3 / 5704, 1 / 1377.

| Futtatás | Kezdeti csúcsok | Tisztított csúcsok | Eltávolított izolált csúcsok |
| --- | ---: | ---: | ---: |
| 1. | 80 | 79 | 1 |
| 2. | 80 | 72 | 8 |
| 3. | 80 | 80 | 0 |
| 4. | 80 | 78 | 2 |

Az első három futásban a felhasználó `TqdmWarning: IProgress not found` és `torch.jit.script` elavulási figyelmeztetést jelzett. Ezek a negyedik futásban nem ismétlődtek meg. A lezáráskor a notebook forrása egyezett az előzetesen validált változattal. A mentett `In[7]`–`In[12]` kimenetek három PNG-t, a 80 → 78 csúcsszámot, a split-összesítést, a kikapcsolt V2 állapotot és a sikeres forwardot tartalmazzák.

### Technikai validáció és integritás

Az előzetes technikai validációban friss kernelből, majd ugyanabban a kernelben ismételve mind a hat kódcella lefutott. Mindkét futás három PNG-t adott. A koordináta-ellenőrzés igazolta az oszlop szerinti x-et, a sor szerinti y-t, a bal felső origót és a képhatáron belüli élszakaszokat. A forward a vizualizációhoz elkészült gráfot használta. Külön hívásőrös futásban nulla teljes HDF5-forráshash-hívás, egy DataHandler-megnyitás és egy Neural Gas gráfépítés történt. A HDF5-kezelő és a fájlstream bezárult, nyitott Matplotlib-ábra nem maradt. A V2 ág statikus ellenőrzése sikerült, a tényleges notebookfutásokban kikapcsolva maradt.

A korábbi regresszió eredménye 417 sikeres, 0 sikertelen és 0 kihagyott teszt. A 25 figyelmeztetésből egy a `torch.jit.script`, 24 a PyG `typing._eval_type` használatának elavulására vonatkozott. A technikai kernelfuttatásban az IProgress- és a Torch-figyelmeztetés mellett a kernelindító titkosítatlan helyi TCP-kommunikációt jelzett. A lezárás statikus és kimeneti ellenőrzésekre épült.

A lezáráskor a tíz cache-fájl listája, mérete, módosítási ideje és SHA-256 értéke egyezett az implementáció előtti leltárral. A két kanonikus artefaktum hashértéke a dokumentált értékekkel is egyezett. A helyi HDF5 mérete (2 735 267 419 bájt), fájlazonosítója és rögzített időadatai egyeztek. Ez fájltulajdonság-ellenőrzés, a teljes HDF5 hashének kiszámítása és az eredeti forrással való történeti azonosság igazolása nyitott. A validáció ideiglenes állományai nem maradtak hátra.

## Befejezett 587. lépés – Történeti gráfcache-ek eltávolítása

A törlés előtti tízfájlos leltár egyezett az elfogadott audittal. A nyolc kijelölt, Git által ignorált állomány szabályos fájl volt, egyetlen hardlinkkel. A követett projektfájlokban aktív futásidejű vagy tesztfüggőséget nem találtunk. A `benchmark_v2` konfigurációból hiányzott a V2 szerződéshez szükséges `format_version=2` és `source_sha256`. A `benchmark_batches` könyvtárhoz nem tartozott konfiguráció.

| Eltávolított útvonal | Méret bájtban |
| --- | ---: |
| `Cache/benchmark_graphs.pt` | 44297 |
| `Cache/benchmark_batches/batch_00000.pt` | 16587 |
| `Cache/benchmark_batches/batch_00001.pt` | 19595 |
| `Cache/benchmark_batches/batch_00002.pt` | 10693 |
| `Cache/benchmark_v2/config.json` | 323 |
| `Cache/benchmark_v2/batch_00000.pt` | 16971 |
| `Cache/benchmark_v2/batch_00001.pt` | 19019 |
| `Cache/benchmark_v2/batch_00002.pt` | 10949 |
| **Összesen** | **138434** |

Mindkét benchmarkkönyvtárat az üresség ellenőrzése után távolítottuk el. A fájlszám 10-ről 2-re csökkent (80%), a logikai állományméret 403569-ről 265135 bájtra (kb. 34,3%). Az eltávolított 138434 bájt a fájlméretek összege. Fizikai lemezterület-nyereséget nem mértünk. A korábban közölt 138464 bájtos összeg a `benchmark_v2/batch_00001.pt` fájl tévesen megadott 19049 bájtos méretéből adódott. A tényleges 19019 bájtos fájl egyezett az integritási leltárral.

A törlés utáni regresszióban 417 teszt sikeres volt, sikertelen vagy kihagyott teszt nélkül. A 25 figyelmeztetésből egy a `torch.jit.script`, 24 a PyG `typing._eval_type` használatának elavulását jelezte. A külön kanonikus validáció egy tesztje figyelmeztetés nélkül sikerült. A diszjunkt split lefedi mind a 17736 galaxist (12415 train, 2660 validation, 2661 test). A preprocesszorok visszatölthetők, a mezősorrend ascension, declination, scale, redshift. Mindhárom véges `float32` metaadatmátrix elemenként pontosan egyezett a mentett értékekkel.

A törlés és a tesztek után, majd a lezáráskor is egyezett a `Cache/splits/dataset_splits.npz` és a `Cache/splits/metadata_preprocessing.joblib` mérete, módosítási ideje, fájlazonosítója és SHA-256 értéke a törlés előtti leltárral. Kizárólag ez a két fájl maradt a `Cache/` alatt. A 11 cellás `Visualization.ipynb` munkakönyvtári SHA-256 értéke változatlan. A HDF5 mérete, fájl- és kötetazonosítója, időadatai és attribútuma egyezett. Ez fájltulajdonság-ellenőrzés. A teljes HDF5-hash kiszámítása az 588. lépéshez tartozik. A Source modulok, tesztfájlok és a Python-környezet változatlanok maradtak. Az ideiglenes tesztkönyvtárak eltűntek, új perzisztens cache nem jött létre. A dokumentációs lezáráskor az állapotot ellenőriztük, a teszteket nem ismételtük meg.

Az eltávolított cache-ek a `master` történetében nem szerepelnek, a GitHub `master` ágból nem állíthatók vissza. A törlés előtti audit helyi Codex munkameneti referenciában azonosította a hét `.pt` bájtazonos objektumát és a konfiguráció egy eltérő változatát. A helyi referenciák nem igazolnak külső biztonsági mentést. A teljes történeti cache bájtszintű visszaállíthatósága és a sztochasztikus Neural Gas eredményeinek pontos újraelőállítása nem garantált.

## Git-rendezés és célzott validációk

A lokális Git-rendezés lezárult. Mind a nyolc tervezett commitcsoport elkészült. A funkcionális lépésszámozás változatlan.

| Csoport | Commit | Rögzített változás és elvégzett ellenőrzés |
|---|---|---|
| A | `46abd18` | A `/Cache/` ignore szabály mind a tíz helyi cache-fájlra érvényesült. A két kritikus mentés változatlanságát SHA-256 ellenőrzés igazolta. |
| B | `ed55396` | PyG-konverter, GalaxyGNN és a 9–26. notebookcella. Szintaktikai és kis mintás gráfkonverziós, illetve egygráfos és batch-es forward ellenőrzés. |
| C | `b128d4c` | Gráf- és datasetépítés, valamint a 27–36. cella. Az indexből tesztelt gráfépítővel egy- és kétgráfos ellenőrzés, a 30. és 33. cellával szintetikus rétegzett felosztás és train-alapú illesztés. |
| D | `5e98bf3` | Indexalapú kiválasztás, folytatható batch-cache és a 37–45. cella. Elkülönített tesztben 2+1 batch, pontos visszatöltés, megszakítás utáni folytatás és négy konfigurációeltérés felismerése. |
| E | `5f024eb` | Lazy dataset, LRU, batch-aware sampler és a 46–55. cella. A 3+3+1 gráfos tesztben igazolt kiszorítás, számlálók, reprodukálható indexsorrend és PyG DataLoader-integráció. |
| F | `4599185` | Az 579–580. lépés 56–57. cellája. A helyi NPZ csak olvasási ellenőrzése igazolta a hat tömböt, az egyedi és diszjunkt indexeket, a teljes lefedettséget és a véges `float32` metaadatokat. Mindkét kritikus artefaktum hashértéke egyezett. |
| G | `bff79e7` | Align project guidance with repository state. A négy projektdokumentum összehangolása a követett implementációval és a validációkkal. |
| H | `6795345` | Record remaining notebook visualization and execution results. A Playground új gráfvizualizációs cellája és az 581. cella mentett futási eredménye. |

A táblázat az elvégzett célzott ellenőrzéseket rögzíti. A notebook mentett futási eredményei az adott történeti forrásverzióhoz tartoznak. A teljes történeti notebook elejétől végéig történő futtathatósága nincs igazolva. A helyi mentések méretét, hashértékét és függőségeit a [projektkontextus](PROJECT_CONTEXT.md#helyi-adatok-és-mentések) rögzíti. A végső audit időpontjában külső biztonsági másolat megléte még nem volt igazolva.

### A végső lokális Git-audit eredménye

- Az audit idején a `master` ág `HEAD` azonosítója `PRIVATE_HISTORY_REVISION` volt. A munkakönyvtár tiszta volt, a staging terület üres.
- A `git fsck --full` 0-s kilépési kóddal futott le, repository-integritási hiba nélkül. Hat dangling tree és egy dangling blob szerepelt a kimenetben.
- Mind a tíz `Source/` Python-modul verziókövetett, egyezett a `HEAD` tartalmával és átment az írásmentes AST szintaktikai ellenőrzésen.
- A `Playground.ipynb` 20, a `Visualization.ipynb` 58 cellát tartalmazott. Mindkét fájl JSON-ja érvényes volt. Az audit a Git-előzményekből ellenőrizte a korábbi cellák, kimenetek és futási számlálók megőrzését.
- Mind a tíz eredeti cache-fájl megmaradt, és a `/Cache/` szabály mindegyikre érvényes. A `dataset_splits.npz` (264 381 bájt) és a `metadata_preprocessing.joblib` (754 bájt) mérete és [SHA-256 hashértéke](PROJECT_CONTEXT.md#helyi-adatok-és-mentések) változatlan volt.
- A kért lokális integritási ellenőrzések mind sikerültek.

### Fennmaradó nyitott kérdések

- Az eredeti HDF5 állomány azonossága továbbra sincs igazolva.
- A teljes történeti notebook elejétől végéig történő futtathatósága továbbra sincs igazolva.

### Külső biztonsági mentés – 2026-11-26

**Lezárt kérdés.** A felhasználó manuálisan feltöltötte a két kritikus split-artefaktumot a Google Drive `PRIVATE_BACKUP/splits/` könyvtárába, majd külön ideiglenes helyi könyvtárba visszatöltötte őket. A visszatöltött fájlok méretét és SHA-256 hashértékét PowerShellben ellenőrizte, és átadta az eredményeket. Mindkét fájl mérete és hashértéke pontosan egyezett a korábban ellenőrzött helyi eredetiével.

| Visszatöltött fájl | Méret | SHA-256 |
|---|---:|---|
| `dataset_splits.npz` | 264 381 bájt | `BB5659DCA33E18281273E19CF022A4434D155458D281AA1FD5C9A9DE7C44C375` |
| `metadata_preprocessing.joblib` | 754 bájt | `D6E1AE4E4C2F4BD792B6500571F831F0A460734F94B387CC503C8212937935BD` |

A visszatöltéses integritás-ellenőrzés hatóköre a táblázatban szereplő két fájl volt. A mentés dokumentálásakor az 581. volt az utolsó lezárt funkcionális fejlesztési lépés.

### GitHub-integráció – 2026-11-26

**Lezárt kérdés.** A végső lokális audit idején még nem volt remote vagy upstream ág. Az integráció során az `origin` a [GalaxyClass GitHub-repository](#private-repository) HTTPS-címét kapta. A felhasználó megerősítette a privát láthatóságot. A helyi ág `master`, az upstream `origin/master`, a credential helper `manager`.

- A feltöltés előtti heurisztikus audit 60 commitot, 150 tree objektumot, 134 egyedi blobot és 31 történeti fájlútvonalat fedett le. Hitelesítési titokra utaló találat nem volt. Dedikált secret scanner és képi OCR nem állt rendelkezésre, így a vizsgálat nem zárta ki az egyedi formátumú vagy képekbe ágyazott érzékeny adatokat.
- Az audit nem talált a történetben datasetet, cache-fájlt, modellcheckpointot, illetve 50 vagy 100 MiB feletti blobot. A legnagyobb blob körülbelül 5,04 MiB volt. A felhasználó elfogadta az azonosított személyes és helyi környezeti információk megőrzését a privát repositoryban. A meglévő Git-előzmények változatlanok maradtak.
- A Codex környezetében a GitHub HTTPS-kapcsolat sikertelen volt. A felhasználó normál PowerShellben ellenőrizte a kapcsolatot és futtatta a `git push -u origin master` parancsot. A push 0-s kóddal zárult, 344 objektumot vitt át, a tömörített átviteli méret 9,16 MiB volt. A távoli `master` és az upstream kapcsolat létrejött.
- A felhasználó feltöltés utáni `git ls-remote` ellenőrzése 0-s kóddal zárult. A helyi `HEAD`, a helyi `origin/master` és a GitHub által visszaadott `refs/heads/master` egyaránt a `PRIVATE_HISTORY_REVISION` commitra mutatott. Ekkor 60 commit volt elérhető, az ahead/behind érték 0/0 volt, és a working tree tiszta volt. A távoli ellenőrzés erre a commitra vonatkozott. Az integrációt rögzítő dokumentációs commit feltöltése külön művelet.

A GitHub a verziókövetett projektet és a Git-előzményeket tárolja. A Google Drive-on ellenőrzött mentés hatóköre a két fent megnevezett split-artefaktum. Az eredeti HDF5 és a többi ignorált cache-fájl külső mentése nincs igazolva.

### Környezet-előkészítés

Az elavult `NeuronTest.ipynb` kísérletet eltávolítottuk az aktuális projektből. A függőségi auditban azonosított TensorFlow/Keras-importok ehhez a notebookhoz tartoztak. A fennmaradó projektkód és notebookok alapján a jelenlegi környezethez TensorFlow nem szükséges. A notebook korábbi változatai megmaradtak a Git-előzményekben. Ez a karbantartás nem változtatja meg a funkcionális lépésszámozást.

A végső lokális Git-audit idején a Python-függőségekhez még nem volt verziókövetett leírás. A közvetlen függőségek és a 73 csomagos Windows AMD64, CPython 3.13 CPU-verziópillanatkép rögzítése ezt a hiányt lezárja. A verziók és a közvetlen importok egyeztek a helyi `.venv` környezetben, a `pip check` sikeres volt. A PyTorch CPU-wheel eredeti forrása és a teljes tiszta újratelepítés igazolása továbbra is nyitott. [Környezet-helyreállítás](ENVIRONMENT_SETUP.md)

## Részletes történeti lépésindex

Az alábbi címek a PDF-ből származnak, nem önállóan újrafuttatott tesztek. Az 515. szám kétszer szerepel a történetben; az első környezetellenőrzési javaslatot a Git-commit váltotta fel.

- 514. lépés – Tisztított Neural Gas gráf sűrűséggel és élerősséggel
- 515. lépés – Ellenőrizzük a PyTorch környezetet
- 515. lépés – Git ellenőrzés és commit
- 516. lépés – PyTorch környezet ellenőrzése
- 517. lépés – PyTorch telepítése
- 518. lépés – PyTorch Geometric telepítése
- 519. lépés – Az első PyG gráf létrehozása
- 520. lépés – Élerősségek hozzáadása
- 521. lépés – Élerősségek szimmetriájának ellenőrzése
- 522. lépés – Az első GNN-réteg kipróbálása
- 523. lépés – Gráfszintű embedding előállítása
- 524. lépés – Gráfembedding és metaadatok összefűzése
- 525. lépés – Az első MLP osztályozó kipróbálása
- 526. lépés – A GNN és az MLP egyetlen modellbe szervezése
- 527. lépés – A teljes GNN-modell első futtatása
- 528. lépés – A címkék ellenőrzése
- 529. lépés – A teljes osztálykészlet meghatározása
- 530. lépés – Az összes osztály és gyakoriságuk lekérdezése
- 531. lépés – A GalaxyGNN kimenetének beállítása
- 532. lépés – Az adat-előkészítés kiszervezése
- 533. lépés – A gráfkonverzió ellenőrzése
- 534. lépés – A PyG gráf címkével és metaadatokkal történő kiegészítése
- 535. lépés – A címkézett PyG gráf ellenőrzése
- 536. lépés – Több gráf kezelése PyG DataLoaderrel
- 537. lépés – A teljes GNN tesztelése batch-en
- 538. lépés – Két különböző galaxis Neural Gas gráfjának előállítása
- 539. lépés – Két különböző galaxis közös osztályozása
- 540. lépés – A teljes galaxisfeldolgozás kiszervezése
- 541. lépés – A GalaxyGraphBuilder tesztelése
- 542. lépés – Több galaxist feldolgozó datasetfüggvény
- 543. lépés – Öt galaxis automatikus feldolgozása
- 544. lépés – A teljes dataset feldolgozása batch-ekben
- 545. lépés – Rétegzett tanító-, validációs és tesztfelosztás
- 546. lépés – A metaadatok normalizálása
- 547. lépés – Normalizált metaadatok átadása a gráfépítőnek
- 548. lépés – Az új gráfépítő interfész tesztelése
- 549. lépés – GNN előrecsatolás normalizált metaadatokkal
- 550. lépés – A gráfgenerálás futási idejének mérése
- 551. lépés – Indexalapú adatlekérés a DataHandler osztályban
- 552. lépés – A selectByIndices() metódus tesztelése
- 553. lépés – A Neural Gas gráfgenerálás futási idejének mérése
- 554. lépés – Gráfok mentése és visszatöltése
- 555. lépés – Batchenkénti gráfgenerálás és mentés
- 556. lépés – Az iterate_batches() generátor tesztelése
- 557. lépés – Batchenkénti gráfgenerálás és cache-elés
- 558. lépés – A gráfok generálása, mentése és újraindítása
- 559. lépés – Cache-konfiguráció ellenőrzése
- 560. lépés – A cache fingerprint tesztelése
- 561. lépés – Cache-konfiguráció automatikus ellenőrzése
- 562. lépés – A cache-konfiguráció három tesztesete
- 563. lépés – Cache-elt gráfok betöltése
- 564. lépés – Cache-elt gráfok betöltése és GNN-teszt
- 565. lépés – Memóriatakarékos PyG Dataset létrehozása
- 566. lépés – A CachedGalaxyDataset tesztelése
- 567. lépés – Lazy loading és PyG DataLoader tesztelése
- 568. lépés – Cache-fájlbetöltések számlálása
- 569. lépés – Cache-betöltések számának és futási idejének mérése
- 570. lépés – LRU cache implementálása
- 571. lépés – Az LRU cache tesztelése különböző kapacitásokkal
- 572. lépés – Az LRU kiszorítási mechanizmusának tesztelése
- 573. lépés – LRU cache szimuláció a teljes tanítóadathalmazon
- 574. lépés – Batch-aware shuffling szimulációja
- 575. lépés – BatchAwareSampler osztály implementálása
- 576. lépés – A BatchAwareSampler tesztelése
- 577. lépés – BatchAwareSampler és PyG DataLoader integrációja
- 578. lépés – BatchAwareSampler tesztelése több epochon keresztül
- 579. lépés – A teljes gráfgenerálás előkészítése
- 580. lépés – Az elmentett adathalmaz-felosztás visszatöltése és ellenőrzése
