# GalaxyClass – Development status

## 60702E2A–D

Az önálló publikus fejlesztői és tesztkörnyezet ellenőrzése lezárult. A korábbi produkciós eredmények az eredeti környezetükhöz tartoznak.

### Környezet és történeti tesztek

- **E2A.** A publikus checkout saját `.venv` környezete Windows AMD64, CPython 3.13.7 és PyTorch 2.15.0+cpu alatt futott. Mind a 80 telepített verzió egyezett a CPU freeze fájllal. A projektmodulok a publikus forrásból töltődtek be.
- **E2B.** A történeti regressziós fixture-ök a publikus Git-objektumokat használják. A teljes fejlesztői tesztkészlethez teljes Git-történet kell. A sekély klónból vagy forrásarchívumból hiányozhatnak a diagnosztikai, sampling- és migrációs próbák bemenetei.

### E2C és E2D adatfolyam

1. A `quality-v1-generated-v1` profil csak új V2 gráfokat fogad el a `cache/graphs_v2_quality_v1_public` alatt. A referencia sémája 2, a manifesté és a ledgeré 3, a writer provenance-é 2. Tiszta checkoutban a `scripts.build_quality_graph_cache` modulnak add át a független tervet a `--plan` és `--plan-sha256` argumentumokkal. Az írást a `--execute` indítja. A kiírt ledgerhasheket a cache-en kívül őrizd meg. Folytatáskor a `--resume` értéke a megfelelő külső, megbízható ledgerhash legyen.
2. Külön folyamat ellenőrizze a bemeneteket, a writer eredetét, a manifestet, a ledgert és a gráfokat. Csak ezután hagyd jóvá a referenciát és külön rögzítsd a SHA-256 értékét. A `scripts.validate_graph_cache` külön fut a `--cache-dir`, `--references` és `--reference-sha256` argumentumokkal. A publikus test spliten szerkezeti ellenőrzést végez, modellhívás nélkül.
3. A v1 tréningkonfiguráció `data` részében abszolút útvonalakkal állítsd be a `root`, `references`, `cache_dir` és `quality_dir` mezőket. Az utóbbi a gyökér alatti `cache/splits/quality_v1`. A `full_batch_hash` szabályozza az előzetes teljes hashvizsgálatot. A felhasznált batch bájtjainak hitelesítése mindig kötelező. A `scripts.train_galaxy_gnn start` és az explicit `resume` egyaránt `--config` és `--reference-sha256` értéket kap. A feloldott konfiguráció és a run manifest köti a referencia, a cache-manifest és a ledger hashét a futáshoz. Az azonos splitfingerprint önmagában elégtelen. A resume a mentett forrásleltárt és környezetet is ellenőrzi.
4. A `scripts.evaluate_galaxy_gnn evaluate` bemenete a `--runs-root`, `--run-id`, `--output-root` és négy függetlenül ellenőrzött érték (`--reference-sha256`, `--manifest-sha256`, `--head-sha256`, `--best-checkpoint-sha256`). Itt a manifest és a HEAD a befejezett run állományai. Az evaluator ellenőrzi a commitláncot és a publikus profilnál a `scripts/public_quality.py` és `scripts/build_quality_graph_cache.py` forrásegyezését is. Csak a jóváhagyott legjobb checkpointtal futtat test inferenciát. Az atomikusan publikált jelentést nem írja felül.

### E2D ellenőrzési eredmények

Az izolált szintetikus HDF5 80 képet és 10 osztályt tartalmazott. A kanonikus train/validation/test felosztás 56/12/12 volt. A preprocessing a train adatokon illeszkedett. Egy konstans train kép kizárása után 55/12/12 minta maradt, mindhárom splitben mind a tíz osztállyal. A külön ellenőrzött és validált cache 79 gráfot tartalmazott 10 batchben.

A folyamatos és a második elfogadott epoch után megszakított tréning három epochot és kilenc optimizerlépést teljesített. Egyezett a bootstrap, a rendezett minta- és batchsorozat, a lefedettség, a veszteség, a metrikák, a gradiensnorma, a modell, az optimizer, az RNG, a loadergenerátorok, a sampler seed és a döntési állapot. A futásazonosító, az időzítés és az attempt monitoring külön kezelendő. A tréning nem olvasott prediktív test payloadot. A legjobb epoch indexe 1 volt. Az evaluator mind a 12 mintát sorrendben feldolgozta, az accuracy és a macro-F1 egyaránt 0 volt. Ez szintetikus integrációs próba.

A célzott körben 811 esetből 805 átment, 6 kimaradt. A teljes Windows-regresszió izolált, commitolt checkoutban 2069 esetet gyűjtött. 2063 átment, 6 kimaradt, 0 bukás, 0 hiba, 11707 pytest-figyelmeztetés, exit 0, 3019,73 s. Mind a hat kihagyás a korábban ismert WinError 1314 miatt történt az evaluation data, evaluation publication, training batch loader, training data preflight, training run store és cache validator szimbolikuslink-próbájában. Ezeket a védelmeket ez a futás nem igazolta. A három másodpercenkénti folyamatfa-monitorozás 1000 mintájában a minimális szabad RAM 2951,95 MiB, a maximális rendszer-commit 54,99% volt. Hat RAM-figyelmeztetés történt, megszakítás nélkül.

Mind a 12 történeti és aktív algoritmushash, valamint a produkciós referencia egyezett. A legacy profil és az eredeti runok provenance-a változatlan. Nincs automatikus profilváltás. A történeti és az új gráfpayloadok azonossága, a publikus profil valódi produkciós működése, a Linux-kompatibilitás és a másik gépes telepítés nincs igazolva. A 60702F licencelési és attribúciós lépés külön feladat.

## Átadási állapot

Történeti forrás a GalaxyClass_devflow.pdf 514–580. lépése. Az [593 produkciós validációja](#593-lépés--produkciós-gráfcache-validáció), az [594 külső mentése és funkcionális visszaállítása](#594-lépés--ellenőrzött-külső-mentés-és-izolált-visszaállítás), az [595 tréningarchitektúrája](#595-lépés--véglegesített-tréningarchitektúra), az [596 hitelesített tréningadat-infrastruktúrája](#596-lépés--hitelesített-tréningadat-infrastruktúra), az [597 tréningmotor](#597-lépés--ellenőrzött-tréningmotor) és az [598 tréningmonitorozás](#598-lépés--ellenőrzött-tréningmonitorozás) lezárult. Az [599 checkpoint, resume és tréning CLI](#599-lépés--checkpoint-resume-és-tréning-cli) is lezárult a vizsgált szintetikus hatókörben. A [600 független held-out evaluator](#600-lépés--független-held-out-evaluator) lezárult a vizsgált szintetikus hatókörben. A [601 produkciós CPU-benchmark](#601-lépés--produkciós-cpu-benchmark) lezárult. A [602 kontrollált produkciós tanítási kísérletei](#602-lépés--kontrollált-produkciós-tanítási-kísérletek) lezárultak. A [603 produkciós baseline](#603-lépés--produkciós-galaxygnn-baseline) lezárult. A [604 független produkciós held-out értékelés](#604-lépés--független-produkciós-held-out-értékelés) lezárult.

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

## Befejezett 588. lépés – Projektadatos V2 validáció és erőforrásmérés

Az 588. lépés sikeresen lezárta az 584–588. refaktorálási szakaszt. A projektadatos cache-ek és a mérőszkriptek elkülönített ideiglenes könyvtárban készültek, majd törlődtek. A teljes perzisztens generálás külön jóváhagyással következhet.

### Forrásazonosítás és mérési környezet

A helyi `Galaxy/Galaxy10_DECals.h5` mérete 2735267419 bájt. Öt teljes olvasás azonos SHA-256 értéket adott: `19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571`. Az eredeti végrehajtás négy olvasása sorrendben: első DataHandler-hash 5,893 s, független `hashlib.file_digest()` 5,095 s, benchmark 5,938 s, notebook 6,043 s. A kiegészítő próba további egy teljes hashképzése 5,884 s volt. Az integrációs memoizált lekérések mediánja 80 µs. Az integráció és a benchmark saját közös DataHandler-példányt használt a három splithez, a példányon belüli későbbi lekérések a memoizált értéket adták. A mérőburkoló függvényaláírási hibája miatti első benchmarkindítás az újabb hashlekérés és az első benchmarkgráf előtt állt le, így nem növelte a négy olvasás számát. Az OS fájlcache állapota nem volt kontrollált. Az aktuális helyi digest alapján az eredeti letöltés történeti bájtszintű azonossága továbbra is nyitott.

A mérések Windows AMD64 rendszeren, Intel Core i7-9700 (8 fizikai és 8 logikai mag) mellett, a projekt `.venv` CPython 3.13.7 interpreterével futottak. Verziók: PyTorch 2.15.0+cpu, PyG 2.8.1, NumPy 2.5.4, OpenCV-csomag 5.0.0.93, h5py 3.16.0, HDF5 2.0.0, psutil 7.2.2. Az első folyamat indulásakor 7,20 GiB memória és 280,81 GiB tárhely állt rendelkezésre. Az idők falióraidők. A psutil RSS- és privátmemória-mintái építéskor 20 ms-onként készültek. A teljes folyamat csúcs working setje az importokat is magában foglalja, a mintavételezésnél rövidebb csúcsok kimaradhatnak.

### Projektadatos integráció

A 15 gráfos próbában a `default_rng(160)` splitenként öt mintát választott train, validation, test sorrendben. A kétgráfos batchméret splitenként 2+2+1 eloszlást adott. A gráfparaméterek `neuron_count=80`, `blur=5`, `bottom=50`, `top=255`, `window_half_size=4`, `density_window=4` voltak.

| Split | Globális HDF5-indexek | Címkék | V2 fingerprint |
| --- | --- | --- | --- |
| Train | 10578, 477, 12925, 5704, 1377 | 6, 0, 7, 3, 1 | `ec805ef66836521ea3498a2a12398f65b50adf7d80891d8830073e316ac748d6` |
| Validation | 13779, 4314, 4031, 1758, 11417 | 7, 2, 2, 1, 6 | `700b09f900dff9cabd7a0d3a60617fb69cd44557f00700ab94c680f52b44db54` |
| Test | 7663, 2882, 1176, 8589, 13229 | 4, 1, 1, 5, 7 | `643d251d634f9a84f80a260581f54bb516c13560fc4aeb0284df09f9914a038c` |

A képek és címkék egyeztek a közvetlen HDF5-beolvasással. A visszatöltött preprocesszorok transzformációi pontosan egyeztek a mentett metaadatsorokkal. A műszeres ellenőrzés igazolta a csúcsjellemzők sorrendjét: normalizált oszlop, normalizált sor, lokális sűrűség. A gráfok értékei végesek, az élindexek érvényesek, az élpárok szimmetrikusak és hurokmentesek. A V2 konfigurációk minden mezője egyezett a tényleges bemenetekből számított elvárással. Az eager és lazy visszatöltés mezőnként pontosan egyezett. Az 1-es és 2-es LRU, a sampler teljes indexlefedettsége és a PyG DataLoader címke- és metaadatsorrendje helyes volt. A GalaxyGNN `eval()` és `torch.no_grad()` alatt véges `(B, 10)` kimenetet adott.

Az azonos konfigurációjú újraépítés mindhárom cache kész batch-eit kihagyta, a fájlok mérete, módosítási ideje és hashértéke egyezett. A train egyetlen hiányzó, egyelemű batch-e pótlódott a többi fájl megőrzésével. A pótlásnál a szerkezetet, címkét és metaadatot ellenőriztük. A sztochasztikus Neural Gas miatt az eredeti gráfbájtok egyezése nem volt elfogadási feltétel. A builder elutasította a megváltozott batchméretet, gráfparamétert, párosított index- és metaadatsorrendet, illetve metaadatértéket. Az eager és lazy betöltő elutasította a másik split és az eltérő elvárt forrásazonosító fingerprintjét. A negatív próbák után az ideiglenes cache-fájlok egyeztek. A forrásazonosító-próba a számított elvárást változtatta meg, a projektadatot változatlanul hagyta.

### Mért benchmarkok

A 100 gráfos benchmark 70/15/15 mintát használt. A 160-as seedű kiválasztás splitenként a legnagyobb maradék módszerével osztotta ki az osztálykontingenseket, osztályazonosító szerinti holtverseny-felbontással. A train egyik üres kontingense a legnagyobb kontingensből kapott helyet. A visszatevés nélküli mintavétel és a splitenkénti keverés ugyanazzal az RNG-vel történt. Mind a tíz osztály szerepelt az összevont mintában. A statisztikai reprezentativitás nincs igazolva.

| Mért tétel | Batch 5, 100 gráf | Batch 25, 50 train gráf |
| --- | ---: | ---: |
| Cache-batchek száma | 20 | 2 (25+25) |
| Teljes cache-építés | 142,673 s | 71,466 s |
| Gráfépítés | 95,919 s | 48,779 s |
| Kép- és adatlekérés | 46,653 s | 22,668 s |
| Szerializáció és pufferelt írás | 0,061 s | 12,306 ms |
| Logikai cache-méret | 493457 B | 236406 B |
| Átlagos bájt/gráf, konfigurációval | 4935 | 4728 |
| Teljes folyamat csúcs working setje | 452,5 MiB | 456,6 MiB |

Az ötös benchmarkban a gráfépítés és a kép-/adatlekérés dominált. A gráfépítés átlaga 0,959 s/galaxis, mediánja 0,861 s, szórása 0,518 s, minimuma és maximuma 0,093 és 2,900 s. A P10/P90/P95 0,444/1,602/1,858 s. Az átlagos gráf 69,89 csúcsot és 172,4 irányított élt tartalmazott.

A 25-ös kiegészítés a korábbi 70 elemű train minta első 50 elemét, az eredeti sorrendet és a gráfparamétereket használta. Mind a tíz osztály jelen volt. A teljes feldolgozás átlaga 1,429 s/galaxis. A batch-fájlok 115231 és 120735 bájtosak, a konfiguráció 440 bájtos volt. A maximális mintavételezett RSS 456,6 MiB, a privát memória 905,4 MiB. A teljes V2 konfiguráció, a címkék, metaadatok, eager–lazy egyezés és az egybatch-es LRU ellenőrzése sikerült. A 25-ös fingerprint `9f3abe443f2cb751b0a326cacaefc4c05fd495473567c8539bd7ea66eea6f48e`. A két mérés eltérő mintamérete és a gráfépítés sztochasztikussága miatt az eltérésekből a batchméret önálló hatása nem állapítható meg.

### Eager, lazy és sampler

Az ötös train cache 70 gráfot és 14 batch-et tartalmazott. Az eager teljes betöltés mediánja 18,10 ms, a lazy inicializálásé kapacitástól függően 1,34–1,40 ms, az első lazy hozzáférésé 1,13–1,25 ms volt.

| LRU-kapacitás | Véletlen betöltés / találat | Véletlen medián | Közvetlen batch-aware medián | PyG batch-aware medián |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 66 / 4 | 77,09 ms | 16,31 ms | 29,69 ms |
| 2 | 63 / 7 | 74,49 ms | 16,65 ms | 29,49 ms |
| 4 | 54 / 16 | 63,07 ms | 16,51 ms | 29,04 ms |

Minden batch-aware és szekvenciális bejárás 14 betöltést és 56 találatot, azaz 80%-os találati arányt adott. Az 1-es LRU mellett a közvetlen batch-aware próba megfigyelt gyorsulása a véletlen bejáráshoz viszonyítva 4,73-szoros ezen a mintán. A mutató a bejárást méri, tréninget nem mértünk. A számlálók logikai batch-deszerializációkat mérnek. A külön eager és lazy folyamatok csúcsai nem elegendők a teljes adathalmaz memóriaigényének becsléséhez.

A 25-ös konfiguráció mind a hat batch-aware bejárása 50 különböző indexet, 2 betöltést és 48 találatot adott (96%). A közvetlen medián 8,846 ms, a PyG DataLoader mediánja 17,850 ms volt. A modellpróba 12 véges `(4, 10)` és egy véges `(2, 10)` kimenetet adott.

### Opcionális notebookág

Friss projekt `.venv` kernelben az eredeti hat kódcella lefutott. A `True` kapcsoló csak a memóriabeli cellaforrásra vonatkozott. A notebook saját `blur=3` konfigurációjával az 10578-as és 477-es train minta (6-os és 0-s címke) kétgráfos V2 cache-e épült fel. A tényleges forráshash és a `f25737488c4b7fee3788015e873533c1c38fbb911a6a5c5e076b27135d77446e` fingerprint egyezett az elvárással. A lazy dataset és a BatchAwareSampler a helyes címkéket és metaadatokat adta. Az egygráfos és a batchelt forward véges `(1, 10)`, illetve `(2, 10)` kimenetet adott. Az ideiglenes cache eltűnt, a HDF5-kezelők és fájlstreamek bezárultak, a kernel szabályosan leállt. Az ismert IProgress- és `torch.jit.script` figyelmeztetés, valamint a helyi kernel titkosítatlan TCP-jelzése megjelent. A követett 11 cellás notebook bájtszinten változatlan, a kapcsoló alapértéke `False` és az 586. lépés mentett kimenetei megmaradtak. A technikai futtatás elegendő volt az opcionális ág elfogadásához.

### Elfogadott generálási kiindulópont és becslés

V2, 25-ös cache-batchméret, az integrációban használt 80/5/50/255/4/4 gráfparaméterek, külön splitkönyvtárak és közös DataHandler. Betöltéshez BatchAwareSampler, `max_cached_batches=1`, `num_workers=0`. A PyG DataLoader `batch_size=4` validált kiindulópont, a végleges tréningbatchméret nyitott. A 25-ös elrendezés 711 batchfájlt jelent, 2837-tel kevesebbet az ötös 3548 fájljánál. A refaktorálás lezárásához az 50-es és 100-as cache-batchméret mérése nem szükséges.

| Split | Galaxis | Batch | Becsült teljes cache-építés | Becsült logikai méret |
| --- | ---: | ---: | ---: | ---: |
| Train | 12415 | 497 | 4,93 óra | 55,9 MiB |
| Validation | 2660 | 107 | 1,06 óra | 12,0 MiB |
| Test | 2661 | 107 | 1,06 óra | 12,0 MiB |
| **Összesen** | **17736** | **711** | **7,04 óra** | **79,8 MiB** |

Az extrapolált gráfépítési rész 4,81 óra, a szerializáció és pufferelt írás részaránya 4,37 s, az egyszeri forráshash további körülbelül 5,9 s. Javasolt szabad tárhely legalább 256 MiB. A két mért 25-ös batch alapján a méretforgatókönyv 78,0–81,7 MiB. Az ötös próba splitsebességei alapján az időforgatókönyv 6,38–7,67 óra. Ezek kis mintából extrapolált forgatókönyvek. A 25-ös mérés train adatra terjedt ki, a rövid utolsó batchek méretét és a fizikai lemezfoglalást nem mértük. A kerekített splitértékek összege eltérhet az összesítéstől.

### Regresszió, lezárási integritás és nyitott kérdések

Az eredeti végrehajtásban 417 regressziós teszt sikerült, sikertelen vagy kihagyott teszt nélkül. Egy `torch.jit.script` és 24 PyG `typing._eval_type` deprecációs figyelmeztetés jelent meg. A külön kanonikus validáció egy tesztje figyelmeztetés nélkül sikerült. A 25-ös kiegészítés és a dokumentációs lezárás a követett fájlok és az artefaktumok integritását ellenőrizte, új tesztfuttatás nélkül.

A lezáráskor a Cache alatt pontosan a két kanonikus split-artefaktum maradt, a leltárral egyező mérettel, időadattal, fájlazonosítóval és SHA-256 értékkel. A notebook SHA-256 értéke `66554309603e732a3e4ab4da0fffeb63e55fac8bebe773071eb74c9ebb75858a`. Az aktuális HDF5 mérete, fájl- és kötetazonosítója, időadatai és attribútuma egyezett a korábbi leltárral. A lezárás ezt fájltulajdonságok alapján ellenőrizte. A teljes digest az öt korábbi olvasás eredménye. A követett források és tesztek változatlanok, az ideiglenes mérési és tesztállományok eltűntek.

Nyitott az eredeti HDF5 történeti azonossága és igazolt külső mentése, a fingerprint algoritmus- és függőségverziókhoz kötött hosszú távú érvényessége, a tiszta Python-újratelepítés validációja és a PyTorch CPU-wheel eredeti forrása. A következő szakaszban külön jóváhagyással kell megtervezni a többórás futás előrehaladását, megszakítását, folytatását, erőforrás-ellenőrzését és a teljes cache validációját.

## Befejezett 589. lépés – Perzisztens gráfgenerálás előkészítése

### Ellenőrzött külső mentés

A felhasználó 2026-11-28-án Google Drive-ra mentette a jelenlegi `Galaxy10_DECals.h5` fájlt, majd külön helyi példányt töltött vissza. A tényleges és elvárt méret egyaránt **2735267419 bájt**, a tényleges és elvárt SHA-256 egyaránt `19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571`. A felhasználói ellenőrzés eredménye `SizeMatches=True`, `HashMatches=True`, `Verified=True`. A digest egyezik az 588. lépés öt helyi mérésével. A felhasználó által megerősített Drive-mappa `PRIVATE_BACKUP/`. A visszatöltést a felhasználó végezte, Codex nem végzett külső szolgáltatásműveletet. A felhasználó eltávolította a visszatöltött fájlt és az üres ellenőrzési könyvtárat. Mindkét `Test-Path` eredménye `False`, a törölt helyi példány mérete körülbelül 2,55 GiB volt.

A HDF5 és a két korábban ellenőrzött split-artefaktum, összesen **2735532554 bájt**, rendelkezik visszatöltéssel ellenőrzött külső mentéssel. A jelenlegi helyi HDF5 mentésének kérdése lezárt. Az eredeti letöltés történeti bájtszintű azonossága nyitott.

### Audit és elfogadott architektúra

Az 584–588. tesztjei igazolták a V2 forrásazonosítást, a hiányzó batch pótlását, a split- és metaadat-egyezést, az eager és lazy visszatöltést, az LRU-t, a samplert és a modell-forwardot. A DataHandler, a split- és preprocessing-, gráfépítő-, cache-, lazy dataset-, sampler- és modell-API rendelkezésre áll. Az 589. audit során nem futott új teszt, benchmark vagy gráfgenerálás. A lezáráskor a két split-artefaktum teljes integritása és a notebook SHA-256 értéke egyezett. A HDF5 ellenőrzése a fájltulajdonságokra terjedt ki.

A forrásolvasás szerint nincs teljes generálási CLI, írózár vagy strukturált progress callback. A builder a meglévő batch-et a fájl létezése alapján átugorja. Kényszerített leállítás után ideiglenes fájl maradhat, a config létrehozásának megszakítása külön kezelést igényel. A V2 fingerprint az algoritmus és a függőségek változását nem fedi le teljesen. A gráfok nem tárolják a globális HDF5-indexet, és a sztochasztikus gráfépítés bájtszintű reprodukálhatósága nem garantált.

A tervezett `Cache/graphs_v2/{train,validation,test}/` splitkönyvtárak saját V2 `config.json` és `batch_*.pt` fájlokat kapnak. A provenance, a zár, a futási napló és a batch- és végső validációs leltár a splitkönyvtárakon kívül, a `Cache/graphs_v2/_runs/` alatt kap helyet. A `/Cache/` ignore szabály lefedi ezeket az útvonalakat. A teljes cache még nem létezik.

A konfiguráció V2, `neuron_count=80`, `blur=5`, `bottom=50`, `top=255`, `window_half_size=4`, `density_window=4`, cache-`batch_size=25`, közös DataHandler, BatchAwareSampler, `max_cached_batches=1`, `num_workers=0`. A PyG DataLoader `batch_size=4` validált kiindulópont, a tréningbatch mérete később döntendő. A mentett indexek és transzformált metaadatok sorrendje megmarad. Új split vagy illesztés nem történik.

| Split | Gráf | Batch | Utolsó batch |
| --- | ---: | ---: | ---: |
| Train | 12415 | 497 | 15 |
| Validation | 2660 | 107 | 10 |
| Test | 2661 | 107 | 11 |
| Összesen | 17736 | 711 | 3 config |

### A 590–591. lépés követelményei

A tervezett `scripts/build_graph_cache.py` belépési pont a projekt gyökeréből, a `.venv` interpreterével fut modulalapon. Az import működése mellékhatásmentes, a program újrahasználja a Source API-kat. Új csomag nem indokolt. Tervezett parancsok:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_graph_cache status
.\.venv\Scripts\python.exe -m scripts.build_graph_cache preflight --split all
.\.venv\Scripts\python.exe -m scripts.build_graph_cache build --split all
.\.venv\Scripts\python.exe -m scripts.build_graph_cache build --split train --resume
```

A splitválaszték `all`, `train`, `validation`, `test`. A `status` gyors írásmentes állapotjelentés, feltüntetve a kihagyott hash- és tartalmi ellenőrzéseket. A `preflight` generálás nélkül ellenőrzi a forrást, a két artefaktumot, a kompatibilitást és az erőforrásokat. A `build` saját preflightot futtat. Megkezdett cache írása explicit `--resume` kapcsolóhoz kötött.

Az OS-szintű kizáró írózár a közös gyökérre vonatkozik és folyamatkilépéskor felszabadul. A lock fájl puszta megléte nem jelenti, hogy a zár foglalt. Folytatás előtt minden érintett meglévő batch elemszáma, címkéje, metaadata, szerkezete, leltározott SHA-256 értéke és kanonikus indexszelete ellenőrzendő. Sérült batch, inkompatibilis config vagy provenance és visszamaradt ideiglenes fájl esetén pontos hibával kell megállni. Az automatikus törlés, felülírás és javítás tilos. A végleges átnevezés és a leltár rögzítése közötti megszakítás után a leltár nélküli batch külön jóváhagyott helyreállítást igényel. A 591. lépés kis mintán teszteli a normál megszakítást, a folyamat kényszerített leállítását, a folytatást, a hibainjektálást és az írózárat. Az áramszünet utáni tartósságra nincs igazolt garancia.

A V2 séma és fingerprint megmarad. Az atomikusan létrehozott, változatlan külső provenance tartalmazza a generáló commitot, a releváns forrásfájlok hashét, a Python- és függőségverziókat, a platformot, a HDF5 és a két artefaktum digestjét, a három teljes split fingerprintjét és a konfigurációt. A változó naplók külön állományok. Hiányzó manifest vagy a gráfépítést érintő forrás- vagy környezeteltérés megállítja a folytatást. A csak dokumentációs commit önmagában nem akadály. A teljes validátor ellenőrzi a manifestet. Az általános V2 betöltők API-ja ettől változatlan.

Az opcionális, visszafelé kompatibilis progress callback split- és összesített gráf- és batchszámot, százalékot, időt, újgráf/másodperc sebességet és ETA-t támogat. Az előrehaladás beszámítja az ellenőrzött korábbi batcheket, a sebesség csak az új munkát méri. Tartós időbélyeges napló és megszakítási vagy végső összegzés készül. Induláskor és batchhatáron ellenőrizendő a **2 GiB elérhető RAM** és a **256 MiB szabad célköteti hely**. Erőforráshiánynál lehetőség szerint a következő batch előtt kell megállni.

Az auditkor Intel Core i7-9700, 8 fizikai és 8 logikai mag, 15,78 GiB látható RAM, 7,04 GiB elérhető RAM és 280,01 GiB szabad hely állt rendelkezésre. A projekt `.venv` környezete egyezett a korábbi auditált környezettel. Az 588. extrapolált központi becslése 7,04 óra és 79,8 MiB logikai méret. A forgatókönyvek 6,38–7,67 óra és 78,0–81,7 MiB. A becslések és az erőforrásküszöbök tervezési értékek.

### Teljes cache elfogadása

Az 593. lépés az auditált quality populáción ellenőrizte a három configot, a független fingerprintet, mind a 711 batch-et és a kizárások után aktív 17 733 gráfot. Az elfogadott audit és a fogyasztói ellenőrzés eredménye az [593 összefoglalójában](#593-lépés--produkciós-gráfcache-validáció) található.

A 590. implementáció és a 591. biztonsági próbák sikeres lezárása feltétele az 592. jóváhagyásának. Nyitott a provenance megvalósítása és validációja, a V2 fingerprint általános hosszú távú érvényessége, a tiszta Python-újratelepítés és a PyTorch CPU-wheel eredeti forrása. A korábbi 417 regressziós és egy kanonikus teszt eredménye megmaradt.

## Befejezett 590. lépés – Folytatható V2 gráfcache CLI

A `scripts/build_graph_cache.py` a notebooktól független generálóprogram. A modul importálása és a help nem indít műveletet. A `main(argv=None)` vezérli a parancsokat, a preflightot, a provenance-t, a generálást és a futási naplót. A `scripts/graph_cache_integrity.py` a közös írózárat, a JSON-rekordokat és az újrahasználható batch-validációt kezeli. A GalaxyGraphBuilder opcionális `before_batch(id, size, path)`, `before_publish(id, size, path)` és `progress_callback(id, size, status, path)` hookjai kiegészítik az eredeti hívást. Az utolsó hook meglévő vagy publikált batch-et jelez, a program csak a tartalmi ellenőrzés és a leltármentés után növeli a hitelesített számlálót. A GraphCache `load_batch(..., stream=None)` paramétere a szokásos fájlalapú betöltés mellett ellenőrzött bájtfolyamot is fogad. A V2 cache-formátum és a fingerprint változatlan. Az implementáció a meglévő függőségeket használja.

### CLI és produkciós konfiguráció

A parancsok a projekt gyökeréből futtathatók. A produkciós generálás a 591. sikeres lezárása és külön jóváhagyás után indulhat.

```powershell
.\.venv\Scripts\python.exe -m scripts.build_graph_cache status
.\.venv\Scripts\python.exe -m scripts.build_graph_cache preflight --split all
.\.venv\Scripts\python.exe -m scripts.build_graph_cache build --split all
.\.venv\Scripts\python.exe -m scripts.build_graph_cache build --split train --resume
```

A splitválaszték `all`, `train`, `validation`, `test`. Az exit code `0` siker, `1` futási hiba, `2` hibás argumentum, `130` kezelt megszakítás. A `status` és az önálló `preflight` nem ír perzisztens cache-t vagy futási adminisztrációt. A Python szokásos bytecode-cache írását a `-B` kapcsoló tiltja. A preflight a kanonikus artefaktumok ellenőrzött bájtjait tölti be, ellenőrzi a teljes HDF5-digestet, a split- és metaadat-egyezést és a három elvárt fingerprintet. A build ugyanezt végzi a zár alatt, egy közös DataHandlerrel és futásonként egy teljes, majd memoizált HDF5-hashképzéssel.

A produkciós cél `Cache/graphs_v2/`, `train/`, `validation/`, `test/` és `_runs/` alkönyvtárakkal. A gráfparaméterek `neuron_count=80`, `blur=5`, `bottom=50`, `top=255`, `window_half_size=4`, `density_window=4`, a cache-batchméret 25. A train 12415 gráf, 497 batch, az utolsó 15 elemű. A validation 2660 gráf, 107 batch, az utolsó 10 elemű. A test 2661 gráf, 107 batch, az utolsó 11 elemű. Összesen 17736 gráf, 711 batch és három config várható. Betöltési kiindulópont a BatchAwareSampler, egybatch-es LRU és `num_workers=0`. A PyG DataLoader `batch_size=4` validált kiinduló érték. A **7,04 óra és 79,8 MiB** az 588. mintaméréseiből extrapolált becslés. A program preflightkor és új batch előtt **2 GiB elérhető RAM-ot és 256 MiB szabad célköteti helyet** ellenőriz. Ezek tervezési minimumok.

### Verziózás és az öt auditjavítás

A gráfcache **V2**, a változatlan generálási referenciaként kezelt `_runs/manifest.json` **`schema_version=2`**, a `batches.json` **`schema_version=1`**. A leltár a manifest SHA-256 értékére hivatkozik, a naplók futásonként külön készülnek.

1. **Egy batch-pillanatkép.** A méret, a SHA-256 és a Torch-deszerializáció ugyanazokat a bájtokat használja. Resume esetén a leltárhash ellenőrzése megelőzi a deszerializációt. A batch-validáció a kanonikus címkéket és metaadatokat, az elemszámot, a csúcsjellemzőket és az élszerkezetet vizsgálja. A `.pt` fájlok megbízható helyi bemenetek.
2. **Szigorú JSON és leltár.** A feldolgozás elutasítja a duplikált kulcsokat és a nem véges számokat. A teljes közös leltár mezőit, típusait és kanonikus indexszeleteit ellenőrzi, a nem kiválasztott spliteknél is. A batchtartalom beolvasása a kiválasztott splitekre korlátozott.
3. **Forrás- és környezetazonosság.** A CLI a gráfmodulok importálása előtt SHA-256 értékeket rögzít a releváns munkakönyvtári Python-fájlokról. A közvetlen HEAD-blob ellenőrzés Git attribútumokkal és sorvég-konverzióval működik. Import után újra ellenőrzi a bájtokat és a saját importok eredetét. A futásban a források megfigyelhető változását új batch előtt, publikálás előtt és a leltározás körül vizsgálja.
4. **Megszakítási összesítés.** Az írózár alatt újraellenőrzött lemezállapot alapján adja meg a korábbi, új és hátralévő munkát. Bizonytalan állapotnál jelzi, hogy hiteles összesítés nem áll rendelkezésre.
5. **Gyors status.** Írásmentesen vizsgálja a manifest és a leltár kapcsolatát, az adminisztratív sémát, az ideiglenes fájlokat, a configot és a batch–leltár egyezést. Az eredmény esetleg aktív író mellett átmeneti pillanatkép. A status nem hash-eli a HDF5-öt vagy a batcheket, és nem deszerializál gráfokat.

A manifest mezői `schema_version`, `git_commit`, `source_files`, `python`, `implementation`, `platform`, `architecture`, `dependencies`, `native`, `diagnostics`, `source_sha256`, `artifact_sha256` és `splits`. A függőségi mező a NumPy, SciPy, OpenCV, h5py, Torch, PyG, scikit-learn, joblib, Matplotlib és IPython verzióját rögzíti. A natív mezők a Torch build, CUDA/HIP, HDF5 és OpenCV verziója, valamint az OpenCV buildinformáció SHA-256 értéke. A psutil-verzió és az abszolút importútvonalak diagnosztikai mezők. Ezek és az önálló commitazonosító-eltérés nem akadályozzák a resume-ot, ha az összehasonlított kompatibilitási mezők egyeznek.

### Resume, validáció és korlátok

A közös Windows OS-szintű bájttartományzár az együttműködő írókat védi. A lock fájl jelenléte önmagában nem aktív zár. A közös manifesthez és leltárhoz új split hozzáadása is explicit `--resume` kapcsolót igényel. A teljes, konzisztens cache resume-ja idempotens. A program megőrzi az ellenőrzött batcheket, és a hiányzó fájl és hiányzó bejegyzés együttes állapotából folytat. Eltérés, ismeretlen vagy ideiglenes fájl esetén megáll. A batch publikálása és a leltármentés két külön művelet. A leltár nélküli végleges batch külön jóváhagyott helyreállítást igényel. Automatikus repair vagy delete nincs. A progress a hitelesített batcheket számolja, az aktuális sebesség az új munkából származik.

| Validáció | Eredmény |
| --- | --- |
| Kiinduló baseline | 417 regressziós teszt és 1 kanonikus validáció |
| Első implementáció | 26 új célzott eset, 443 sikeres teljes regresszió és 1 sikeres kanonikus validáció |
| Célzott kódaudit | 4 fájl és 1082 kódsor, öt javítandó terület. Az együttműködő írók normál útvonalán közvetlen adatvesztést okozó kritikus hibát nem azonosított. |
| Végleges implementáció | 60 sikeres célzott eset, ebből 34 az audit után. 29 sikeres meglévő cache- és pipeline-regresszió. 477 sikeres teljes regressziós teszt, 0 sikertelen, 0 kihagyott, 25 ismert Torch/PyG deprecációs figyelmeztetés. Külön 1 sikeres kanonikus validáció figyelmeztetés nélkül. |

Az automatizált CLI-próbák elkülönített szintetikus környezetben futottak, tényleges V2 gráfépítéssel is. A 477+1 a lezárásra elfogadott kód korábbi eredménye. A lezáráskor a forrás- és tesztfájlok tartalmát és az adatintegritást ellenőriztük, új tesztfuttatás nélkül.

A provenance a megfigyelt forrásbájtokat és importútvonalakat rögzíti. A memóriában futó kód teljes bájtszintű azonossága, a gyorsan visszaállított külső változások észlelése, az interpreter- és wheel-binárisok azonossága és a sztochasztikus reprodukálhatóság kívül esik ezen az ellenőrzésen. A fájlcsere nem többfájlos tranzakció. Az áramszünet utáni tartósság és a POSIX-támogatás nincs igazolva. A gráfokban nincs közvetlen globális HDF5-index. Az eredeti letöltés történeti azonossága, a tiszta környezet-újratelepítés és az eredeti CPU Torch wheel forrása továbbra is nyitott. A jelenlegi helyi HDF5 visszatöltéssel ellenőrzött külső mentése rendelkezésre áll.

## Befejezett 591. lépés – Windows-folyamatintegráció és megszakítás

Az izolált, commitolt checkouton **19 különálló integrációs próba** sikerült, köztük **13/13 kényszerített leállítási határpont** és **2/2 többfolyamatos írózárpróba**. A második író elutasítása az ellenőrzött fájlállapotot megőrizte. A zár normál kilépés és kényszerített leállítás után újra megszerezhető volt. A kényszerített leállítási próbákban a resume a konzisztens állapotot folytatta, a félkész vagy a leltárral eltérő állapotot elutasította.

A 11 szintetikus gráfos végponttól végpontig futás igazolta az eager és lazy dataset mezőnkénti egyezését, az egybatch-es LRU-t, a batch-aware sampler teljes és egyedi indexlefedettségét, a PyG DataLoader működését és a véges GNN forwardot. A korábban ténylegesen futtatott ellenőrzések eredménye **60 célzott teszt, 477 teljes regressziós teszt és 1 külön kanonikus adatvalidáció**. A teljes regresszióban 25 ismert PyTorch/PyG deprecációs figyelmeztetés jelent meg. A tesztcsoportok átfednek. A záró audit a megőrzött bizonyítékokat ellenőrizte, új tesztfuttatás nélkül.

### Kézi Windows Ctrl+C

A normál PowerShellben futtatott Python SIGINT-diagnosztika naplója a `default_int_handler` kezelőt és a tényleges `KeyboardInterrupt` eseményt rögzítette. A mentett kilépési kód 130. A CLI mind az öt tervezett próbáján egyezett a READY határpont, a kilépési kód, a konzol- és futási napló, valamint a PASS utóellenőrzés.

| Próba | Megszakítási pont | Exit | Megőrzött batch | Új batch | Folytatás |
| --- | --- | ---: | ---: | ---: | --- |
| C1 | Preflight, artefaktumolvasás előtt | 130 | 0 | 7 | Normál build |
| C2 | Neural Gas gráfépítés közben | 130 | 0 | 7 | Resume |
| C3 | A második train batch előtt | 130 | 1 | 6 | Resume |
| C4 | Train után, validation előtt | 130 | 3 | 4 | Resume |
| C5 | Atomikus leltármentés után, a progress számlálók frissítése előtt | 130 | 1 | 6 | Resume |

Mindegyik végállapot **11/11 gráf és 7/7 batch** volt. A zár újraszerzését az öt korábban futtatott utóellenőrzés és az azt követő buildnaplók rögzítették. C5-ben a lemezalapú megszakítási összesítés már beszámította a leltárba írt batch-et, amelynek rendes progress sora még hiányzott.

A C3, C4 és C5 összesen öt megőrzött batchállományának mérete, SHA-256 értéke, nanoszekundumos módosítási ideje és fájlazonosítója egyezett a READY, a megszakítás utáni és a resume utáni bizonyítékokban, valamint az auditált végállapotban. A 35 végleges batchfájl mérete és SHA-256 értéke közvetlenül egyezett a leltárral. Az öt cache split-configjai, manifestjei, leltárai, kanonikus indexszeletei és splitfingerprintjei konzisztensnek bizonyultak. A manifestek a `PRIVATE_HISTORY_REVISION` commitot és az izolált checkout 15 forrásfájljának ellenőrzött hashét rögzítették.

### Rendkívüli próbák és hatókör

Az automatizált Windows `CTRL_C_EVENT` kézbesítése blokkolt maradt, a kiváltó ok nincs bizonyítva. A sikeres kézi Ctrl+C a CLI megszakításkezelését igazolja. Az automatizált eseményküldés validációja továbbra is nyitott.

Az első C1 próba Git-hibán állt meg. A naplóban a `git rev-parse HEAD` 128-as hibája, az auditban az izolált checkout `CodexSandboxOffline` tulajdonosa igazolható. A `dubious ownership` diagnózist és a CLI 1-es kilépését a felhasználó jelezte. A felhasználó az adott checkout pontos útvonalára korlátozott, munkameneti `safe.directory` kivételt használt, és visszaigazolta a három ideiglenes `GIT_CONFIG` változó eltávolítását. A korai második C1 próba a READY előtt szabályos 130-as kilépést adott. A két releváns naplóbejegyzés között 14,764 másodperc telt el, `ready.json` és batch nem jött létre. Ez a két próbálkozás az öt tervezett próba eredményén kívül szerepel.

Az izolált ideiglenes környezetet a bizonyítékok ellenőrzése, a folyamatok lezárásának ellenőrzése és az útvonal reparse point vizsgálata után eltávolítottuk. A produkciós forráskód és tesztek változatlanságát a Git, a notebook és a két kanonikus artefaktum egyezését a rögzített SHA-256 és az artefaktumok leltára igazolta. A produkciós HDF5 ellenőrzése a méretre, fájl- és kötetazonosítóra, időadatokra és attribútumra terjedt ki. Új teljes produkciós HDF5-hash nem készült. A `Cache/` alatt csak a két kanonikus artefaktum található, `Cache/graphs_v2` nem jött létre.

A szintetikus próbák a generálási és folytatási szerződést ellenőrizték. A teljes produkciós cache tartalmi validációja később, az 593. lépésben történt meg. A kényszerített leállítási próbák nem adnak áramszünet utáni tartóssági garanciát.

## 592. lépés – Produkciós quality gráfcache

### Eredeti futás és adatminőség

Az 59201–59205 munkacsomagok lezárultak. A kanonikus futás 2026-11-29-én 17:52:26-kor indult és 20:40:50-kor állt le budapesti idő szerint. A közölt falióraidő 02:48:23,7876734, a kilépési kód 1. A napló a 305-ös batch feldolgozásakor a `data must contain at least one point` hibát rögzítette. Addig 305 train batch és 7625 gráf került végleges, leltározott állapotba. Az eredeti napló nem rögzítette a hibás globális HDF5-indexet. A későbbi izolált vizsgálat a 305-ös batchben talált konstans képnél, a 12659-es indexnél reprodukálta az üres pontmintából eredő hibát.

A teljes, 17 736 képes adatminőségi audit három térben konstans RGB-képet talált. A `constant-rgb-v1` szabály a csatornánkénti térbeli konstansságot ellenőrzi determinisztikusan. Mindhárom kizárás RGB-értéke `(32, 32, 32)`, okkódja `constant_rgb`.

| Globális HDF5-index | Split | Eredeti pozíció (0-tól) | Címke |
|---:|---|---:|---:|
| 12659 | Train | 7634 | 7 |
| 11492 | Train | 11863 | 6 |
| 15422 | Validation | 1079 | 8 |

Az eredeti HDF5 és kanonikus split-artefaktumok megmaradtak. A quality splitek megtartották az aktív minták eredeti tagságát, relatív sorrendjét és globális indexét. A mediánimputer és a standardizáló illesztése kizárólag a 12 413 aktív train mintán történt. A validation és a test csak transzformációt kapott.

### Helyreállítás és produkció

- **59204D1–D2.** A `DatasetQuality` rögzíti és validálja a kizárásokat és a származtatott felosztást. A `QualityArtifacts` verziózott manifestet, splitet és train-only preprocessort publikál. A független hashreferenciák ellenőrzése és visszaolvasás a betöltési szerződés része.
- **59204D3–D4.** A mintavétel legfeljebb három kísérletet tesz két különböző koordináta elérésére. A strukturált diagnosztika az eredeti kivétel és traceback mellett gráf- és batchkontextust rögzít. A mintavételi korlát kimerülése vagy a későbbi gráfépítés hibája továbbra is leállíthatja a futást.
- **59204D5–D6.** A migráció csak a metadata mezőt cseréli. A kettős provenance megőrzi a történeti gráfépítést és a migrációt, a későbbi új generálás külön eredet. A writer lock, a felülírás nélküli batchpublikálás, az atomi leltárfrissítés és a resume szerződése 11 kontrollált hibainjektálási eseten, 17 Windows-folyamatleállításon, két különfolyamatos zárpróbán és hat fizikai Ctrl+C utáni lemez- és resume-auditon átment. A teljes regresszió 727, a projektadatos opt-in ellenőrzés 4 sikeres tesztet adott. Az OS-szintű próbák az áramkimaradás és tárolóhiba esetét nyitva hagyják.
- **59204E1–E4.** A három produkciós quality artefaktum létrejött és friss folyamatban visszaolvasható volt. A hatbatch-es pilot 150 gráfot validált. Az E3 teljes CLI-migrációja 305 batch-et és 7625 gráfot ellenőrzött, az idempotens resume fizikai változatlanságot igazolt. Az E4 produkciós preflight a részleges cache-t és az indítási referenciákat ellenőrizte.

### Végleges artefaktumok

A kanonikus `Galaxy/Galaxy10_DECals.h5` mérete 2 735 267 419 bájt, SHA-256 értéke `19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571`.

| Fájl a `Cache/splits/quality_v1/` alatt | Méret (bájt) | SHA-256 |
|---|---:|---|
| `dataset_manifest.json` | 2688 | `ba9fdcbf1a86049e88bad8dff25c4d20b0c260b43fc5d48f7135420497774a92` |
| `dataset_splits.npz` | 264 390 | `13f8d1beb16b4fe25f246145f1760eae773113a2f0dd0b28c25dd4e59aad7b56` |
| `metadata_preprocessing.joblib` | 751 | `c8e862dde969b8771f403103ec20fb8bbb770041a71861dce689753245eacf73` |
| **Összesen** | **267 829** | |

A `Cache/graphs_v2_quality_v1/` végleges állapota 82 435 321 bájt batchadat és 1 029 124 bájt adminisztratív állomány, összesen **83 464 445 bájt (79,60 MiB)**.

| Split | Gráf | Batch | Migrált / generált batch | V2 fingerprint |
|---|---:|---:|---:|---|
| Train | 12 413 | 497 | 305 / 192 | `56b893145df6c2eda976c37c7cf8422859c9d931161991bb98f8267ee3125aba` |
| Validation | 2659 | 107 | 0 / 107 | `3fbfca165fd26c1c12476de0b7675dd8b38125e9f9f9f8955ce9c27ab83cc617` |
| Test | 2661 | 107 | 0 / 107 | `09a00b06c5ceef416f5be11a6b8a62fcdded9bc9a03c2abaac5150d4d0557ea9` |
| **Összesen** | **17 733** | **711** | **305 / 406** | |

A végleges `_runs/manifest.json` SHA-256 értéke `6f7f7a970ad7e6d268c3847fd1287ebb0c52a7f8c0eecbb4634b9a210e47349a`. A `_runs/batches.json` teljes SHA-256 értéke `0cf6163a50afb8908e79dd69e5fcd79c10809487f25c1accce4e435f3e41ecb4`. A 7625 migrált gráf futása `0d1b8acce4ed42ceb236c326eca2dc80`, a 10 108 generált gráf futása `2f2aa57f3cfa44008eeb801f8854bdf9`. A történeti részleges `Cache/graphs_v2/` megőrzendő. A quality artefaktumok és a végleges gráfcache külső mentése az 594. lépésben következik.

### Futásidő és elfogadási audit

A felhasználó 2026-11-30-án futtatta a `build --execute --resume` műveletet. A rekonstruált indulás 16:12:12,253, a közölt befejezés 20:10:45,7140745, a mért falióraidő 03:58:33,4608903 és a kilépési kód 0. A futás 406 új batch-et, benne 10 108 gráfot publikált.

| Split | Fájlidőbélyegek alapján rekonstruált idő | s/gráf |
|---|---:|---:|
| Új train | 1:51:09,310 | 1,393 |
| Validation | 1:05:01,549 | 1,467 |
| Test | 1:01:47,825 | 1,393 |

Az 59205A előzetes audit **7/7 PASS**. Mind a 711 batch mérete és hashértéke egyezett, mind a 305 migrált batch fizikailag változatlan. Hiányzó, váratlan, orphan vagy ideiglenes batch nem maradt. A test sebessége a trainhez közel állt, az eltérés nem mutatott rendellenességet.

Az 59205B egyszeri teljes tartalmi audit **8/8 PASS**. Mind a 711 célbatch deszerializálása és mind a 17 733 gráf tartalmi vizsgálata sikerült. Pontosan 17 733 címke és 17 733 metaadatsor egyezett. A 7625 migrált gráf minden nem metadata mezője egzaktul megmaradt, és minden jóváhagyott gráfinvariáns teljesült. Az auditblokk 23,41 s volt, benne egy 6,07 s-os teljes HDF5-hash. A maximális mintavett RSS 445,40 MiB. A korábbi referenciaellenőrzések időtartama kívül esik ezen az auditblokkon.

A teljes quality állomány átlagos csúcsszáma 69,56, a tartomány 14–80. Az átlagos irányított élszám 168,90, a tartomány 22–264. Az átlagos fokszám 2,416. A lokális sűrűség átlaga 0,14815, szórása 0,09249. Az osztályeloszlás 0–9 sorrendben 1081, 1853, 2645, 2027, 334, 2043, 1828, 2627, 1422, 1873. Az egyenlőtlen osztálylétszám későbbi tanítási és értékelési szempont.

Az indexhozzárendelést a rendezett leltár és az egzakt címke- és metaadategyezés együtt támasztja alá. A tárolt PyG objektumokból a teljes képi eredet és a történeti RNG-állapot nem rekonstruálható. Az egyszeri auditot az 593 önálló produkciós validációja, majd az 594 ellenőrzött külső mentése és izolált visszaállítása követte.

## 593. lépés – Produkciós gráfcache-validáció

| Lépés | Elfogadott eredmény |
|---|---|
| 59301–59302 | Csak olvasási kiindulási audit, önálló validátorarchitektúra és három bizonyítási szint. |
| 59303 | CLI, függetlenül hitelesített referenciák, bemeneti integritás és a meglévő írói lockfájlokon végzett olvasási zárkezelés. |
| 59304 | Streaming audit, történeti összehasonlítás, fizikai folytonosság, statisztikák, strukturált jelentés és kizárólag új célfájlra történő publikálás. |
| 59305 | Lazy dataset, LRU, batch-aware sampler, PyG DataLoader és GalaxyGNN integráció. |
| 59306 | Tíz elfogadott munkacsomag. Teljes regresszió, Windows CLI- és folyamatközi zártesztek, megszakítási és hard-kill próbák, valamint visszaállítási bizonyítékok. |
| 59307 | Az eredeti E4 sémahibát követő egyszeri produkciós újrafuttatás tíz elfogadási pontja PASS. |
| 59307A | Szigorú kompatibilitás az eredeti E4 inventárral. Commit `PRIVATE_HISTORY_REVISION`. |
| 59308 | Dokumentációs lezárás és push teljesült. Commit `PRIVATE_HISTORY_REVISION`. |

### A validátor futtatása

A belépési pont a `scripts/validate_graph_cache.py`, modulindítással `scripts.validate_graph_cache`. A `--references` kötelező. Az ellenőrzött bemenetekből függetlenül kiszámított fingerprintet és a fájlokat a jóváhagyott referenciához kell viszonyítani. A `--root` alapértelmezése az aktuális munkakönyvtár. A relatív útvonalakat a projektgyökérhez képest oldja fel. A `--cache-dir` és a `--quality-dir` alapértelmezése az alábbi produkciós könyvtár. A történeti cache külön, opcionális kapcsolóval kérhető, a fizikai inventárt és annak független SHA-256 értékét pedig együtt kell megadni. A `--report-file` opcionális, elkülönített, még nem létező célfájlt igényel.

Az elfogadott produkciós beállítás PowerShellben, a repository gyökeréből:

```powershell
$e4 = Join-Path $env:TEMP 'GalaxyClass-59204E4-migrated-5661l8gj.json'
$report = Join-Path $env:TEMP ("GalaxyClass-59307-" + [guid]::NewGuid().ToString("N") + ".json")
& '.\.venv\Scripts\python.exe' -B -m scripts.validate_graph_cache `
    --root '.' --references 'references/quality_v1.production.json' `
    --cache-dir 'Cache/graphs_v2_quality_v1' --quality-dir 'Cache/splits/quality_v1' `
    --historical-cache-dir 'Cache/graphs_v2' `
    --physical-inventory $e4 `
    --physical-inventory-sha256 '2ee345a40e5ef79503089d5339d2aa6d2106d50aa50835b25e1beeb3584c6130' `
    --report-file $report
```

| Szint | Ellenőrzés |
|---|---|
| I | A teljes quality cache tartalma és provenance-e, beleértve a független fingerprintet, az indexeket, címkéket, metaadatokat, tenzorokat, topológiát és fogyasztói integrációt. Opcionális történeti összehasonlítás nélkül is futtatható. |
| II | A történeti cache és leltár hitelesítése, mind a 7625 migrált gráf nem metadata mezőinek egzakt összevetése és a quality metaadatok ellenőrzése. |
| III | Az eredeti E4 hitelesítése és mind a 305 migrált batch SHA-256, `size_bytes`, file ID és `mtime_ns` egyezése. Hordozható visszaállítás után a megváltozott file ID vagy mtime miatt az I. és II. szint sikeressége mellett is meghiúsulhat. |

A `requested_checks` rögzíti a kért ellenőrzéseket. `full_cache_accepted=true` akkor megengedett, ha minden kért szakasz PASS. A kihagyott opcionális szakasz `NOT_REQUESTED`, a kért, de hiányzó bemenet `NOT_AVAILABLE` állapotot kaphat, és gátolja a teljes elfogadást. A futás közben el nem ért szakasz `BLOCKED`. A stdout a strukturált JSON-é, a stderr a diagnosztikáé. Kilépési kódok: `0` siker vagy `--help`, `1` sikertelen validáció vagy publikáció, `2` hibás CLI-argumentumok, `130` kezelt megszakítás.

Az artefaktumok hitelesítéséhez megbízható, a validálandó állománytól független referenciákat használj. A validátor a hashelt bájtpillanatképből deszerializál. A PyTorch és joblib betöltést megbízható helyi artefaktumokra korlátozd. Az olvasási zár a meglévő `_runs/writer.lock` fájlon foglalja a writer bájttartományát. Hiányzó, foglalt vagy nem biztonságos lockfájl meghiúsítja az elfogadást. A writer és a validátor egymást kizáró futásra szolgál. Validáció közben a cache, a lockfájlok és a referenciák változatlanságát meg kell őrizni. A validátor ellenőrzi a történeti writer provenance-t, a jelenlegi Git HEAD egyezése a történeti commitokkal nem feltétel. A writer saját provenance-követelményei érvényben maradtak. A validátor kizárólag ellenőrzésre szolgál.

### Megszakítások és E4-kompatibilitás

Az 59306A a jelentéspublikáció utáni megszakítást javította. Az 59306B az audit és a véglegesítés közötti vezérlésátadást, valamint a CLI további életciklus-határait közös `KeyboardInterrupt`-kezelés alá vonta. Egy kezelt megszakítás `130` kódot, `BLOCKED` végállapotot és `full_cache_accepted=false` értéket ad. A még meg nem kezdett stdout esetén a kezelő egyetlen megszakítási JSON-t ír. Megkezdett írás után a kezelő elkerüli a második JSON-t, így a már kiírt adat részleges maradhat. A már publikált jelentés változatlan marad. A publikációs állapot `NOT_ATTEMPTED`, bizonytalan határponton `UNCONFIRMED`, sikeres visszatérés után `PUBLISHED`. Újabb megszakítás, hard-kill vagy I/O-hiba esetén a teljes stdout JSON és a szabályos hibakezelés nem garantált.

A korábbi 59306 bizonyítékok között hat elfogadott fizikai Ctrl+C próba szerepel, tényleges különfolyamatos `130` és független újrafuttatási `0` kóddal. A barrier előtt megszakított első consumer próba érvénytelen volt. A folyamatközi zár-, hard-kill és restore eredmények a korábbi futásokból származnak.

Az eredeti produkciós CLI `1`-gyel, a streaming előtt állt meg az `Invalid physical inventory schema` hibával. A `_check_physical()` három mezőt várt, az eredeti E4 negyedik mezőt is tartalmazott. A javítás két zárt sémát fogad el: `head`, `scope`, `batches`, vagy ugyanezek `e3_inventory_sha256` mezővel. A negyedik mező pontosan 64 kisbetűs hexadecimális karakterből álló szöveg lehet. Az E4 egészének független SHA-256 hitelesítése és a batchrekordok egzakt ellenőrzése kötelező. Az eredeti E3 inventár független hitelesítése továbbra sincs igazolva.

Az E4 regresszió RED állapota 1 failed, 1 passed, a GREEN 2 passed. A kibővített P01–P05 és N01–N29 mátrix PASS, az auditmodul 85 passed. Négy önálló Windows CLI-hibapróba `1`-gyel, négy érvényes újrafuttatás `0`-val zárult. A végleges teljes regresszió 895 collected, 894 passed, 1 skipped, 0 failed, 221 ismert figyelmeztetés, `0` exit és 629,06 s. A kihagyott Windows symlink-próba oka `WinError 1314`. Az 50 forrás- és tesztfájl futás előtti és utáni hashértéke egyezett.

### Elfogadott produkciós eredmény

2026-12-02, 14:55:26–14:56:00, Europe/Budapest. Az önálló CLI exit `0`, `result=PASS`, `full_cache_accepted=true`. A `quality_content`, `historical_comparison`, `physical_continuity` és `consumer_integration` egyaránt PASS. A stdout egyetlen teljes JSON-ja szemantikailag egyezett a publikált jelentéssel. A CLI 34,43 s, a bemenet 14,82 s, az audit 18,48 s, ezen belül a fogyasztói próba 0,55 s volt. Külön HDF5-hashidő nem áll rendelkezésre. A mintavételezett RSS-maximum 463 618 048 bájt (442,14 MiB). A külön megőrzési ellenőrzés 1,11 s alatt 1194 egyező bejegyzést igazolt. Mindkét zár újra megszerezhető volt.

| Split | Gráf | Batch |
|---|---:|---:|
| Train | 12 413 | 497 |
| Validation | 2 659 | 107 |
| Test | 2 661 | 107 |
| Összesen | 17 733 | 711 |

A kanonikus HDF5 17 736 sorából a `constant-rgb-v1` szabály a 12659, 11492 és 15422 indexet zárta ki. A legmagasabb aktív index 17735. A 305 migrált batch 7625 gráfot tartalmaz, run ID `0d1b8acce4ed42ceb236c326eca2dc80`. A 406 generált batch 10 108 gráfot tartalmaz, run ID `2f2aa57f3cfa44008eeb801f8854bdf9`. A batchadatok mérete 82 435 321 bájt. A teljes cache 720 fájlban 83 464 445 bájt (79,60 MiB).

Az 59205B audit és az 59307 eredménye a közölt pontossággal egyezik. Csomópontok 14–80, átlag 69,56, medián 71. Irányított élek 22–264, átlag 168,90, medián 170. Átlagos gráffok 2,41612. A normalizált koordinátatartományok 0,01256–0,98358 és 0,01284–0,98337. A density 0–0,51852, átlaga 0,14815, szórása 0,09249, nullaértékeinek száma 47 877. Osztályeloszlás 0–9 sorrendben `[1081,1853,2645,2027,334,2043,1828,2627,1422,1873]`. A 4-es osztály ritkasága későbbi tanítási és értékelési szempont.

Mindhárom splitben a lazy dataset nulla kezdeti betöltéssel indult. A determinisztikus minták egzaktul egyeztek az eager adatokkal, és az egybatch-es LRU találatai, váltásai és kiszorításai megfeleltek a szerződésnek. A sampler seed 42-vel a 0. és 1. epochban teljes, duplikációmentes, reprodukálható sorrendet adott, batchbetöltés nélkül. Splitenként két négygráfos PyG DataLoader-batch futott, `num_workers=0` mellett. A CPU GalaxyGNN `eval()` és `no_grad()` módban véges `(4, 10)` logitsot adott. A modellparaméterek, bufferek és a CPU RNG-állapot változatlanok maradtak.

A globális HDF5-indexkapcsolatot a PyG rekordok sorrendje és a rendezett ledger biztosítja. A történeti pixel- és RNG-szintű újraelőállítás, valamint a backward pass, optimizer, checkpoint és modellminőség kívül esik az audit hatókörén. A mintavétel nem ad OS-szintű csúcsmemória-mérést. A validáció nem garantál védelmet minden hardverhiba, áramkimaradás vagy rosszindulatú fájlmódosítás ellen.

### Hitelesített referenciák és helyi bizonyítékok

A sikeres futás helyi könyvtára `$env:TEMP\GalaxyClass-59307-repeat-f1nh4z_f`. Az `execution.json` a pontos parancsot, időpontokat és folyamatadatokat rögzíti. A `before.json` és az `after.json` a megőrzési pillanatképek. A sikertelen futás könyvtára `$env:TEMP\GalaxyClass-59307-jyqd8j5u`. Mindkét futás eredeti bájtjai szerepelnek az 594 validációs bizonyítékarchívumában.

| Referencia | Méret, bájt | SHA-256 |
|---|---:|---|
| `references/quality_v1.production.json` | 2731 | `b00ac5ee646ba1d0881c579012d000b1599404fe4adbd9a208b1f664ec0903fb` |
| `$env:TEMP\GalaxyClass-59204E4-migrated-5661l8gj.json` | 69 905 | `2ee345a40e5ef79503089d5339d2aa6d2106d50aa50835b25e1beeb3584c6130` |
| A quality cache `_runs/manifest.json` fájlja | | `6f7f7a970ad7e6d268c3847fd1287ebb0c52a7f8c0eecbb4634b9a210e47349a` |
| A quality cache `_runs/batches.json` fájlja | | `0cf6163a50afb8908e79dd69e5fcd79c10809487f25c1accce4e435f3e41ecb4` |
| `Galaxy/Galaxy10_DECals.h5` | 2 735 267 419 | `19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571` |
| Sikeres `report.json` | 120 141 | `9fd69464e31e45c147b56d3320f18dfbc96994b232e0715918a7d0dcf3628bba` |
| Sikeres `stdout.json` | 120 142 | `a6c1272d4ab338023de77dce614c00e3a8686ab386b947aa36bc53aad0b2f9ae` |
| Sikeres `stderr.log` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| Eredeti FAIL `report.json` | 11 780 | `64af6448445eb88779d71d08d28e33377fa1e9c1613bf8b91169efe048dd686f` |

## 594. lépés – Ellenőrzött külső mentés és izolált visszaállítás

| Lépés | Elfogadott eredmény |
|---|---|
| 59401 | Kiindulási, csak olvasási audit. 1050 kötelező fájl, 2 856 854 932 bájt és 158 ajánlott bizonyítékfájl, 1 056 556 bájt. A teljes restore 1208 fájl, 2 857 911 488 bájt. Az önálló E3 inventár független hitelesítéshez nem áll rendelkezésre. |
| 59402 | Öt ZIP, három adminisztratív fájl, három korábbi kanonikus mentés újrafelhasználása. Független SHA-256 referenciák és zárt fájllistás, manifestvezérelt restore. A hordozható tartalmi azonosság és az E4 fizikai folytonosság külön ellenőrzés. |
| 59403 | Az öt ZIP mind az 1205 tagja, összesen 122 378 934 bájt logikai tartalom, teljes SHA-256 visszaolvasással PASS. A nyolcfájlos készlet 120 845 211 bájt. A Windows útvonal- és handle-statmezők eltérő reprezentációja miatt az első harness-próba megállt. Az azonosság-ellenőrzés javítása után 21 szintetikus próba sikerült. A symlink-próbát `WinError 1314` blokkolta. 1276 megőrzési bejegyzés egyezett. A végleges harness 23,89 s alatt futott le. |
| 59404 | A felhasználó igazolta a nyolc fájl feltöltését a privát Google Drive-mappába. A feltöltés előtti méret- és hash-ellenőrzés 8/8 PASS. A Drive-műveletet a felhasználó végezte. |
| 59405 | A felhasználó által letöltött 11 fájl 2 856 377 765 bájt. Mind a 11 teljes SHA-256 értéke és az öt ZIP 1205 tagja egyezett. A három korábbi kanonikus mentés újrafelhasználható. A letöltött HDF5 streaming hashművelete 5,98 s, a végleges futás 33,08 s. A fizikai elkülönülés, 1276 megőrzési bejegyzés és 75 fizikai Ctrl+C bizonyíték ellenőrzése sikeres. |
| 59406 | Izolált funkcionális visszaállítás 10/10 PASS. 1208 új fizikai fájlpéldány, 2 857 911 488 bájt, teljes SHA-256 ellenőrzéssel. Kizárólag a hitelesített letöltések szolgáltak adatbemenetként. |
| 59407 | A dokumentáció helyi commitja és push-a teljesült. Commit `PRIVATE_HISTORY_REVISION` (`Document verified external backup and isolated cache restoration`). Az 59504 kiindulásakor 87 commit, szinkronizált master. |

Az első 59405 futás a hiteles hashlista sorrendjére tett téves feltételezésnél állt meg. A javított ellenőrzés a hét pontos fájlnév–hash párt veti össze, sorrendtől függetlenül. Az első FAIL jelentés megmaradt. A helyi ellenőrzés bájtazonosságot és fizikai elkülönülést igazol. A hálózati eredet a felhasználó által igazolt letöltésen alapul.

### Külső állományok és hitelesített referenciák

Az új privát Drive-könyvtár `PRIVATE_BACKUP/`. A kanonikus split és preprocessing mentés helye `PRIVATE_BACKUP/splits/`, a kanonikus HDF5-é `PRIVATE_BACKUP/`. A három kanonikus fájl együttesen 2 735 532 554 bájt. A teljes SHA-256 referenciák a kanonikus split-artefaktumoknál és az 593 referenciatáblájában is szerepelnek. [Kanonikus split-artefaktumok](PROJECT_CONTEXT.md#helyi-adatok-és-mentések)

| Külső fájl | Méret, bájt | SHA-256 |
|---|---:|---|
| `quality_graph_cache.zip` | 83 587 863 | `354ce3792b257e668439e94ee49949e0284f92f9bc878b91c4aeddbc9fe84848` |
| `historical_graph_cache.zip` | 35 961 065 | `b0a617ad1a719346be4a7e0992c5ea2f1f9465c8943ce3e69aa2c5642ba478eb` |
| `quality_artifacts.zip` | 268 359 | `06a1fbd6114de12adb36f4a6ce183fd38feed8cf2ff5e0405b54e39052ac6d32` |
| `validation_evidence.zip` | 350 555 | `f838a8f4f55ba94636d0a3ba2c9116a4df8796af9978ec78e65d328c863a74d4` |
| `regression_evidence.zip` | 317 117 | `845b2492449e4638410e1d43e98c399a639efadafd23bd1d09355f58f3ceb516` |
| `backup_manifest.json` | 356 238 | `c54ece5af2debf0ec5f166d856b3a45d3611dda1085150e6e4f2241a5e95c5e6` |
| `RESTORE.md` | 3 399 | `ca9ec695e755e4fbefad68b1da6b99f3135fcfdde7f091573a90ed04e9c0caa3` |
| `SHA256SUMS.txt` | 615 | `9c22e522d36bb83631d8222527fb363965c3da231d48d9db265abfd2ba90520a` |

A készlet forráscommitja `PRIVATE_HISTORY_REVISION`. A manifest `pending` mezői a csomag létrehozásakor fennálló állapotot rögzítik újraírás nélkül. A helyi készlet a repository alatti `privát helyi mentési hely`, a független eredeti hashlista a `.venv/backup59403-work-20261202/independent-hashes.json`, a letöltések gyökere a `.venv/PRIVATE_BACKUP-20261202`.

### Izolált restore és validáció

A restore gyökere `privát helyreállítási gyökér`. A 18 végrehajtott szintetikus biztonsági próba PASS. A külön symlink-próbát `WinError 1314` blokkolta. A teljes inventár és mindkét visszaállított üres lockfájl ellenőrzése után egyetlen önálló Windows validátorfolyamat futott, PID `8676`, tényleges exit `0`. Minden feloldott adatútvonal az izolált gyökér alá esett, beleértve a kanonikus HDF5 és split fájlokat.

Az elmentett `cli-command.json` parancsa hordozható változókkal, a rögzített repository-verzió gyökeréből. A tényleges `$restoreRoot` a fenti adatgyökér abszolút útvonala volt. A tényleges jelentés az alábbi 59406 bizonyítékkönyvtár `validator-report.json` fájlja. Új futás csak külön jóváhagyással, új jelentéscélra mehet.

```powershell
& '.\.venv\Scripts\python.exe' -B -m scripts.validate_graph_cache `
    --root $restoreRoot `
    --references 'references/quality_v1.production.json' `
    --cache-dir 'Cache/graphs_v2_quality_v1' `
    --quality-dir 'Cache/splits/quality_v1' `
    --historical-cache-dir 'Cache/graphs_v2' `
    --report-file $newRestoreReport
```

`result=PASS`, `full_cache_accepted=true`. A `quality_content`, `historical_comparison` és `consumer_integration` PASS, a `physical_continuity` elvárt állapota `NOT_REQUESTED`. A stdout pontosan egy teljes JSON-t tartalmazott, szemantikailag egyezően a publikált jelentéssel. Az eredeti E4 az eredeti fizikai példány bizonyítéka maradt.

Train 12 413 gráf / 497 batch, validation 2659 / 107, test 2661 / 107. Összesen 17 733 / 711, ebből migrált 7625 / 305 és generált 10 108 / 406. Batchadat 82 435 321 bájt, teljes quality cache 83 464 445 bájt. A teljes tartalmi statisztika, provenance, split-fingerprint és fogyasztói eredmény mező szerint egyezett az eredeti 59307 jelentéssel. Mind a 7625 migrált gráf metaadatokon kívüli mezője egyezett a történeti példánnyal. Lazy, eager/lazy, LRU, sampler, DataLoader és CPU GalaxyGNN integráció PASS. A `(4, 10)` logits véges volt, a modellparaméterek, bufferek és a CPU RNG megmaradtak.

Restore és első visszaolvasás 28,76 s, CLI 35,51 s, validáció utáni teljes restore-inventár 8,88 s. A letöltött HDF5 előzetes hashművelete 6,06 s, másolása egyidejű hash-ellenőrzéssel 7,71 s. A teljes harness 99,98 s, a validátor mintavételezett RSS-maximuma 464 048 128 bájt. Egyezett mind az 1276 védett bejegyzés, a 75 fizikai Ctrl+C bizonyíték, a 11 letöltés és az 1208 visszaállított fájl. Mind a négy cache-zár újra megszerezhető volt. A korábbi PASS és FAIL bizonyítékok megmaradtak.

### Helyi utóellenőrzési bizonyítékok

Az alábbi útvonalak a repository gyökeréhez relatívak. Az 59405 és 59406 bizonyítékai az eredeti nyolcfájlos Drive-készlet elkészülte után keletkeztek, jelenleg helyben vannak. A helyi letöltések, a restore-példány és a bizonyítékok külön jóváhagyásig megőrzendők.

| Helyi fájl | Méret, bájt | SHA-256 |
|---|---:|---|
| `privát mentési jelentés` | 7 856 | `cac31c20f8d6c70b0eefa934d44fd1cdb866e6373ee2dd57602c9b2f2b969e23` |
| `privát mentési jelentés` | 5 864 | `31b162160d2318ca5add58762c3129df70f829d3e98ed7d5c68ac64136596dd8` |
| `privát helyreállítási bizonyíték` | 13 659 | `5e00826cfbbce485a9013a8593144dd7bdb8e99e593b475708a2da7366bd30b4` |
| `privát validálási bizonyíték` | 120 151 | `636996bbfb4cd1bfc5c0982b343a803a2f20d8f22abfdd606b6ecd5b4e46e216` |
| `privát validálási standard kimenet` | 120 152 | `fa80e066765ce65245a8d9d2eea6b4d1a8c08efe4f8551aeacf567ec0fe0e2f2` |
| `privát validálási hibakimenet` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

A restore a mentés bájt- és funkcionális azonosságát igazolja a rögzített forrásverzióval és a meglévő Python-környezettel. A fizikai fájlazonosság megőrzése az eredeti példány saját bizonyítási szintje. A független E3-hitelesítés, a történeti pixel- és RNG-szintű újraelőállítás, a tiszta Python-újratelepítés, a teljes gép katasztrófa utáni helyreállítása és a modell tanítási teljesítménye kívül esik az igazolt hatókörön. Az RSS-mérés mintavételezett.

## 595. lépés – Véglegesített tréningarchitektúra

| Lépés | Elfogadott eredmény |
|---|---|
| 59501 | Csak olvasási kiindulási audit, 10/10 PASS. Meglévő GalaxyGNN és produkciós cache. A korábbi fogyasztói audit CPU forwardot igazolt. Futtatható osztályozótréning és telepített TensorBoard az auditált környezetben nincs. |
| 59502 | Tréningarchitektúra és elfogadási szerződés terve, 12/12 PASS. |
| 59503 | Architekturális döntések véglegesítése, 12/12 PASS. A PASS a tervezési ellenőrzésekre vonatkozik. |
| 59504 | Dokumentáció és Git-lezárás teljesült. Commit `PRIVATE_HISTORY_REVISION`. |

### Modell és hitelesített adatbelépés

A meglévő `GalaxyGNN` változatlan, 6954 tanulható paraméterrel. A két `GCNConv` 3 → 64 → 64, ReLU aktivációval és `global_mean_pool` aggregációval. A 64 elemű gráfembeddinghez négy metaadat csatlakozik, a 68 → 32 → 10 osztályozófej nyers logitsot ad. A v1 kiindulópont CPU és float32. Szerződés: `x[N,3]`, `edge_index[2,E]`, csúcs–gráf hozzárendelés, `metadata[B,4]`, egész `y[B]` és `logits[B,10]`.

A jóváhagyott B stratégia független, explicit SHA-256-tal rögzített produkciós referenciája `references/quality_v1.production.json`, SHA-256 `b00ac5ee646ba1d0881c579012d000b1599404fe4adbd9a208b1f664ec0903fb`. A kötelező hitelesített preflight ellenőrzi a kanonikus és quality artefaktumokat, a fingerprinteket, a manifestet, a ledgert és a teljes fájlleltárt. A teljes batch-hash preflight opcionális. A test fájlok bájtszintű auditja megengedett.

- Cache miss esetén a hitelesített ledger azonosítja a fájlt és az elvárt méretet, illetve hash-t. Útvonal- és megnyitott handle-azonosság ellenőrzése, útvonal-aliasok, hardlinkek, junctionök és más reparse pointok elutasítása szükséges. A beolvasás felső határa az elvárt méret plusz egy bájt. A méret és SHA-256 ellenőrzése után ugyanazt a bájtpillanatképet kell deszerializálni.
- A teljes adatfogyasztás alatt kooperatív olvasási zár szükséges. Ez a protokollt követő írókkal koordinál. Az azonosság- és bájtellenőrzés külön védi az egyes olvasásokat.
- A tervezett opcionális `batch_loader` bővítési pont megtartja a jelenlegi hívók működését. A fogyasztó az LRU-ban tárolt objektumtól független mintamásolatot kap. A hit, miss, sikeres és sikertelen betöltés külön számláló.

| Split | Gráf | Cache-batch |
|---|---:|---:|
| Train | 12 413 | 497 |
| Validation | 2 659 | 107 |
| Test | 2 661 | 107 |
| Összesen | 17 733 | 711 |

A tárolási batchméret 25. Train alatt a `BatchAwareSampler` explicit seedet és `set_epoch()` hívást kap, validation alatt rögzített a sorrend. Mindkét split teljes pozíciónkénti lefedettségét ellenőrizni kell. A loader `drop_last=False` mellett részleges és egyelemű batcheket is kezel. A tréner train és validation datasetet és loadert hoz létre. A test predikció külön belépési ponton, lezárt run után fut.

Az üres, egybatch-es LRU-ból induló ideális train+validation epoch 15 072 lekéréséből 604 miss (497 + 107) és 14 468 hit adódik, azaz körülbelül 95,99%. Ez számítás. A meleg LRU és a resume eltérő számlálókat adhat, a tényleges tréningsebesség mérésre vár.

### Numerikus motor, metrikák és modellkiválasztás

A tervezett `train_epoch` és `evaluate_split` a batch alakját, dtype-ját, device-át és végességét ellenőrzi. Train módban zero_grad, forward, loss és backward után az aktív paraméterek minden várt gradiensének jelen kell lennie és végesnek kell lennie. A globális L2 gradient normot rögzíteni kell, a clipping opcionális. Optimizer-lépés előtt a gradiensek és a norm, utána a paraméterek és az optimizer állapot végessége kötelező. Global step csak sikeres, ellenőrzött lépés után nő. Sikertelen epoch nem publikálható elfogadottként. Validation eval/no_grad módban a teljes splitet értékeli, változatlan modellállapottal.

A cross-entropy epochnevezője súlyozatlanul a mintaszám, súlyozva a célcímkék súlyainak összege. Az osztálysúly pozitív, véges és kizárólag a train eloszlásából származik. A közös validation mutató súlyozatlan cross-entropy. Az opcionális súlyozott validation objective külön érték. A teljes split 10×10 confusion matrixában a sor a valódi, az oszlop a prediktált osztály, rögzített 0–9 sorrendben. A metrikák accuracy, osztályonkénti precision, recall, F1 és support, a tíz osztály F1-ének átlaga (macro F1), valamint a pozitív valódi supportú osztályok recall-átlaga (balanced accuracy). Nulla nevezőnél az érték nulla, külön érvényességi jelzéssel.

1. Magasabb validation macro F1, a confusion matrix darabszámaiból képzett pontos racionális összehasonlítással.
2. Alacsonyabb súlyozatlan validation cross-entropy, rögzített sorrendben float64-ben aggregálva, véges és kerekítetlen értékkel.
3. Korábbi epoch.

Az early stopping külön javulási horgonyt, `min_delta` értéket és patience számlálót használ. A best checkpoint tie-break miatti cseréje önmagában nem nullázza a patience számlálót. A best, a scheduler és a türelmi állapot validation után frissül, a checkpoint a következő epoch induló állapotát rögzíti.

### Konfiguráció, run és publikáció

- Szigorú UTF-8 JSON, `schema_version=1`, model, data, training, reproducibility, monitoring és output mezőcsoportokkal. Ismeretlen mező, duplikált kulcs és nem véges szám elutasítandó. A feloldott konfiguráció immutable; külön run manifest, provenance, checkpoint, metrikarekord és terminális állapot készül.
- Elkülönített `Runs/` kimeneti gyökér és tervezett `/Runs/` Git-ignore szabály. A gyökér független a védett adatoktól, alias és reparse pont nélkül. Kizárólagos run-zár mellett `CREATED → RUNNING → COMPLETED / INTERRUPTED / FAILED` állapotátmenetek érvényesek.
- Első batch előtt inicializációs checkpoint, `completed_epoch=null`, `next_epoch=0`, `global_step=0`, best kezdetben null. Az epochok nullától indexeltek. Az immutable checkpoint modell-, optimizer-, scheduler-, RNG-, loader- és sampler-állapotot, epoch/global-step, best/patience adatokat, konfigurációt, fingerprinteket és provenance-t tartalmaz. Betöltés előtt méret- és hash-ellenőrzés kell. Tensor- és primitívalapú reprezentáció szükséges, a `weights_only=True` roundtrip kompatibilitását teszttel kell igazolni.
- A checkpoint és az epochrekord előkészítés, flush/sync ahol elérhető, visszaolvasás és hash után felülírás nélkül publikálható. Egy közös, atomikusan cserélt állapotmutató jelöli ki a last, best és elfogadott epochmetrikarekordot. Ez a commitpont. Az immutable rekordlánc alapján a JSONL újraépíthető. Az orphan checkpoint megmarad. A mutatóban tárolt belső hash önmagában kevés a mutató és a checkpoint együttes külső cseréjével szemben.
- A resume explicit, epochhatárról indulhat megszakított vagy külön engedélyezett, diagnosztizált hibás run esetén. V1-ben azonos konfiguráció, adat, forrás és numerikus környezet szükséges. A `KeyboardInterrupt` esetén meg kell kísérelni a terminális állapot mentését, flush-t és lezárást. Hard kill esetén a korábbi érvényes mutató a helyreállítási alap. Áramszünetállóság nincs igazolva.

### Monitorozás és nyitott értékek

A commitált epochrekord az elsődleges adat, a JSONL a tartós metrikatörténet, a CSV származtatott export. A TensorBoard epoch tengelyén commitált loss, accuracy, macro F1, balanced accuracy, recall és confusion matrix jelenhet meg, a global-step tengely batch-telemetriája előzetes. LR, gradient norm, RSS, RAM, throughput, ETA és az LRU számlálói is naplózhatók. Resume-próbálkozásonként külön eseménykönyvtár készül, a kiszolgálás alapértelmezése localhost. Opcionális monitorhibánál jelzett degradáció kezelhető. Kötelező monitor vagy elsődleges tárolás hibája leállítja a futást a korábbi hiteles állapot megőrzésével.

Nyitott a learning rate, weight decay, Adam vagy AdamW, scheduler, gradient clipping, loader-batchméret, CPU thread-szám, epochlimit, early stopping min_delta és patience, osztálysúlyozási stratégia, TensorBoard naplózási gyakoriság és checkpoint retention. A fenti szerződés elfogadott terv. Tréningsebesség, prediktív teljesítmény, TensorBoard és resume működése a későbbi futtatásokkal igazolandó. [Megvalósítási sorrend](ROADMAP.md#modell-tanítása-és-értékelése)

## 596. lépés – Hitelesített tréningadat-infrastruktúra

Az 59601 audit, az 59602 preflight, az 59603 batch-loader, az 59604 lazy dataset és LRU, az 59605 loader és lefedettség, az 59606 integrációs ellenőrzés és az 59607 produkciós adatfogyasztás elfogadva. Az 59608 dokumentációs és helyi Git-lezárással az 596 teljesült. A következő lépés az 597. Az egyszerűsített ellenőrzési szintek az 59607-től érvényesek. [Munkamódszer](../AGENTS.md#ellenőrzési-szintek-az-59607-től)

### Megvalósított szerződés

- A [TrainingData.py](../Source/TrainingData.py) immutable `TrainingDataSpec(root, references, reference_sha256, cache_dir, quality_dir, full_batch_hash=False)` konfigurációt fogad. A gyökér és az útvonalak `Path` típusúak. A cache és quality útvonal alapértéke `Cache/graphs_v2_quality_v1` és `Cache/splits/quality_v1`. A kötelező, független referencia SHA-256 értéke 64 kisbetűs hex karakter. Az `open_training_data(spec)` a JSON-feldolgozás előtt hitelesíti a feldolgozandó bájtpillanatképet. A produkciós referenciát és digestjét a 593 referencialeltára rögzíti.
- A preflight hitelesíti a kanonikus HDF5-öt és artefaktumait, a quality artefaktumokat, a manifestet és a ledgert, valamint ellenőrzi a configokat, fingerprinteket, provenance-t és a fájlleltárt. Egy adott kontextusban a HDF5 teljes SHA-256 számítása egyszer történik. A címke és nyers metaadat ugyanabból a HDF5-handle-ből származik. Az alapértelmezett inventory mód a gráfbatch-ek típusát, fizikai azonosságát és méretét vizsgálja, tartalmi olvasás nélkül. Az opcionális teljes batch-hash mód streaming ellenőrzést végez mindhárom splitre, gráf-deszerializáció nélkül.
- A `TrainingDataContext` a teljes kontextus alatt tartja a meglévő quality cache `_runs/writer.lock` Windows bájttartományzárát és a HDF5-handle-t. A kooperatív, nem blokkoló zár az azonos protokollt követő folyamatokat koordinálja. A külső módosítások ellen a betöltő külön útvonal-, handle-, fizikai azonossági és hash-ellenőrzést végez. A kontextus lezárása megszünteti az aktív hozzáférést. Az immutable `summary` továbbra is olvasható, a `split_data(split)` aktív állapotban a train vagy validation indexek, címkék és metaadatok másolatát adja. A `split_config(split)` és `batch_records` immutable adminisztratív nézet.
- Az `AuthenticatedBatchLoader(context).load(split, batch_id)` csak train és validation esetén működik. A hitelesített ledger alapján legfeljebb az elvárt méret plusz egy bájtot kér. A lezárt fájlhandle után ugyanaz az ellenőrzött snapshot jut a CPU PyG deszerializálóhoz, a megbízható helyi `weights_only=False` szerződéssel. A teljes batch tartalmi validációja megelőzi a visszaadást.
- A `make_training_dataset(context, split, *, max_cached_batches=1)` az aktív, hitelesített configból készít lazy `CachedGalaxyDataset` példányt. Cache missnél a splithez kötött hitelesített loader fut. Egy sikertelen miss megőrzi a korábbi LRU-tartalmat és sorrendet. A dataset minden sikeres lekérésnél független gráfmásolatot ad. A `cache_stats` immutable pillanatkép mezői `hits`, `misses`, `successful_loads`, `failed_loads`.
- A [TrainingLoaders.py](../Source/TrainingLoaders.py) immutable `TrainingLoaderConfig` alapértékei `train_batch_size=4`, `validation_batch_size=4`, `sampler_seed=42`, `generator_seed=42`, `train_lru_capacity=1` és `validation_lru_capacity=1`. A `make_training_loaders(context, config=TrainingLoaderConfig())` egy `TrainingLoaders` objektumot ad két lazy PyG loaderrel, `num_workers=0`, `drop_last=False`, `pin_memory=False`, `shuffle=False` beállítással. A train a `BatchAwareSampler.set_epoch(epoch)` hívást az iteráció előtt végzi, a validation szekvenciális. A train és validation CPU-generátor külön állapotú, a seed a konfigurációs érték, illetve az érték plusz egy. A `generator_state(split)` állapotmásolatot és a `cache_stats(split)` splitenkénti pillanatképet ad. A generator-state visszaállítása, checkpoint és resume a későbbi munkacsomagok része.
- A `train_epoch(epoch)` és `validation_epoch()` kontextus egy `EpochPass` iterátort ad. A `DeliveredBatch.graphs` a PyG batch, a `samples` az immutable split-, pozíció- és globálisindex-adatok tuple-je. A feldolgozás után `accept(batch)` hívandó. A tracker csak az aktuális átadást fogadja el egyszer, az azonosítók teljes ellenőrzése után. A következő iterációs lépés lejáratja az el nem fogadott átadást. A `finish()` kimerített iterator és teljes elfogadott lefedettség esetén sikeres. Egy splithez egyszerre egy menet aktív. A lezárt kontextusban új menet és meglévő iterator további fogyasztása is tiltott. A `coverage` és `cache_activity` külön eredmény. A tréningútvonal csak train és validation datasetet és loadert hoz létre. A test adminisztratív integritásának ellenőrzése megengedett.

### Elfogadott tesztek és helyi bizonyítékok

- **59605 teljes regresszió:** 1045 gyűjtött, 1042 sikeres, 3 skip, 0 hiba, 221 warning, 719,90 s, exit 0.
- **59606:** 14/14 PASS. Kilenc integritási, 13 lefedettségi és fogyasztói, 22 injektált kivételpróba, hét Windows folyamatközi zárellenőrzés az A–G mátrixban, nyolc valódi hard kill és hat fizikai Ctrl+C, utóbbiaknál exit 130. A fizikai próbák a dokumentált várakozási pontokon történtek. A snapshotnál a handle már nyitva volt és az olvasás még nem kezdődött meg. A validation próba a gráfvalidáció belépési pontján várt. A venv-indító és az interpreter eltérő PID-jét közvetlen interpreterindítással kezelték. A közös fixture miatt ütköző ismétlőpróba elkülönített fixture-ön sikerült. Az első próbák naplói megmaradtak.
- **59606 kapcsolódó regresszió:** 179 gyűjtött, 177 sikeres, 2 skip, 0 hiba, 1 warning, 158,91 s, exit 0. A symlink-próbák a Windows `WinError 1314` jogosultsági korlátja miatt maradtak ki.

A következő, repository-gyökérhez relatív bizonyítékok helyi, Git által ignorált `.venv` könyvtárakban vannak.

| 59606 fájl a `.venv/PRIVATE_EVIDENCE/` alatt | Bájt | SHA-256 |
|---|---:|---|
| `report-3e98d1d8abd242f98ee7aa7b591de8b2.json` | 408394 | `33a991618d23b35e79333f443d309666482537ae5c1b16d1936ce673a1d4c42d` |
| `evidence-inventory-3e98d1d8abd242f98ee7aa7b591de8b2.json` | 149345 | `1b81f7911950983ac72a818aeccb73e17788086ddc21d4f36eaaa20fe84cdd76` |
| `final-physical-verification.json` | 20537 | `69c150439fd6c666e29a5678134300de90ea9e3a457b080b7db1e8cf3d053738` |

### 59607 produkciós adatfogyasztás

**8/8 PASS, exit 0.** A train epoch 0 és a validation egy olvasási kontextusban futott. Mindkét loader batchmérete 4, sampler és generator seed 42, splitenként 1 LRU batch, workers 0, drop last és pin memory kikapcsolva. Az inventory-alapú preflight `full_batch_hash=False` mellett futott. Python 3.13.7, PyTorch 2.15.0+cpu, PyG 2.8.1, Torch CPU/interop szálak 8/8.

| Mutató | Train | Validation | Összesen |
|---|---:|---:|---:|
| Elfogadott egyedi minták | 12413 | 2659 | 15072 |
| Elfogadott DataLoader-batchek | 3104 | 665 | 3769 |
| Cache miss és sikeres hitelesített load | 497 | 107 | 604 |
| Cache hit | 11916 | 2552 | 14468 |
| Sikertelen betöltés | 0 | 0 | 0 |
| Utolsó DataLoader-batch elemszáma | 1 | 3 | — |
| Fogyasztási idő (s) | 14,84 | 3,23 | 18,06 |
| Gráf/s | 836,73 | 824,14 | — |

Az összesített cache-találati arány 95,99%. Mindkét `finish()` teljes lefedettséget adott, 0 hiányzó és 0 duplikált mintával. A test batch fájlmegnyitások és gráf-deszerializációk száma 0. A preflight 10,62 s, a loader-konstrukció 1,41 ms, a teljes mérés 41,20 s. A mintavételezett maximális RSS 442,11 MiB, az induláskori és a minimális elérhető RAM 7,13, illetve 6,84 GiB. A mérés az adatfogyasztást és a fogyasztói ellenőrzéseket méri. A tanítási benchmark a 601 feladata. A közvetlenül érintett produkciós fájlok fizikai inventárja egyezett, a zár a kontextus alatt foglalt, a lezárás után újra megszerezhető volt.

| Split | Mintasorrend SHA-256 | Osztályeloszlás 0–9 |
|---|---|---|
| Train | `2f1fff151a599b94d850e2f8b560dc38948b41aace1130648ee04e525ef97506` | 757, 1297, 1851, 1419, 234, 1430, 1279, 1839, 996, 1311 |
| Validation | `e77697918d483727c16417dc7732689e96e8ed9b429b83e5cf7f88a5c0b13204` | 162, 278, 397, 304, 50, 306, 274, 394, 213, 281 |

A mintasorrend digestje little-endian uint64 `(splitpozíció, globális index)` párokból készült.

| 59607 fájl a `.venv/PRIVATE_EVIDENCE/` alatt | Bájt | SHA-256 |
|---|---:|---|
| `result.json` | 5290 | `bd7d620ee76c95b2911e44f30219d8f50e6895edb539460c2e75ae7ee1418288` |
| `consume.py` | 13780 | `9c413cbfb9c4d87117f6fd716fb3650a2a743e08275f1e75418a3f1d322612f9` |
| `console.log` | 8584 | `950af69a880caf4d17b0a795af24636694fca38be417d1a99ef5c8a2d3f7b094` |
| `inventory-before.json` és `inventory-after.json` | egyenként 151097 | `99f48960262ecd8f6cf25ec477f0433fb1ca54572f650620a09f7f29db618f29` |
| `evidence.json` | 1260 | `37c31445e800686320f2c12e576bdfe91a1d5b38e5bcac2af42e7edd0806e930` |

A tréningmotor az 597-ben, a TensorBoard-monitorozás az 598-ban lezárult. A tréning CLI szerződését az 599 lezárása rögzíti.

## 597. lépés – Ellenőrzött tréningmotor

Az 59701 rögzítette az interfészeket és az elfogadási feltételeket. Az 59702 a losst és a metrikákat, az 59703 az Adam optimizert és a numerikus ellenőrzéseket, az 59704 a train epochot, az 59705 a validation értékelést valósította meg. Az 59706 szintetikus rendszerintegrációja és az 59707 teljes B szintű ellenőrzése sikeres. Az 59708 a dokumentációs lezárás.

### Publikus API és numerikus szerződés

A [TrainingEngine](../Source/TrainingEngine.py) a változatlan, 6954 tanítható paraméteres GalaxyGNN-t CPU-n, `float32` modellparaméterekkel és bemenetekkel használja. A gráf node feature alakja `(N, 3)`, a metaadaté `(B, 4)`, a címke `long` típusú `(B,)`, értéktartománya 0–9. A motor ellenőrzi a batch gráf- és élindexeit, a mintaszámot és azt, hogy minden gráfhoz tartozik node. Egyetlen mintából álló batch is érvényes. A CE nyers, véges CPU `float32` `(B, 10)` logitsból számolódik.

| API | Mezők és szerződés |
|---|---|
| `LossSpec(class_weights: tuple[float, ...] \| None = None)` | A baseline súlyozatlan. A megadott tuple tíz pozitív, véges értéket tartalmaz, amelyek `float32`-re konvertálva is pozitívak és végesek. A train eredet biztosítása a hívó felelőssége. |
| `BatchLossStats` | `cross_entropies: tuple[float, ...]`, `target_weights: tuple[float, ...] \| None`, mintasorrendben. |
| `compute_batch_loss(logits: Tensor, labels: Tensor, spec: LossSpec = LossSpec()) -> BatchLoss` | A `BatchLoss` mezői `objective: Tensor` és `stats: BatchLossStats`. Az objective differenciálható, a mintastatisztikák leválasztottak. |
| `LossAggregator(spec: LossSpec = LossSpec())` | `update(stats: BatchLossStats) -> None`, `result() -> LossResult`. Az elfogadott minták sorrendjében, 64 bites lebegőpontos pontossággal összesít. |
| `LossResult` | `cross_entropy: LossTotal`, `weighted_objective: LossTotal \| None`. A `LossTotal` mezői `numerator: float`, `denominator: float`, a `value: float` tulajdonság a hányados. A CE számlálója a mintánkénti CE-k összege, nevezője a mintaszám. A súlyozott összeg nevezője a targetekhez tartozó súlyok összege. |
| `ClassificationAggregator()` | `update(logits: Tensor, labels: Tensor) -> None`, `update_predictions(predictions: Tensor, labels: Tensor) -> None`, `result() -> ClassificationMetrics`. A címke és az argmax-predikció párok egész számlálóit összesíti. |
| `ClassificationMetrics` | `confusion_matrix: tuple[tuple[int, ...], ...]`, `accuracy: MetricValue`, `per_class: tuple[ClassMetrics, ...]`, `macro_f1: MetricValue`, `balanced_accuracy: MetricValue`. A 10×10 mátrix sora a valódi, oszlopa a prediktált osztály. |
| `AdamConfig(lr: float, eps: float = 1e-8, weight_decay: float = 0.0, betas: tuple[float, float] = (0.9, 0.999))` | Explicit, pozitív és véges `lr` és `eps`, nemnegatív véges `weight_decay`, két véges `beta` a [0, 1) tartományban. A validált számokat Python `float` típusra alakítja. |
| `make_adam(model, config: AdamConfig) -> Adam` | Véges, sűrű CPU `float32` modellparamétereket ellenőriz, és az Adamnek csak a trainable paramétereket adja át. |
| `validate_optimizer_parameters(model, optimizer)` | A név–paraméter párok tuple-jét adja vissza. Objektumazonosság alapján ellenőrzi a legalább egy trainable paramétert és a pontos lefedettséget. A hiányzó, idegen, duplikált vagy fagyasztott optimizerparaméter hibát okoz. |
| `prepare_gradients(model, optimizer, *, max_grad_norm=None) -> float` | Minden aktív paraméterhez jelen lévő, sűrű, azonos alakú, dtype-ú és device-ú, véges gradient szükséges. A nulla gradient érvényes. A globális L2 norma `float64` akkumulációval készül. Pozitív véges küszöb fölött közös tényezővel skáláz, és újra ellenőrzi a gradienseket és a normát. A visszatérési érték a clipping előtti norma. |
| `validate_optimizer_step(model, optimizer)` | A sikeresen visszatért lépés után ellenőrzi a modellparamétereket, az Adam-csoportok numerikus konfigurációját és a beágyazott lebegőpontos állapotot, ideértve a `step`, `exp_avg` és `exp_avg_sq` mezőket. |
| `SplitResult` | `split: str`, `coverage: Coverage`, `cache_activity: CacheActivity`, `loss: LossResult`, `metrics: ClassificationMetrics`. Az `accepted_samples` és `accepted_batches` egész tulajdonságok a lefedettségből származnak. |
| `EpochResult` | `epoch`, `initial_global_step`, `next_global_step` és `optimizer_steps` típusa `int`. A `train` mező `SplitResult`. A `grad_norm_last`, `grad_norm_mean` és `grad_norm_max` clipping előtti `float` értékek. |

A `ClassMetrics` mezői `precision`, `recall` és `f1` (`MetricValue`), valamint `support: int`. A `MetricValue` mezői `value: float` és `valid: bool`. Nulla nevező esetén az érték 0 és az érvényességi jelző hamis. Az accuracy a helyes predikciók aránya, a macro F1 mind a tíz osztály F1-ének átlaga, a balanced accuracy a ténylegesen jelen lévő valódi osztályok recall-átlaga. Az eredményrekordok és a leválasztott statisztikák változtathatatlanok. A `BatchLoss.objective` ennek részeként továbbra is autogradot használó tenzor.

```python
train_epoch(
    model: nn.Module, loader: TrainingLoaders, optimizer: Optimizer,
    loss_spec: LossSpec, device: torch.device, epoch: int, global_step: int,
    *, max_grad_norm: float | None = None,
) -> EpochResult

evaluate_split(
    model: nn.Module, loader: TrainingLoaders,
    loss_spec: LossSpec, device: torch.device,
) -> SplitResult
```

A hívó kezeli a modell, az optimizer és a hitelesített adatkontextus életciklusát. A train módot a motor állítja be. A batch ellenőrzése után a forward, loss, backward, gradient-ellenőrzés és optimizerlépés következik. A motor az utóellenőrzés után fogadja el az eredeti deliveryt, az aggregáció a súlyfrissítés előtti forward alapján történik. Az `epoch` és `global_step` nemnegatív egész, a következő `global_step` az induló érték és a sikeresen elfogadott train batchek számának összege. A train és validation az eredeti batchet a következő iteratorlépés előtt fogadja el. Sikeres eredményhez kimerített iterator, sikeres `finish()`, teljes, egyedi lefedettség és egyező számlálók szükségesek.

A validation `eval` módban, `torch.no_grad()` alatt fut. A kezdeti és záró állapotot független pillanatképpel ellenőrzi minden regisztrált paraméterre és bufferre, a nem perzisztens bufferekre is. A modell `eval` módban marad, a következő train epoch visszaállítja a train módot. A validationnek nincs optimizer- vagy global-step művelete, a gradienseket érintetlenül hagyja. A prediktív útvonal csak train és validation splitet használ. A preflight adminisztratív test-inventory ellenőrzése megengedett.

A hiba és a `KeyboardInterrupt` továbbterjed, a menet lezárul, és nincs sikeres epocheredmény. A cleanup során fellépő másodlagos hiba mellett az eredeti kivétel megmarad. Egy már végrehajtott optimizerlépés után a memóriabeli állapot módosult maradhat. Az automatikus rollback és a tartós helyreállítás az 599-hez tartozik.

### 59706 szintetikus rendszerintegráció

A fixture 8 soros HDF5-ből, kanonikus és quality split/preprocessing artefaktumokból, quality manifestből, batch ledgerből és független SHA-256 referenciából állt. A V2 cache 6 quality gráfot tárolt 4 batchben. A train 3 gráfot kapott két tárolási batchből, a validation 1 gráfot egy batchből, a test 2 gráfot egy batchből. A valódi preflight, hitelesített batch-loader, dataset, LRU és DataLoader két teljes train és validation epochot szolgált ki ugyanannak a GalaxyGNN-nek és Adam optimizernek. A train loader mindkét epochban 2 és 1 mintás batchet adott. A `global_step` 5 → 7 → 9 volt.

Az A konfiguráció súlyozatlan, clipping nélkül. A B konfiguráció szintetikus train címkékből képzett `1 / (darabszám + 1)` súlyokat és 0,05 clippingküszöböt használt. Az A futásban 2544 paraméterérték változott, a maximális abszolút eltérés 0,040066. A B futásban 2551 érték változott, a maximum 0,040110 volt.

| Konfiguráció | Epoch | Split | Minta / batch | Global step | CE | Súlyozott objective | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | train | 3 / 2 | 5 → 7 | 2,188314 | — | 0 | 0 | 0 |
| A | 0 | validation | 1 / 1 | 7 → 7 | 2,471474 | — | 0 | 0 | 0 |
| A | 1 | train | 3 / 2 | 7 → 9 | 1,953691 | — | 1 | 0,300000 | 1 |
| A | 1 | validation | 1 / 1 | 9 → 9 | 2,539926 | — | 0 | 0 | 0 |
| B | 0 | train | 3 / 2 | 5 → 7 | 2,188319 | 2,188319 | 0 | 0 | 0 |
| B | 0 | validation | 1 / 1 | 7 → 7 | 2,471020 | 2,471020 | 0 | 0 | 0 |
| B | 1 | train | 3 / 2 | 7 → 9 | 1,953384 | 1,953384 | 0,666667 | 0,166667 | 0,666667 |
| B | 1 | validation | 1 / 1 | 9 → 9 | 2,539575 | 2,539575 | 0 | 0 | 0 |

Az aggregált súlyozott és súlyozatlan loss a B konfigurációban ugyanazt az értéket adta, mert a train targetek súlya megegyezett, a validation pedig egyetlen mintából állt. A külön számlálók és nevezők ellenőrzése sikerült. Ezek a metrikák kizárólag a szintetikus fixture-re vonatkoznak.

Mind a nyolc menet teljes lefedettséggel zárult, a confusion matrix és a support összege egyezett az elfogadott mintaszámmal. A validation megőrizte a modellparamétereket, buffereket, meglévő gradienseket és az Adam-állapotot. Az egyszálas friss ismétlésekben a mintasorrend, a lépések, a numerikus eredmények és a modell- és Adam-tenzorok pontosan egyeztek. A `full_batch_hash=False` próba kizárta a test datasetet, loadert, gráfdeszerializációt és prediktív feldolgozást. A train epochonként egy cache-találatot és két sikeres betöltést adott, a validation az első epochban egy betöltést, a másodikban egy találatot. A még nem cache-elt train batch hash-hibája, a nem véges logits és az injektált validation `KeyboardInterrupt` megszakította az érintett menetet, sikeres eredmény nélkül. A writer lock a kontextus lezárása után mindhárom esetben újra megszerezhető volt. A sikeres futásokban 28 szintetikus bemeneti fájl mérete és SHA-256 értéke egyezett.

### 59707 teljes regresszió és bizonyítékok

Python 3.13.7 és pytest 9.2.0 alatt 1259 teszt gyűlt össze, 1256 sikeres, 3 skip, 0 failed, 0 error, 0 xfailed és 0 xpassed eredménnyel. A pytest-futásidő 763,01 s, a teljes eltelt idő 765,24 s, az exit code 0. Mind a 214 tréningmotor-teszt sikeres (45 loss/metrika, 70 optimizer, 58 train, 36 validation, 5 rendszerintegráció). Az 59605-höz képest 214-gyel nőtt a begyűjtött és sikeres tesztek száma. A három skip oka továbbra is a Windows szimbolikuslink-létrehozási jogosultsága (`WinError 1314`).

A 375 figyelmeztetésből 1 a PyTorch `torch.jit.script` kivezetéséről, 374 a PyG `typing._eval_type` hívásáról szólt. A 154 új előfordulás a már ismert PyG kategóriába esett. Ez jövőbeli Python 3.15-kompatibilitási kérdés, a jelenlegi futás sikeres. A célzott diff az 596 lezárásától az 59707-ig hat új követett fájlt mutatott, összesen +2136 / −0 sorral. A GalaxyGNN architektúrája és az adatbetöltési, illetve hitelesítési infrastruktúra Git-objektumai egyeztek.

A helyi bizonyítékkönyvtárak `.venv/PRIVATE_EVIDENCE/` és `.venv/PRIVATE_EVIDENCE/`. A fenti szintetikus mérések az 59706-ból származnak. Az 59708 során az inventár és a hivatkozott fájlok mérete és SHA-256 értéke egyezett a korábban rögzített értékekkel.

| Lépés és fájl | Bájt | SHA-256 |
|---|---:|---|
| 59706 `integration-results.json` | 12860 | `35d71e7c35190bc61ca3e94dcd62150f211eabb0cd29c65f1bbe3828a629cd9b` |
| 59707 `pytest.log` | 11662 | `1a569069e6cb633124b696e06d8063ce70cdebb3d422740df07c37cd613fe9cf` |
| 59707 `execution.json` | 660 | `9237b94585ce762ecca8abfba48b28c5c13cf45302bfa2be743828a3b5ffa1a9` |
| 59707 `summary.json` | 2860 | `0c1a1fd1ed4915ea9863fa50fac82e4be84a5f4e99681f71ef830c1f061ada50` |
| 59707 `warnings-and-skips.json` | 3163 | `fc93afedbf9b17467d95703d098a74a117a19bc02a68fc921d2c2ac2e6ef1dea` |
| 59707 `change-review.json` | 5421 | `af4fc0199b769e762844f0167ed6f74b8acf7b022aeeeffd14a5c9ec5271d9f9` |
| 59707 `evidence-inventory.json` | 1192 | `60c63d1b2b2e8961e7b4a9fa54384f4e0b368e699227a6b24cef07a91cf4d2d6` |

Az 598 monitorozás az erre épülő következő lépésben lezárult. A produkciós hyperparaméterek és osztálysúlyozási stratégia, a tanítási sebesség és memóriaigény, a többszálas és checkpoint-resume reprodukálhatóság, valamint a produkciós modellpontosság külön ellenőrzésre vár.

## 598. lépés – Ellenőrzött tréningmonitorozás

Az 59801 read-only audit és API-terv az 59503-ban elfogadott commitponttervre épült. Az 59802 ellenőrzött PyPI wheel-készletből telepítette a TensorBoard 2.22.0-t, a 73 meglévő csomagverzió megőrzésével. Mind az izolált, mind a projektkörnyezetben sikerült a `pip check`, a `SummaryWriter` és az `EventAccumulator` importja, a scalar- és kép-visszaolvasás és az Agg renderelés. A függőségek és az offline eljárás a környezeti dokumentumban szerepelnek. [Környezet](ENVIRONMENT_SETUP.md#tensorboard-kompatibilitás-és-helyi-megjelenítés)

### 59803 metrikarekord és export

A fagyasztott `EpochMetrics` v1 rekord az azonosítókat, az epoch és global step számlálóit, a két split teljes loss- és osztálymetrikáit, confusion matrixait, lefedettségét, cache-aktivitását, gradient normáit és runtime-ját őrzi. Az RSS-maximum a felvett minták maximuma. A szigorú séma ellenőrzi a pontos mezőket és típusokat, a véges számokat, a számlálók, metrikák és mátrix konzisztenciáját. A kanonikus kódolás rendezett kulcsú, kompakt UTF-8 JSON BOM és záró LF nélkül. A dekóder elutasítja a duplikált kulcsokat és a JSON után következő további tartalmat.

```python
build_epoch_metrics(
    train: EpochResult, validation: SplitResult, *,
    run_id: str, attempt_id: str, runtime: EpochRuntime,
) -> EpochMetrics
encode_epoch_metrics(record: EpochMetrics) -> bytes
decode_epoch_metrics(payload: bytes) -> EpochMetrics
AcceptedEpochEvent(record: EpochMetrics, record_sha256: str, commit_id: str)
rebuild_metrics_exports(
    events: Iterable[AcceptedEpochEvent], *, jsonl_path: Path, csv_path: Path,
) -> None
```

Az `AcceptedEpochEvent` ellenőrzi a rekord kanonikus SHA-256 értékét. Az 59807 ezt szintetikus commitazonosítókkal próbálta. A teljes train és validation menetekből előállított `EpochMetrics` még előkészített rekord. Az autoritatív elfogadás az 599 checkpoint-commit mutatójához tartozik.

Az explicit elfogadott eseménysor exportja egy teljes rekordot ír JSONL soronként, és egy sort epochonként a rögzített `CSV_COLUMNS` szerinti CSV-be. Mindkét export LF sorvéget használ. Az export egymást követő epochokat és folytonos global stepet követel, több attemptet támogat, és az azonos közvetlen ismétlést egyszer írja ki. Mindkét ideiglenes fájl elkészül a publikálás előtt, a két csere fájlonként atomi. Ha a második csere hibázik, az elfogadott láncból mindkét nézet újraépíthető. A későbbi elsődleges állapot a commitált lánc. [Metrikaséma és CSV-oszlopok](../Source/TrainingMetrics.py)

### 59804–06 monitor, observer és élő telemetria

```python
MonitorConfig(
    mode: TensorBoardMode = TensorBoardMode.OPTIONAL,
    max_queue: int = 10, flush_secs: int = 30, batch_every: int = 25,
    progress_seconds: float = 5.0, memory_seconds: float = 5.0,
    console_progress: bool = True,
)
open_run_monitor(
    run_dir: Path, *, run_id: str, attempt_id: str, config: MonitorConfig,
) -> ContextManager[RunMonitor]
RunMonitor.measure_epoch(self, epoch: int) -> ContextManager[EpochMeasurement]
RunMonitor.begin_split(
    self, split: Literal["train", "validation"], *, expected_samples: int,
    expected_batches: int,
) -> ContextManager[SplitMonitor]
SplitMonitor.observe(self, event: BatchTelemetry) -> None
SplitMonitor.finish(self, result: SplitResult) -> None
RunMonitor.publish_accepted_epoch(self, event: AcceptedEpochEvent) -> None
RunMonitor.flush(self) -> None
RunMonitor.close(self) -> None
```

A `train_epoch` és az `evaluate_split` opcionális keyword-only `observer: BatchObserver | None = None` paramétert kapott. A `BatchObserver` típusa `Callable[[BatchTelemetry], None]`. Az immutable, tenzormentes esemény a splitet, epochot, global stepet, batch sorszámot, batch mintaszámot, elvárt batchszámot, `Coverage`-ot, objective-et, CE-t, opcionális súlyozott objective-et, clipping előtti normát és a `step()` előtt kiolvasott csoportonkénti LR-t tartalmazza. A train értesítése a numerikusan ellenőrzött optimizerlépés, a coverage-elfogadás és az aggregálás után, a következő batch előtt fut. A validation epochkontextusát a monitor adja, optimizerstep, gradient norm és LR nélkül.

Az aktív split a teljes engine-eredményt a `finish()` hívásnál egyezteti a megfigyelt lefedettséggel. A külső monoton epochablak a splitközi időt is lefedi. A throughput az elfogadott minták száma osztva az eltelt idővel. A split ETA a hátralévő minták és a mért sebesség hányadosából becsülhető. A `psutil` process RSS-t és elérhető RAM-ot mér bájtban. A konzolos progress és memóriafigyelés időközös, a TensorBoard batch-nézet az első, minden N-edik és az utolsó teljes train batch pontját adja. Hiányzó méréshez hiányzó érték tartozik. A mérési alapértékek produkciós benchmarkra várnak.

A meglévő run gyökerén belül minden új attempt saját `attempts/<attempt_id>/console.log` fájlt és aktív writer esetén `tensorboard/` alkönyvtárat kap. A Disabled mód eseménykönyvtár nélkül validálja az elfogadott eseményeket. Az Optional writerhiba jelzett degradációhoz vezet, a progress és runtime-mérés folytatódhat. A Required writerhiba és a megszakítás továbbterjed. Az async writer hibájánál részleges eventmaradvány lehetséges. Az eventfájlok származtatott nézetek.

| Tengely | Tényleges tagok |
|---|---|
| Elfogadott epoch, `epoch/{train,validation}/` | `loss/objective`, `loss/cross_entropy`, opcionális `loss/weighted_objective`, `metrics/{accuracy,macro_f1,balanced_accuracy,confusion_matrix}`, érvényes `metrics/recall/class_0` … `class_9`, `runtime/{seconds,samples_per_second}`, `cache/{hits,misses,successful_loads,failed_loads,hit_ratio}`, `coverage/{samples,batches}` |
| Elfogadott epoch, közös | `epoch/train/grad_norm/{last,mean,max}`, `epoch/runtime/{seconds,sampled_max_rss_bytes}` |
| Provisional global step | `step/train/{loss,cross_entropy,weighted_objective,gradient_norm}`, `step/optimizer/lr/group_<n>`, `step/runtime/{samples_per_second,eta_seconds,rss_sampled_bytes,available_ram_bytes}` |

Az epoch-tag stepje az epoch indexe. A confusion matrix képen a sorok a valódi, az oszlopok a prediktált osztályokat jelölik. A provisional batch-adat a sikeres optimizerlépés global stepjét használja, és kívül marad az elfogadott epoch exportján. A monitor önmagában nem hajt végre tartós elfogadást. [Monitor API és tagek](../Source/TrainingRun.py)

### 59807 szintetikus rendszerintegráció

A fixture 11 HDF5-sorból, 9 quality gráfból és 5 tárolási batchből állt. A train 5 mintát kapott `2, 2, 1` méretű batchekben, a validation 2 mintát egy batchben. A két test mintát csak adminisztratív ellenőrzés érintette. Mindkét loss-konfiguráció két teljes epochot futott observer nélkül, Disabled és Required módban. A 6954 paraméteres GalaxyGNN és az Adam állapota, a mintasorrend, a tudományos eredmények, lefedettség, cache-aktivitás és clipping előtti normák pontosan egyeztek. A `global_step` 7 → 10 → 13 volt. A Python, NumPy és Torch CPU RNG és a Torch szálbeállítása megmaradt.

A trainből származó két eltérő target-súlyt a train és validation is használta. A súlyozatlan konfiguráció train CE-je 2,146120 és 1,664161, validation CE-je 1,890179 és 1,304215 volt. A súlyozott konfiguráció train objective-je 2,143182 és 1,676281, validation objective-je 1,868181 és 1,254783 volt. A Required teljes epochidők 61,7–74,9 ms közöttiek, a mintavételezett maximális RSS 453 595 136–465 866 752 bájt között volt. Ezek szintetikus mérések.

A valós TensorBoard visszaolvasás igazolta a 8–13 provisional global stepeket, a 0 és 1 elfogadott epochot és a két split dekódolható mátrixképeit. A rekordhash, a bájtazonos export-újraépítés és a több attempt elkülönítése sikeres volt. Optional batch writerhiba után a tudományos eredmény és az export megmaradt, Required hibánál az eredeti kivétel továbbterjedt. Injektált `KeyboardInterrupt` után az előző epoch exportja változatlan volt, a megszakított epoch provisional pontja megmaradt. Az elfogadott rekord TensorBoard-publikálási hibát követően is exportálható maradt. Mind a 20 szintetikus bemeneti fájl mérete és SHA-256 értéke egyezett, a writer lock felszabadult.

### 59808–09 regresszió, bizonyítékok és lezárás

Az 59808 teljes regressziója a `PRIVATE_HISTORY_REVISION` commiton futott Python 3.13.7 és pytest 9.2.0 alatt. 1458 teszt gyűlt össze, 1455 sikeres, 3 skip, 0 failed, 0 error, 0 xfailed és 0 xpassed eredménnyel. A pytest-futásidő 780,02 s, a teljes eltelt idő 781,96 s, az exit code 0. Mind a 413 tréningmotor- és monitorozási teszt sikeres, beleértve a hét 59807 próbát. Az 59707-hez képest 199-cel több teszt futott sikeresen. A három skip oka változatlanul a Windows szimbolikuslink-létrehozási jogosultsága (`WinError 1314`). A 639 figyelmeztetésből 1 az ismert PyTorch `torch.jit.script`, 638 a PyG `typing._eval_type` kategóriába tartozott. A 264 új előfordulást az 59807 modul adta ugyanabban a PyG kategóriában.

Az 597 lezárása óta a kumulatív implementációs diff 10 fájl, +3031 / −12 sor. A commitlánc, a függőséglista és a célzott bizonyítékok ellenőrzése sikeres. A következő táblázat a fontos helyi bizonyítékokat rögzíti.

| Helyi fájl | Bájt | SHA-256 |
|---|---:|---|
| `.venv/PRIVATE_EVIDENCE/wheel-inventory.json` | 2728 | `afe1023ee61cd9c78f476ff35b44c256846d48f768c39084eef8709625c9d71c` |
| `.venv/PRIVATE_EVIDENCE/project-compatibility.json` | 1218 | `69dd1bd3d60811f91fb196d0d90e445d8ab301338684517fb2596e9af4b3d399` |
| `.venv/PRIVATE_EVIDENCE/pytest-summary.json` | 697 | `efba19bf878f8f2c07ff31a03cd7c6e03331f92c3424a1826ef335d9739b2ae6` |
| `.venv/PRIVATE_EVIDENCE/pytest-summary.json` | 734 | `aad08bcb60237794ecb9991d132c35bfaf9037b444ffa12c7f177dc08c4dad47` |
| `.venv/PRIVATE_EVIDENCE/pytest-summary.json` | 822 | `c9a4dc3c79df3c25d8df2b22409f11ea1d3136d521ff90df7d2c9e9988fadee6` |
| `.venv/PRIVATE_EVIDENCE/integration-results.json` | 23487 | `ce71f78a2248da14f5790e764ea6fcb7de6a4b9730191b14946a8873e7e45b06` |
| `.venv/PRIVATE_EVIDENCE/pytest.log` | 12930 | `2303aa2ec1e203a52d9d7d2c9fc82477853c163c20f89dfa8bcbc859527f3214` |
| `.venv/PRIVATE_EVIDENCE/change-review.json` | 6201 | `71bf94d118c0b28018146045e2bad4550ea531b9983b34472d3fe4b4889afba5` |
| `.venv/PRIVATE_EVIDENCE/summary.json` | 5541 | `9174119715a5681fce4d5db06a1e22d1c1e3d3eaf2da297670218f1492e64857` |

A teljes regressziós bizonyítékjegyzék a `.venv/PRIVATE_EVIDENCE/evidence-inventory.json` fájlban található.

Az 598 lezárásakor az 599 volt a következő munkacsomag. Ekkor nyitott volt a tényleges checkpoint-commit tranzakció és checkpoint-resume reprodukálhatóság, a teljes trainer fizikai Windows Ctrl+C próbája és hard kill utáni helyreállítása, a TensorBoard böngészős megjelenítése, a produkciós monitorozási overhead, tanítási sebesség és modellminőség, valamint a tiszta gépes teljes környezet-újratelepítés.

## 599. lépés – Checkpoint, resume és tréning CLI

Az 59902–59909 komponensek és az 59910 teljes regressziója alapján az 599 munkacsomag lezárult a vizsgált szintetikus hatókörben. A CPU GalaxyGNN trainer az elfogadott checkpointból folytat, a held-out test evaluator a 600 munkacsomag külön feladata.

### Megvalósított szerződések és elfogadási audit

| Lépés | Megvalósítás és ellenőrzés |
| --- | --- |
| 59902 | A szigorú, kanonikus `RunConfig` és `ResolvedRunConfig` a hitelesített adatidentitáshoz és a numerikus környezethez kötődik. Az immutable manifest SHA-256-tal köti a konfigurációt, a tiszta Git-forrást és a releváns fájlokat. A balanced loss súlyai kizárólag train címkékből képződnek. A resume a tudományos konfiguráció és a provenance egyezését követeli meg. A megengedett attempt override a TensorBoard módra, queue- és flush-beállításokra, batchnaplózásra, progress-, memóriamintavételi intervallumra és konzolos progressre korlátozódik. |
| 59903 | A run store ellenőrzi a run-relative útvonalakat, a Windows-aliasokat és a megnyitott lockfájlt. A nem blokkoló writer lock védi az atomi státuszpublikációt. Az életciklus `CREATED`, `RUNNING`, `COMPLETED`, `INTERRUPTED`, `FAILED`. A `STALE_RUNNING` diagnózist a megszerezhető OS-lock és a `RUNNING` státusz együtt adja. A diagnosztikai olvasás írásmentes. |
| 59904 | A best kiválasztása a confusion matrixból számított egzakt macro F1 szerint történik. Egyezéskor az alacsonyabb kerekítetlen, súlyozatlan validation cross-entropy, majd a korábbi epoch dönt. Az early stopping anchor és patience független a best tie-breaktől. Javulás akkor van, ha `current − anchor > min_delta`, amely egzakt decimálisként értelmezett. Egyidejű stopnál az early stopping élvez elsőbbséget. A terminális állapot tiltja az új epochot. |
| 59905 | A bootstrap a legelső train iterátor előtt rögzíti a modellt, az üres Adam állapotot, a döntést, a sampler pozícióját, a Python-, NumPy- és Torch CPU RNG-t, valamint mindkét loader-generátort. Az epochhatári checkpoint tartalmazza a modell- és Adam-tenzorokat, a lépésszámlálókat és a pozíciót. A 16 MiB-korlátos snapshotot külső méret és SHA-256 hitelesíti a CPU `weights_only=True` betöltés előtt. A v1 scheduler állapota `null`. A restore friss példányokra történik, a globális RNG a monitor előkészítése után, a következő train iterátor előtt áll vissza. |
| 59906 | A checkpoint, metrikarekord és commit rekord felülírás nélkül kerül a helyére. Az atomi `state/HEAD.json` publikálása az autoritatív elfogadási pont. A teljes láncaudit ellenőrzi a hash-eket, a generation és epoch folytonosságát, a last és best referenciát, és visszajátssza a `DecisionState` döntéseit. Az orphan és a félbeszakadt publikáció megmarad. A helyreállítás automatikus fallback és orphan előléptetés nélkül működik. |
| 59907 | A resume explicit. A sorrend run writer lock → quality cache olvasási zár. A restore az autoritatív last checkpointból indul. Az `INTERRUPTED` és auditált `STALE_RUNNING` run folytatható, a `FAILED` külön opt-int kér. Foglalt lock, sérült lánc, provenance-eltérés vagy terminális HEAD blokkol. Új attempt és immutable resume-bizonyíték készül, a korábbi attempt megmarad. |
| 59908 | A CPU trainer közös train/validation ciklusa a döntést, checkpointot, HEAD-et, exportot és monitorozást egyetlen run-életciklusba köti. A start két hitelesített adatnyitást végez a feloldás és a writer lock alatti újraellenőrzés miatt. A trainer és a resume a train és validation splitre korlátozza a gráfdeszerializációt és a forwardot. |
| 59909 | A folyamatközi restart, a hat hard-kill és a három fizikai Ctrl+C próba igazolta az autoritatív epochhatárok megőrzését. A sikeres resume-ok a folytonos, négyepochos referenciával egzaktul egyeztek. |

### CLI, tárolás és monitorozás

```powershell
$sha = '<a megbízható referencia pontos SHA-256 értéke>'
& .\.venv\Scripts\python.exe .\scripts\train_galaxy_gnn.py start --config .\run.json --reference-sha256 $sha
& .\.venv\Scripts\python.exe .\scripts\train_galaxy_gnn.py resume --config .\run.json --reference-sha256 $sha
& .\.venv\Scripts\python.exe .\scripts\train_galaxy_gnn.py status --runs-root C:\path\to\runs --run-id example-run
```

A `resume --allow-failed` a hibás run explicit engedélye. A monitor override kapcsolók `--tensorboard-mode`, `--max-queue`, `--flush-secs`, `--batch-every`, `--progress-seconds`, `--memory-seconds`, `--console-progress` és `--no-console-progress`. Az exit kód `0` siker, `1` futási vagy ellenőrzési hiba, `2` argumentumhiba, `130` pedig `KeyboardInterrupt` esetén.

A konfigurált run-gyökér alatt a `<run_id>/` tartalmazza az immutable `config.json` és `manifest.json` fájlt. A `state/` alatt van a tartós `writer.lock`, az operatív `status.json`, az autoritatív `HEAD.json` és a resume-bizonyíték. A `checkpoints/`, `records/` és `commits/` az immutable láncobjektumok helye. A `metrics/epochs.jsonl` és `metrics/epochs.csv` az elfogadott láncból újraépíthető export. Az `attempts/<attempt_id>/` külön konzolnaplót és engedélyezett módban TensorBoard-fájlokat kap.

A TensorBoard származtatott nézet. A batchtelemetria provisional, az epochmetrikák a HEAD elfogadása után jelennek meg. A visszaolvasás ellenőrizte a confusion matrix képeket, a learning rate-et és a gradient normot. Az Optional monitorhiba látható degradációval jár, a Required hiba leállítja a futást. A már elfogadott HEAD megmarad akkor is, ha az export vagy a monitor lezárása később hibázik. A terminális HEAD után sikeres adminisztratív lezárás kell a `COMPLETED` státuszhoz.

### Megszakítások és regresszió

Az 59909A négyepochos, megszakítás nélküli és folyamatközi restarttal futó tréningje tényleges mintasorrendben, lossokban, osztályozási metrikákban, modell-, Adam-, döntés- és RNG-állapotban egzaktul egyezett. A hat Windows hard-kill esetből öt érvényes resume-mal zárult, a terminális határon történt leállítás resume-ja helyesen blokkolt. A lockok újra megszerezhetők voltak, a korábban elfogadott immutable objektumok és attempt-fájlok megmaradtak. A JSONL és CSV bájtazonosan újraépült, a TensorBoard attempt-izoláció és a test split fogyasztásának hiánya igazolt.

| Fizikai Ctrl+C | Python PID | Megfigyelő PID | Exit | Folytatás | Resume PID / exit |
| --- | ---: | ---: | ---: | --- | --- |
| C1 | 7020 | 20316 | 130 | Bootstrap, epoch 0–3 | 20396 / 0 |
| C2 | 9260 | 8292 | 130 | Bootstrap, epoch 0–3 | 7904 / 0 |
| C3 | 10456 | 20364 | 130 | Elfogadott 0. epoch után, epoch 1–3 | 15368 / 0 |

A három fizikai próba után is újra megszerezhetők voltak a zárak, az immutable objektumok megmaradtak, és a resume bájtazonos JSONL és CSV exportot épített. A TensorBoard attempt-izolációja és a test split fogyasztásának hiánya itt is igazolt. Mindhárom run vége `COMPLETED`, generation 4, global step 12, best epoch 3, `epoch_limit`, egzakt tudományos egyezéssel. A kezdeti C1 a pytest fixture ACL-je miatt elakadt, ezért örökölt ACL-es szintetikus másolat és a normál Windows-fiókkal készített checkout kellett. A következő fizikai próbák megszakították a PowerShell exit-kódot rögzítő pipeline-ját is. Az itt elfogadott három ismétlés exit kódját a konzoltól független Windows process-handle megfigyelő rögzítette. A korábbi exit code nélküli próbák csak a megszakítás és a megőrzött állapot bizonyítékai.

Az eredeti 59910B célzott futás történeti FAIL. A teszt az aktuális HEAD-et klónozta, majd egy korábbi commitot várt, így a trainer indítása előtt megállt. Az 59910B1 egyszer rögzíti a forrás HEAD-jét, és explicit detached checkoutra használja. A javítás két különböző HEAD-del igazolt, célzott alkalmazásszintű futása az `e7c2df0` checkouton 1 PASS, exit 0, 554,29 s volt.

Az 59910B2 teljes, szűrés nélküli regressziója a `PRIVATE_HISTORY_REVISION` commiton futott. 1835 gyűjtött, 1831 sikeres, 0 failed, 0 error, 4 skip és 0 deselected eredményt adott. A pytest ideje 1809,14 s, a teljes eltelt idő 1812,16 s, exit 0. Figyelmeztetések száma 5919, kategóriánként 1 FutureWarning, 5918 DeprecationWarning. A környezeti skip esetek a Windows symlink-létrehozási jogosultság hiányából adódtak (WinError 1314). A kihagyások az alábbi teszteket érintették. `tests.test_training_batch_loader.test_windows_changes_after_preflight[symlink]`, `tests.test_training_data_preflight.test_symlink_reparse_point`, `tests.test_training_run_store.test_symlink_run_is_rejected`, `tests.test_validate_graph_cache.test_symlink`. A pontos indokokat a `pytest-summary.json` rögzíti.

A commitolt `tests/test_training_cli_process_integration.py` ténylegesen PASS eredménnyel futott 411,196 s alatt, a folyamatközi restart és a hat hard-kill eset végrehajtásával. A teszt a futás előtt és után ugyanazzal a `80ee831fb3196c0ede47534c4ca78a4f4ee1272f800eea445a548a3b51724765` SHA-256-tal és `b7dd420d1730f708c56306a586a38f1a2513bfee` Git blobbal rendelkezett.

A bizonyítékok helyiek, a repository `.venv` könyvtára alatt.

- A–B folyamatközi bizonyítékok a `PRIVATE_EVIDENCE` könyvtárban.
- ACL-korrekció és fizikai kilépés a `PRIVATE_EVIDENCE` és `PRIVATE_EVIDENCE` könyvtárban.
- Három fizikai run független folytatása és auditja a `PRIVATE_EVIDENCE` könyvtárban.
- Checkout-reprodukció és javítás a `PRIVATE_EVIDENCE` és `PRIVATE_EVIDENCE` könyvtárban.
- Teljes regresszió és lezáró audit a `PRIVATE_EVIDENCE` könyvtárban.

### Bizonyítási határok és következő munkacsomag

Az egzakt folyamatközi eredmény az egyszálas, determinisztikus CPU-beállításra, szintetikus adatokra és súlyozatlan loss policy-ra igazolt. A súlyozott loss komponens- és integrációs tesztjei önálló bizonyítékok. A súlyozott folyamatközi egzakt egyezés nyitott. A hard-kill eredmény folyamatleállításra vonatkozik. Az áramkimaradás utáni tartósság külön bizonyítást igényel. A fizikai Ctrl+C esetén a best-effort monitorlezárás és az olvasható event fájlok igazoltak. A teljes flush/close külön műveletszintű bizonyítéka hiányzik. Az eredeti 59909A–B futás előtt nem készült archivált teljes tesztfájlhash, a B2 a commitolt teszt tényleges futásával önálló bizonyítékot ad.

A produkciós teljesítmény, memóriaigény és konvergencia nyitott, a hiperparaméterek még tervezési státuszúak. A tiszta környezeti újratelepítés és a lokális tréningbizonyítékok külső mentése külön igazolást igényel. A 594 és 595 megőrzési és tervezési korlátai továbbra is érvényesek.

Az 599 lezárásakor a 600 integrációja, smoke tesztje és önálló held-out test evaluator implementációja volt a következő munkacsomag. Produkciós tréninghez külön jóváhagyás szükséges. A produkciós test split tudományos kiértékelése a 604 feladata. A 601 első teljes produkciós epoch és CPU-benchmark, a 602 rövid kontrollált tanítás, a 603 teljes baseline tanítás, a 604 független végleges test értékelés.

## 600. lépés – Független held-out evaluator

A 60001 architekturális auditja, a 60002–60006 implementációja és a 60007 integrációja a 60008 teljes regressziójával és elfogadási auditjával lezárult. A trainer és az evaluator külön CLI-n fut.

- **60002 – Hitelesített held-out hozzáférés.** Az `open_evaluation_data()` elkülönített `EvaluationDataContext` kontextust nyit. Független adatreferencia-hash és a run mentett adatidentitása köti a bemenetet a tréninghez. Az `open_test_pass()` szekvenciálisan adja át a test mintákat. A batch az SHA-256-tal hitelesített bájtpillanatképből deszerializálódik. A gráfinvariánsok, címkék, metaadatok, lazy LRU, teljes lefedettség és egzakt sorrenddigest ellenőrzöttek.
- **60003 – Run és best modell.** Az `open_evaluation()` csak terminális, legalább egy elfogadott epochot tartalmazó `COMPLETED` runból dolgozik. Read-only run lease alatt auditálja az autoritatív láncot, visszajátssza a best döntést, és a külső manifest-, HEAD- és best checkpoint-digestet ellenőrzi. Az árva objektumokat kizárja. Méretkorlátos, `weights_only=True` betöltéssel a best CPU float32 modell kerül eval módba.
- **60004 – Evaluation engine.** Az `evaluate_test()` kizárólag held-out test payloadot fogyaszt. A súlyozatlan cross-entropy a teljes mintaszám alapján aggregálódik. Az eredmény accuracy, tízosztályos macro F1, balanced accuracy, osztályonkénti precision, recall, F1 és support, confusion matrix, validitásjelzők, lefedettség és sorrenddigest. A modell és RNG állapota megmarad. A trainer csak train és validation payloadot használ, és a best és early stopping döntése validation alapú.
- **60005–06 – Riport, kompatibilitás és CLI.** Az `encode_evaluation_report()` és `decode_evaluation_report()` zárt, szemantikailag ellenőrzött, kanonikus v1 JSON-t kezel 1 MiB korláttal. A `build_evaluation_report()` a hitelesített kontextusból és eredményből készíti elő a jelentést. A `publish_evaluation_report()` kizárja a felülírást, és flush, fsync és visszaolvasás után Windows atomi átnevezéssel publikál. A run és cache zár a publikáció utáni visszaolvasásig megmarad. A `run_evaluation()` egyetlen futásba köti az ellenőrzést és a publikációt. A `python -m scripts.evaluate_galaxy_gnn evaluate` önálló belépési pont. Kötelező a `--run-id`, valamint a `--reference-sha256`, `--manifest-sha256`, `--head-sha256` és `--best-checkpoint-sha256` megadása. Siker esetén exit 0 és egyetlen PASS JSON a stdouton. Futási hiba esetén exit 1, argumentumhibánál 2, megszakításkor 130.
- **Kompatibilitás.** A `galaxy-gnn-cpu-evaluation` v1 profil a 35 releváns fájlt és a policy-t, a tiszta betöltött checkoutot, valamint a külön training és evaluation provenance-t ellenőrzi. A profillal egyező evaluator-only és dokumentációs változások elfogadhatók. Releváns modell- vagy adatfüggőségi eltérés esetén az evaluator leáll. A trainer szigorú resume-kompatibilitása változatlan. Az evaluator CPU float32, egyszálas determinisztikus numerikus profilt használ.

### 60007 folyamatközi bizonyíték

A szintetikus trainer két elfogadott epoch után `COMPLETED` állapotba került. A best epoch 0, a last epoch 1, a modellállapotok eltértek. A független evaluator folyamatok egzakt tudományos egyezést adtak a referenciafutással, eltérő evaluation ID és a korábbi jelentések megőrzése mellett.

A folyamatközi zárverseny- és megszakítási mátrix 10/10 PASS. A három zárverseny, a négy Windows hard-kill és a három fizikai Ctrl+C próba igazolta a publikációs állapotot, a bemenet és a korábbi jelentések megőrzését, valamint a zárak újrafoglalhatóságát. A hard-kill esetek process handle-ből mért kilépési kódja 15. A fizikai próbák független megfigyelője mindhárom esetben 130-at rögzített.

| Próba | Evaluator PID | Megfigyelő PID | Publikáció |
|---|---:|---:|---|
| E1 | 21760 | 18452 | Inference alatt, végleges és ideiglenes report nélkül. |
| E2 | 14092 | 16996 | Átnevezés előtt, az ideiglenes fájl eltakarítva. |
| E3 | 3020 | 13452 | Átnevezés után, megmaradt teljes kanonikus report. |

Az E3 jelentés 32811 bájt, SHA-256 értéke `f8753c64bfe840d59ad91b47cb370edc6009c858b324562d87295cdd8f33aa37`. Egyezik a barrier payloadjával és a sikeres referenciafutás tudományos eredményével. A publikáció befejeződött, az alkalmazás életciklusa 130-as megszakítással zárult.

### 60008 regresszió, javítás és lezárás

Az első pytest-indítás a projektgyökér importútvonalának hiánya miatt 50 gyűjtési hibával állt meg. A külön, végigfutott eredeti 60008 regresszió 2014 tesztet gyűjtött. Eredménye 1989 passed, 19 failed, 6 skip, 0 error, 0 deselected, exit 1. A pytest-idő 3067,08 s, a teljes eltelt idő 3069,51 s volt. Tizennyolc próba a védett repository `.venv` könyvtára alatti basetemp miatt állt meg. A friss CLI-pipeline szintetikus training checkoutja már tartalmazta a négy evaluator-fájlt, ezért a fixture üres stagingből próbált commitolni.

A 60008B1–B3 javítás csak tesztfájlokat érintett a `PRIVATE_HISTORY_REVISION` commitban. A fixture valódi staged változás esetén commitol. Mind a 19 korábbi hiba célzott próbája sikeres volt. A célzott regresszió 181 gyűjtött, 179 sikeres, 2 skip, 0 failed, 0 error, 0 deselected, exit 0 eredménnyel zárult, 400,38 s pytest-idő alatt. A korrigált útvonalakon a normál publikáció sikeres, a védett `.venv` elutasításának oka `Evaluation output overlaps protected path`, a bemeneti és kimeneti junctioné `Unexpected linked path`, a hardlinké `Unexpected filesystem entry`.

A teljes ismétlés a repository gyökeréből, `python -m pytest` belépési ponton futott. A `--basetemp` egyedi, ellenőrzött repositoryn kívüli útvonal, a megőrzendő bizonyíték külön könyvtárban marad. A basetemp teljes feloldott útvonalát és a szülőkönyvtárakat a futtató reparse pontokra ellenőrizte, a külön Python-folyamat írási és olvasási kontrollja sikeres volt.

A 60008B4 teljes futása 97%-nál megszakadt. A Windows memória-kimerülési eseménye és a memóriaallokációs hibák igazoltak. A korábbi PowerShell-memóriafoglalás oka és a pytest megszűnésének közvetlen mechanizmusa ismeretlen. A 60008B5–B7 alapján a migrációs fixture saját Git-metaadatokat és valódi történeti objektumokat kapott. A javítás commitja `PRIVATE_HISTORY_REVISION`. A két B8 futás teljesen lefutott, de 283 setup-hibával és exit 1-gyel zárult, mert a `migration_git_template` függőség nem volt látható a fixture-t importáló modulokban. A B9A-ban a Git-sablon közös session-scope regisztrációt kapott a `tests/conftest.py` fájlban. A 283 érintett node célzott ellenőrzése 280 PASS és három dokumentált symlink SKIP eredményt adott.

A független regressziós futtató közvetlenül fájlba irányítja a stdoutot és a stderrt. A felügyelő a gyermek tényleges exit code-ját az utóaudit előtt rögzíti. A külön memóriamonitor fizikai RAM-ot, rendszer-commitot, working setet és private bytes értékeket mintavételez. A B9-ben az eseménynaplózó fájlmegnyitása ütközött az aktív teszt-monkeypatch-csel. A B9A observer a session elején megnyitott eseményfájlba ír, és saját I/O-ja független a tesztben felülírt függvényektől.

A felhasználó a 60008B10 teljes, szűretlen regresszióját a saját normál PowerShelljéből indította a `PRIVATE_HISTORY_REVISION` commiton. A 60008A és B4A környezeti bizonyítékai CPython 3.13.7 Windows AMD64 környezetet, egyező 80 csomagos baseline-t és sikeres `pip check` futást rögzítenek. A futás 2018 gyűjtött, 2012 sikeres, 0 failed, 0 error, 6 skip és 0 deselected eredményt adott, 0 kilépési kóddal. A pytest-idő 2689,05 s, a teljes eltelt idő 2691,94 s. Az ismert figyelmeztetések száma 11 641, ebből 11 640 PyG `DeprecationWarning` és 1 Torch `FutureWarning`. A két tényleges Windows-folyamatközi CLI-teszt sikeres. Az evaluator ideje 237,61 s, a traineré 489,01 s. Mind a 118 követett fájl futás előtti és utáni SHA-256 értéke egyezett, az utóaudit PASS. A gyűjtés, JUnit XML és eseménynapló mind a 2018 node ID-ja és sorrendje egyezett. INTERNALERROR nem történt. Mind az 59 korábbi evaluator-, migrációs és további B4-es hibás teszt PASS, a 283 korábbi setup-hiba megszűnt.

A B10-ben 483 memóriaminta készült. A legkisebb elérhető fizikai RAM 5,40 GiB, a legnagyobb rendszer-commit 15,66 GiB, a limit 42,45%-a. A tényleges pytest Python mintavételezett working set és private bytes maximuma 478,2 és 962,6 MiB. A folyamatfa egyidejű összegének mintavételezett maximuma 1,11 és 2,21 GiB. A PowerShell maximumai 85,3 és 79,2 MiB, külön PID-ekről. WARNING és CRITICAL esemény nem volt. A monitor exit 0-val zárt.

A Windows symlink-létrehozási jogosultsága miatt kihagyott próbák az alábbiak.

- `tests/test_evaluation_data.py::test_test_path_and_snapshot_faults[symlink]` – Windows symlink creation requires privilege (WinError 1314)
- `tests/test_evaluation_publication.py::test_unsafe_output[symlink]` – Windows symlink creation requires privilege (WinError 1314)
- `tests/test_training_batch_loader.py::test_windows_changes_after_preflight[symlink]` – Windows symlink creation requires privilege (WinError 1314)
- `tests/test_training_data_preflight.py::test_symlink_reparse_point` – Windows symlink creation requires privilege (WinError 1314)
- `tests/test_training_run_store.py::test_symlink_run_is_rejected` – WinError 1314: symbolic-link privilege unavailable
- `tests/test_validate_graph_cache.py::test_symlink` – A Windows megtagadta a szimbolikus link létrehozását (WinError 1314).

Mind a hat fixture a szimbolikus link létrehozásakor kapott WinError 1314 hibát. Az alkalmazás symlink-elutasítása ezekben az esetekben nem igazolt.

- Adathozzáférés `d7f1b71`, run és best checkpoint `dc0126c`, engine `907b31f`, riport és CLI `123c31a`, folyamatközi integráció `a6615dc`.
- A 60007 eredeti integrációja a `.venv/PRIVATE_EVIDENCE` könyvtárban, a fizikai bizonyítékok ellenőrzése a `.venv/PRIVATE_EVIDENCE` könyvtárban található.
- Az eredeti 60008 futás és az importhibás indítás bizonyítéka a `.venv/PRIVATE_EVIDENCE` könyvtárban található. A javítás és az útvonalvédelmi kontrollok bizonyítéka a `.venv/PRIVATE_EVIDENCE` könyvtárban található.
- A megszakadt B4 futás a `.venv/PRIVATE_EVIDENCE` könyvtárban, a fixture-hatókör és observer javításának elfogadása a `.venv/PRIVATE_EVIDENCE` könyvtárban található.
- A B8 két befejezett, sikertelen futása a `.venv/PRIVATE_EVIDENCE` és a `.venv/PRIVATE_EVIDENCE` könyvtárban maradt meg.
- A B10 `pytest.xml`, `events.jsonl`, `memory.jsonl`, `pytest-exit.json` és `audit.json` fájljai a `.venv/PRIVATE_EVIDENCE` könyvtárban, a 60008C végső elfogadási mátrixa a `.venv/PRIVATE_EVIDENCE` könyvtárban található.

A tudományos eredmények szintetikus fixture-ökön igazoltak. A 60007 eredeti pytest-folyamatai nem rögzítettek közvetlen történeti bemeneti hashértéket. A mentett kódpillanatkép, a teljes diff és a normalizált Git-blobok azonossága igazolt. Az áramkimaradás utáni tartósság és a különböző threadprofilok közötti egzakt inference-egyezés nyitott. A 600-as próbák szintetikus held-out payloadot használtak. A produkciós test split payloadja érintetlen maradt, tudományos értékelése még nem történt. A produkciós tréningteljesítmény, modellpontosság és általánosítás mérése hátravan. A teljes gépszintű katasztrófa-helyreállítást ez a mérföldkő nem vizsgálta. Az itt hivatkozott evidence könyvtárak helyi példányok, külső mentésük külön igazolást igényel.

A 600 lezárása után következett a külön jóváhagyással futtatott 601 produkciós CPU-benchmark. A produkciós test split tudományos értékelése a 604 feladata.

## 601. lépés – Produkciós CPU-benchmark

A 601 lezárult az első teljes produkciós `quality_v1` train és validation epoch elfogadásával. A 60105 publikációs audit, a 60106 elemzés és a 60107 dokumentációs lezárás új tanítás nélkül készült.

### Jelöltválasztás és indulás

A 60101 a hitelesített trainer, az elkülönített kimenet és a mérési kapuk előkészítését adta. A 60102 nyolc prefixjelöltjének becsült feldolgozási ideje másodpercben: batch 16 mellett 1/2/4/8 intra-op szálon 21,283 / 19,880 / 20,335 / 21,157, két szálon batch 4/8/32/64 mellett 33,013 / 25,007 / 23,124 / 17,546. A 60103 ABBA sorrendje 64/16/16/64, becslése 18,717 / 38,708 / 31,868 / 22,266 s. A két batch 64 ismétlés mindkét batch 16 ismétlésnél gyorsabb volt.

A disabled/required párban a sorrend, a minták azonossága, a kezdeti és végső modellhash, a tudományos eredmények, az optimizer lépések és a cache-számlálók egyeztek mindkét spliten. A vizsgált jelöltek közötti teljesítményajánlás 2 intra-op és 1 inter-op szál, 64/64 train/validation batch, splitenként LRU=1, workers=0, determinisztikus CPU float32 és TensorBoard required. A tudományos hiperparaméterek kiválasztása a következő kontrollált próbák feladata.

A 60104 mérőmodul-importhiba a CLI belépése előtt exit 98-at adott. A natív 60104 indítás az első preflight után exit 1-et adott a hiányzó `Runs` szülő miatt. A 60104A létrehozta ezt az egy szülőt, ellenőrizte a teljes szülőláncot, az írhatóságot, a Git ignore szabályt és külön folyamatban az importot. A natív trainer egyetlen új `start` indítással hozta létre a run-t. Mindkét sikertelen próba megmaradt, mind a 29 korábbi fájl hashértéke egyezett.

### Elfogadott epoch és teljesítmény

A natív CLI exit 0-val, `COMPLETED` állapotban állt le `epoch_limit` okkal. Egyetlen elfogadott epoch készült, indexe 0. Az optimizer step és a global step 194. A teljes train sampler és a validation sorrend egyezett, hiány és duplikáció 0. A payload-naplóban 497 train és 107 validation batchmegnyitás, valamint nulla test batchmegnyitás szerepel. Held-out deszerializáció, forward és tudományos felhasználás nem történt.

| Mutató | Train | Validation |
|---|---:|---:|
| Minta / batch | 12 413 / 194 | 2 659 / 42 |
| Idő | 21,161 s | 4,140 s |
| Minta/s | 586,59 | 642,28 |
| Cache hit / miss | 11 916 / 497 | 2 552 / 107 |
| Sikertelen betöltés | 0 | 0 |
| Cross-entropy | 2,208394 | 2,149975 |
| Accuracy | 17,095% | 20,722% |
| Macro F1 | 0,087668 | 0,095628 |
| Balanced accuracy | 12,494% | 14,508% |

Az epoch 25,307 s, a teljes CLI falióra-ideje 67,349 s. A required prefix 18,540 s extrapolációjához képest az epoch 36,5%-kal hosszabb volt. A két preflight 16,398 és 8,719 s, a modell-inicializáció 0,060 s, a bootstrap checkpoint és HEAD 0,134 s, az epoch checkpoint és HEAD 0,142 s, a közös JSONL/CSV export 0,010 s. A 297 erőforrásminta maximuma working setben 462,79 MiB, private bytesban 915,76 MiB, rendszer-commitban 14,06 GiB (38,10%). A minimális elérhető RAM 6,50 GiB, WARNING/CRITICAL 0/0. A clipping előtti gradient norm last/mean/max 0,415426 / 0,362719 / 0,750644. Az Adam learning rate 0,001, a clipping küszöbe 1,0.

### Osztályonkénti értelmezés

| Osztály | Train support | Train predikció | Validation support | Validation predikció |
|---:|---:|---:|---:|---:|
| 0 | 757 | 0 | 162 | 0 |
| 1 | 1297 | 0 | 278 | 0 |
| 2 | 1851 | 4354 | 397 | 941 |
| 3 | 1419 | 68 | 304 | 82 |
| 4 | 234 | 11 | 50 | 0 |
| 5 | 1430 | 613 | 306 | 177 |
| 6 | 1279 | 751 | 274 | 45 |
| 7 | 1839 | 4995 | 394 | 1411 |
| 8 | 996 | 1621 | 213 | 0 |
| 9 | 1311 | 0 | 281 | 3 |

A train recall a 0, 1, 4 és 9, a validation recall a 0, 1, 4, 8 és 9 osztályban nulla. A 2 és 7 osztály együtt a train predikciók 75,32%-át, a validation predikciók 88,45%-át adják. A leggyakoribb train tévesztések 3→7 (776), 9→2 (627) és 5→7 (570). A validation leggyakoribb tévesztései 3→7 (202), 5→7 (157), 2→7 (140), 8→7 (138) és 9→2 (137). Az accuracy-t a gyakori helyes találatok emelik, míg a tíz osztályt egyformán figyelembe vevő macro F1-et a nulla recallok és a túl gyakran prediktált osztályok téves pozitívjai csökkentik.

A validationben a címkétől független egyenletes predikció várható accuracyje és balanced accuracyje 10%, a várható confusion matrixból számolt macro F1 0,095570. A leggyakoribb validation osztályt (2, 397/2659) állandóan választó referencia accuracyje 14,930%, balanced accuracyje 10%, macro F1-e 0,025982. A mért validation accuracy mindkettőt meghaladja, a macro F1 az egyenletes referencia közelében van. Egy epoch alapján a konvergencia, az általánosítás, a végleges modellminőség és az érdemi morfológiai jellemzőtanulás nyitott kérdés.

### Publikáció és bizonyítékok

Run: `Runs/benchmark-601/60104-epoch1-a0c293d90147`, attempt: `attempt-58ac52b9e3ce4508a662bbf6b68abf63`. A HEAD bootstrap és epoch 0 lánca hiteles, a best és last checkpoint azonos. A biztonságos visszaolvasás igazolta a modell-, Adam- és RNG-állapotot. A JSONL és CSV bájtra egyezik az elfogadott láncból származtatott exporttal. A required TensorBoard 8 step és 53 epoch scalar taget, valamint két epoch 0 confusion matrix képet publikált. A run és cache-zár újra megszerezhető volt. A lezárás a run és bizonyítékfájlok hashértékeit ismét ellenőrizte.

| Állomány a run gyökeréhez képest | SHA-256 |
|---|---|
| `manifest.json` | `ccf276733541c3c9432af460aeb0af8189c7dd839cc3ad485761bf0033a3660c` |
| `state/HEAD.json` | `0c3a4644cecd1193adc3d43f341444c71387164b9c00bf3bfa7e94e9c4c1a9a8` |
| `checkpoints/fce24d675d304a3a95a2ea51e197c003.pt` | `9559af66e46efbfeeeacbd0b65c2780cb8cec5a68dec2c877ef3af96944064ac` |
| `records/fce24d675d304a3a95a2ea51e197c003.json` | `d9f3f9d6f1c97d5a3654f51b4628344460133b0c8a61b7ca01d8c4e6d56e49f1` |
| `attempts/attempt-58ac52b9e3ce4508a662bbf6b68abf63/tensorboard/events.out.tfevents.1796673772.PRIVATE_HOST.22636.0` | `bde31eb4ff9af631780795ca11072f555d886ce68ee03f36f4df695caf54b168` |

A helyi bizonyítékok a `.venv` alatt találhatók. Előkészítés: `PRIVATE_EVIDENCE`. Előszűrés: `PRIVATE_EVIDENCE/comparison.csv`. ABBA és monitorpár: `PRIVATE_EVIDENCE`. A két sikertelen indítás: `PRIVATE_EVIDENCE` és `PRIVATE_EVIDENCE`. A sikeres `PRIVATE_EVIDENCE` könyvtárban a `verification.json` SHA-256 értéke `f723af2281a8cf609dd21b67d2e724e771eebedab9a1bda9d3fa6391435a7516`. Ugyanott van a `per-class.csv`, a `confusion-matrices.json` és a teljes scalar taglista. A lezárási ellenőrzés a `.venv/PRIVATE_EVIDENCE/audit.json` fájlban található.

### Mérési korlátok és 602 javaslat

Az egyszeri disabled/required párból stabil nettó overhead nem becsülhető. A rövid próba a természetes 30 másodperces periodikus flush működését nem igazolta. A teljes epoch TensorBoard-publikáció, az ábra előállítása, a flush és a close külön ideje nem mért. A CLI faliórája tartalmazza a bizonyítéknaplózást. A memóriaértékek mintavételezett maximumok. Az OS fájlcache, a háttérterhelés és a hőmérséklet részben kontrollált volt. A 727 bemeneti tétel megőrzését az adminisztratív fájloknál SHA-256, a HDF5 és a gráfbatch állományoknál fájlazonosság, méret és módosítási idő igazolja. A benchmark hatóköre egy epoch, a produkciós baseline külön feladat. A helyi run és bizonyítékok külső mentése nincs igazolva.

A 602-höz három friss, azonos seedű, azonos train/validation splitű, rövid többepochos futás javasolt: batch 64 unweighted referencia, batch 16 unweighted és batch 64 train-only balanced. Azonos epochkeret mellett a batchméret eltérő optimizer lépésszámát és falióra-idejét is jelenteni kell. A 0,001 learning rate és az 1,0 clipping kezdetben maradjon közös. A loss, a gradiensnorma és a clipping gyakorisága alapján indokolt esetben egyetlen paramétert változtató követő próba jöhet szóba. A konvergencia megítéléséhez kövessük az accuracy, macro F1, balanced accuracy és osztályonkénti recall trendjeit a TensorBoardon, az elfogadott epochrekordokból ellenőrizve. Mérjük a többepochos faliórát és az epochonkénti checkpointköltséget. A 602 kísérletterve külön jóváhagyásra vár. A 60104A lezárt run és konfiguráció megmarad, resume nélkül. A 602, 603 és 604 még nem indult.

## 602. lépés – Kontrollált produkciós tanítási kísérletek

A 60201 protokoll és konfiguráció-ellenőrzés, a 60202–60204 A/B/C futások, a 60205 összesített elemzés és a 60206 D futás, illetve 2×2 elemzés PASS. A 60207 dokumentációs lezárásával a 602 teljesült. A következő mérföldkő a 603 előkészítése és külön jóváhagyással a hosszabb baseline tanítás. A 604 a végleges held-out test evaluation helye.

### Végrehajtás és reprodukálhatóság

A négy friss run közös beállítása a változatlan GalaxyGNN, 20 epoch, seed 42, Adam `lr=0.001`, `weight_decay=0`, clipping 1,0, determinisztikus CPU float32, 2/1 intra-op/inter-op szál, required TensorBoard, splitenként LRU=1 és kikapcsolt early stopping. A C és D balanced súlyai a hitelesített train supportból származtak, az unweighted CE mindkét spliten megmaradt.

Mind a négy run exit 0-val, `COMPLETED` állapotban, `epoch_limit` okkal zárt. Az összesítés 80 elfogadott epoch, 84 elfogadott commit a négy bootstrap commitot is beleértve, 38 800 optimizer-lépés, 993 040 train és 212 720 validation mintafeldolgozás, együtt 1 205 760. Hiányzó és duplikált mintából, sikertelen cache-betöltésből, test payload-megnyitásból, deszerializációból és forwardból egyaránt nulla történt.

A bootstrap modelltenzorok egzaktan egyeztek a 60201 referenciával és a 60104A bootstrap állapottal. A 20 epoch tényleges train és validation mintasorrendje mindegyik runban egyezett a referencia-digestekkel, a B és D batchhatárai is azonosak voltak. A 60104A és A epoch 0 kontrollja egzakt egyezést adott a mintasorrendben, a tudományos rekordban, a modell-, Adam-, RNG- és loader-RNG-állapotban. Az elfogadott HEAD-láncok, checkpointok és származtatott JSONL/CSV exportok ellenőrzése sikerült.

### Tudományos eredmények

A táblázat kerekített értékeket közöl. Az accuracy és balanced accuracy oszlopok a macro F1 alapján kiválasztott best epochhoz tartoznak.

| Run | Train/validation batch | Loss | Best / last epoch | Validation macro F1 best / last | Utolsó 5 epoch F1 átlaga | Best validation accuracy / balanced accuracy |
|---|---:|---|---:|---:|---:|---:|
| A | 64/64 | unweighted | 18 / 19 | 0,24138 / 0,23199 | 0,23336 | 30,69% / 26,22% |
| B | 16/64 | unweighted | 18 / 19 | 0,24993 / 0,23477 | 0,23572 | 31,10% / 26,80% |
| C | 64/64 | balanced | 19 / 19 | 0,26831 / 0,26831 | 0,25998 | 28,73% / 28,29% |
| D | 16/64 | balanced | 17 / 19 | 0,27296 / 0,26365 | 0,26574 | 29,60% / 29,03% |

A változatlan elsődleges metrika szerinti rangsor **D > C > B > A**. A balanced loss mindkét batchméretnél javította a best macro F1-et. A súlyozás megfigyelt best hatása batch 64-nél +0,026937, batch 16-nál +0,023031, a batchméret csökkentéséé unweighted módban +0,008555, balanced módban +0,004650. D 20-ból 15 közös epochnál megelőzte C-t. D jobb best F1-et, accuracyt és balanced accuracyt adott, C last F1-e magasabb. Mindkét balanced run best és last checkpointjában minden validation osztálynak pozitív volt a recallja.

Az `I = D − C − B + A` leíró kölcsönhatás best checkpointoknál −0,003906, last epochban −0,007437, az utolsó öt epoch átlagán +0,003394, az utolsó tízén +0,010618. A best checkpointok additív D referenciája `C + B − A = 0,276869`. Az előjel a vizsgált időszaktól függ. A best checkpointok eltérő epochokból származnak. Azonos 20 epoch mellett B és D négyszer annyi optimizer-lépést végzett, mint A és C. A kölcsönhatás egyetlen seed leíró megfigyelése, statisztikai szignifikancia nem állapítható meg.

| Best validation osztály | Support | C TP / FP | C precision / recall | D TP / FP | D precision / recall |
|---|---:|---:|---:|---:|---:|
| 0 | 162 | 25 / 106 | 19,08% / 15,43% | 40 / 188 | 17,54% / 24,69% |
| 4 | 50 | 12 / 73 | 14,12% / 24,00% | 7 / 44 | 13,73% / 14,00% |

D több 0-s mintát ismert fel, több téves pozitívval és alacsonyabb precisionnel. C a 4-es osztályban magasabb recallt és kissé magasabb precisiont ért el. A balanced runok best checkpointjaiban megszűnt a két osztály teljes felismerési hiánya, a sok téves pozitív miatt a megbízható elkülönítés továbbra is nyitott. Az 50 validation mintás 4-es osztályban egyetlen helyes találat 2 százalékpont recallt jelent.

### Teljesítmény, optimalizáció és publikáció

| Run | CLI falióra, s | Optimizer-lépések | Clipping előtti maximális gradient norm |
|---|---:|---:|---:|
| A | 425,033 | 3880 | 6,357 |
| B | 471,802 | 15 520 | 21,032 |
| C | 425,365 | 3880 | 9,250 |
| D | 489,971 | 15 520 | 29,473 |

A négy CLI összideje 1812,172 s. A runok összesen 20 258 563 bájtot, a TensorBoard-eseményfájlok ebből 8 787 487 bájtot foglalnak. A kisebb train batch nagyobb gradienscsúcsokkal járt mindkét loss policy mellett. A ritkított step napló alapján teljes clipping-gyakoriság nem állapítható meg. A learning rate és clipping későbbi kontrollált vizsgálata indokolt lehet. A 602 eredményeihez további futás nem szükséges.

A required TensorBoard mind a négy runban sikeresen publikált. Az epoch 0–19 scalarok tárolási pontosságon belül egyeztek az elfogadott rekordokkal, mindegyik runban visszaolvasható volt a 40 confusion matrix kép. C és D weighted objective tagjeit külön ellenőrizték. A periodikus flush működésére nincs közvetlen bizonyíték. A mintavételezett erőforrásértékek, a preflight és publikáció részidői a gépi összesítésben szerepelnek. Az A és C hasonló futásideje alapján a súlyozás nettó költsége nem különíthető el.

### Helyi runok és hashreferenciák

A runok gyökere `Runs/trials-602`. A konfigurációk és bizonyítékok a repository `.venv` könyvtárában vannak.

| Run ID | Konfiguráció | Bizonyítékkönyvtár |
|---|---|---|
| `602-a-1c6351499079` | `PRIVATE_EVIDENCE/A.json` | `PRIVATE_EVIDENCE` |
| `602-b-1c6351499079` | `PRIVATE_EVIDENCE/B.json` | `PRIVATE_EVIDENCE` |
| `602-c-1c6351499079` | `PRIVATE_EVIDENCE/C.json` | `PRIVATE_EVIDENCE` |
| `602-d-1c6351499079` | `PRIVATE_EVIDENCE/D.json` | `PRIVATE_EVIDENCE` |

| Run | Konfiguráció SHA-256 | Manifest SHA-256 | HEAD SHA-256 | Best checkpoint SHA-256 |
|---|---|---|---|---|
| A | `1afa76955e78b3da8ecae0046272e0c5c54dd4eda276a19524e8d89f34d7be9d` | `cc0116a9e440feec182883c0511672dc6c4884c28936eb1319d14300a647793f` | `cf74ab431c11f9fc0995f7b26e78d7b017211fd081dae5993fcb157467cb77f6` | `ae3908f991a65e66fc21b2625a823346d293055092047530f0cfa2a323dd957a` |
| B | `241b0e2d2edfa4293d3ea9e759b0321e24dd7123c441e8a02e7e77dfa4926cb0` | `a527a618df7084b897c5bd01e20b0d31458c64e1943971f10573fe38bc542255` | `4dbd007988775a4ea77b545252dc6b2414cc33ef60559c6cd5d658c0f8e5f094` | `30c9adf94ece7f58b88dc722c896301dce706ee6fcabd26a84a6f1d190366e11` |
| C | `12c381e36112572e237550ae33e5f36a59185841eff5c28354a1f4b3b213a1c1` | `ccaf3d91330a2809b1806efbfda905ac8ede55f5b5d1ee23fbf2b721d701009a` | `34d5625ca152b7babfccc2274fee92f887d47490934d0730ccba97eb7a0f6120` | `f73e881079a4218ef1e510d6bd7df4d04f583d84146fe5c205716e9867bf46f0` |
| D | `dc596cafee6c383f07bed2871d505066144ee9be538f8a766140aedb7eda982c` | `6e58acb99003e3c9612ac2dca5835a8b668a9d643f7ba3cb795db39c8341da54` | `cd8a77ddbb4080a9740ed55b74bb66e676bb4d32af0f3d4ece66f0b337594770` | `340a9722be12693bd12f2f8e927cb9d43d1f28fadf7a81098e9d5083e69584fa` |

A D TensorBoard-eseményfájl SHA-256 értéke `aeff3a3829ad4d75bed680d2d469cb7f69e5b46c2ed23bbd9b22ebc8f2893c16`. Az A–C elemzése a `.venv/PRIVATE_EVIDENCE` alatt megmaradt. A teljes mátrix elsődleges összesítői a `.venv/PRIVATE_EVIDENCE` alatt a `summary.json`, `epochs-80.csv`, `interaction.json`, `pairwise.json`, `verification.json` és `preservation.json`. A 60206 megőrzési ellenőrzése a cache és run zárakat újra megszerezte. A produkciós adminisztratív bejegyzéseket SHA-256 és statadatok, a HDF5-öt és gráfbatchfájlokat fájlazonosság, méret és módosítási idő alapján ellenőrizte.

### 603 irány és tudományos korlátok

A hosszabb produkciós baseline előzetes jelöltje D. C erős összehasonlítási referencia a jobb last F1, a 4-es osztály jobb felismerése, az alacsonyabb gradienscsúcs és a rövidebb futás miatt. A 603 javasolt beállítása friss, független GalaxyGNN run, train/validation batch 16/64, train-only balanced loss, Adam `lr=0.001`, `weight_decay=0`, clipping 1,0, seed 42, determinisztikus CPU float32, 2/1 intra-op/inter-op, required TensorBoard, LRU=1, scheduler nélkül. Az előzetes maximum **100 epoch**, az early stopping **patience 20**, **min_delta 0,001**. Az utóbbi három értéket a 603 előkészítésekor külön kell ellenőrizni és véglegesíteni. A lezárt D run módosított epochlimittel nem folytatható.

A best checkpoint szabálya a maximális validation macro F1, majd a kisebb unweighted validation cross-entropy, végül a korábbi epoch. A következtetések egyetlen közös seedet, 20 epochot, validation-alapú hiperparaméter-választást és kis ritkaosztály-supportot tükröznek. Konvergenciára, többseedes robusztusságra és morfológiai jellemzőtanulásra nincs közvetlen bizonyíték. A held-out test érintetlen maradt. A helyi runok és bizonyítékok külső mentése nincs igazolva. A 603 és 604 még nem indult.

## 603. lépés – Produkciós GalaxyGNN baseline

A 60301 protokoll és döntés-visszajátszás, a 60302 konfiguráció és preflight, a 60303 natív tanítás, a 60304 egzakt reprodukciós audit, a 60305 tudományos elemzés és a 60306 visszaellenőrzött mentés PASS. A 60307 dokumentációs lezárásával a 603 teljesült.

### Konfiguráció és végrehajtás

A friss `Runs/baseline-603/603-baseline-d-seed42` run a változatlan GalaxyGNN-t használta 6954 tanítható paraméterrel, 3 node, 4 metadata és 64 hidden jellemzővel, 10 osztállyal. A train/validation batch 16/64, a loss train-only balanced. Az Adam learning rate 0,001, weight decay 0, betas 0,9 és 0,999, epsilon 1e-8, a clipping küszöb 1,0. Scheduler nem volt. A determinisztikus CPU float32 profil intra-op/inter-op 2/1, warn-only=false, float32 matmul highest, MKLDNN bekapcsolva és determinisztikus. A model, Python, NumPy, Torch, sampler és loader seed 42, a tényleges validation loader generator seed 43. A splitenkénti LRU 1, workers 0, drop last és pin memory kikapcsolva. A cache adminisztratív preflight `full_batch_hash=false` mellett futott, a ténylegesen fogyasztott batch-snapshotokat a natív loader hash alapján hitelesítette. A required TensorBoard queue 10, flush 30 s, batch every 25, konzolos progress és memória 5 s.

Az epochlimit 100, az early stopping patience 20, a `min_delta="0.001"` egzakt 1/1000. A best kiválasztása a confusion matrixból számolt egzakt validation macro F1 maximuma, majd kisebb unweighted validation CE, végül korábbi epoch. Az early stopping anchor az első elfogadott epochban inicializálódik. Csak az anchort a min_delta értékénél szigorúan nagyobb mértékben meghaladó javulás nullázza a patience számlálóját. Egyidejű terminális feltételnél az early stopping élvez elsőbbséget.

Egyetlen natív start futott, exit 0, `COMPLETED`, `epoch_limit`. A 100 elfogadott epoch indexe 0–99, a bootstrap-pal együtt 101 commit és checkpoint készült. A 77 600 optimizer-lépés összesen 1 241 300 train és 265 900 validation mintafeldolgozást adott, együtt 1 507 200. Hiány, duplikáció és sikertelen cache-load nem volt. A teljes CLI-idő 2277,198 s, az átlagos epochidő 21,691 s, a minimális elérhető RAM 5,18 GiB, a maximális rendszer-commit 42,72%. WARNING és CRITICAL eseményből nulla történt.

### Best, last és tudományos értékelés

| Epoch / step | Split | Unweighted CE | Weighted objective | Accuracy | Macro F1 | Balanced accuracy |
|---|---|---:|---:|---:|---:|---:|
| Best 94 / 73 720 | Train | 1,64281 | 1,62589 | 39,78% | 0,39215 | 40,86% |
| Best 94 / 73 720 | Validation | 1,66162 | 1,65237 | 39,56% | 0,39321821880833324 | 40,93% |
| Last 99 / 77 600 | Train | 1,63985 | 1,62195 | 39,82% | 0,39199 | 41,21% |
| Last 99 / 77 600 | Validation | 1,66249 | 1,64141 | 38,85% | 0,37603 | 40,50% |

A táblázat megjelenítési pontosságra kerekít, a best validation F1 a tárolt decimális értéket mutatja. Az anchor epoch 94, a végső számláló 5/20, az early stopping nem aktiválódott. A validation macro F1 az első epoch 0,16009 értékéről 0,39322-re nőtt, D besthez képest +0,12025, megközelítőleg +44,06%. Az öt 20 epochos szakasz validation F1-átlaga rendre 0,24398, 0,29315, 0,33898, 0,36205 és 0,37392. A javulás lassult, a késői ingadozás bizonytalan platót mutat. Tartós validation-romlás és konvergencia nem állapítható meg.

A best validation F1 a 8-as osztályban 0,67453, a 0-sban 0,21118. A 4-es osztály best recallja 50%, precisionje 28,09%, F1-e 0,35971, 25 TP és 64 FP mellett, 50-es supporttal. A best és last checkpoint minden validation osztályban pozitív recallt adott. A leggyakoribb irányított validation tévesztés 6→5, 81 eset. A clipping előtti normamaximum 59,332. A 3300 ritkított step-pontból 3248 (98,42%) lépte át az 1,0 küszöböt. A teljes clipping-gyakoriság és a gradiensinstabilitás ebből nem állapítható meg.

Egyetlen seed áll rendelkezésre, D és a 603 első húsz epochja közös egzakt pálya. Hosszabb C kontroll nélkül a hosszú távú C–D sorrend nyitott. A ritka osztályok kis supportja korlátozza az értelmezést. Közvetlen morfológiai jellemzőtanulási bizonyíték nincs, a held-out test teljesítménye még ismeretlen. Későbbi hipotézisvizsgálatként hosszabb C/D kontroll, többseedes összevetés, learning rate, scheduler és clipping egyváltozós próbája, valamint modellkapacitás-, gráf-, csomópontijellemző- és metadata-abláció jöhet szóba.

### Reprodukálhatóság és független referenciák

A 60304 a baseline 101 és D 21 elfogadott commitját és mind a 122 checkpointot hash-ellenőrzött, méretkorlátos CPU `weights_only` visszaolvasással hitelesítette. A bootstrap és az első 20 elfogadott epoch modell-, Adam-, Python/NumPy/Torch RNG- és loader-állapota, a mintasorrend és batchhatárok, a lossok, confusion matrixok, osztálymetrikák és gradiensnorma-aggregátumok egzaktan egyeztek. Ez az ellenőrzött környezetre és tudományos konfigurációra vonatkozik. A 100 epochos döntéstörténet egyezett a checkpointokkal, a natív JSONL és CSV újraépítése bájtazonos volt. A TensorBoard 9 step és 55 epoch taget, illetve 200 confusion matrix képet adott. Az epoch scalarok tárolási pontosságon belül egyeztek. A periodikus flush működésére nincs közvetlen bizonyíték.

| Állomány | SHA-256 |
|---|---|
| Baseline config | `18fed9b6f8c22f20cb94846b032a2319e41982934b63084a3e5b829db08497b1` |
| Manifest | `6a43eed670a078ee335fb42bf203eefd474971b3d1c76fc3a0c5d268181f8d81` |
| HEAD | `ac4552aae0f6e4823ef735f48ec8708e9717be928122c43c3c653acbdbc331c3` |
| Best checkpoint | `32fb0cdd1ca68045dc79aab9a67869773d51cf0d0b378a83f1ca67a643a7ba3f` |
| Last checkpoint | `165ec52f84f2e1e08f6227ba27c0069c3e8fb41e252a42c0600238785e2b7ffc` |
| TensorBoard-eseményfájl | `2f4d5fc42d1b1ce8e8ac87bd98cf34b9b16b29f0e3a9b982a2ba77554ebf5fcf` |
| Production reference | `b00ac5ee646ba1d0881c579012d000b1599404fe4adbd9a208b1f664ec0903fb` |
| 60304 inventory | `e13bff3753dd9e36a3e0e592f0b00636cbcdf0d6ecfbd8bd229ad0f050e59047` |

A helyi evidence könyvtárak a `.venv` alatt találhatók: `PRIVATE_EVIDENCE` (protokoll), `PRIVATE_EVIDENCE` (baseline.json és preflight), `PRIVATE_EVIDENCE` (futás), `PRIVATE_EVIDENCE` (audit) és `PRIVATE_EVIDENCE` (tudományos elemzés).

### 60306 külső mentés és helyreállítás

A helyi `.venv/PRIVATE_EVIDENCE` csomag 9 fájl, 6 ZIP, 6462 archivált fájltag, 251 589 183 bájt kibontott tartalom és 90 649 063 bájt feltöltési készlet. A teljes fájlszintű SHA-256 egyezés igazolt. Mind a hat run izolált natív láncellenőrzése sikerült, a baseline mind a 101 checkpointjával. A normál natív olvasó a hiteles konfigurációban rögzített abszolút run-útvonalat várja. Az izolált próbán a natív láncellenőrző mag, a canonical config–manifest kötés, a natív zár és a CPU-s biztonságos checkpoint-olvasás ellenőrizte a kibontott eredeti bájtokat.

A felhasználó tényleges fel- és visszatöltés után `PASS: 9 files, 90649063 bytes` kimenetet és 0-s exit code-ot adott át. Ezzel a 60306 teljes státusza **PASS**. A megadott javasolt Drive-cél `PRIVATE_BACKUP`, a tényleges mappaútvonalhoz külön bizonyíték nincs. A csomag az 581/589/594 mentésekre épül, ezek jelenlegi külső elérhetőségét nem ellenőriztük újra. A teljes másik gépes helyreállítás és a tiszta környezet újratelepítése még nincs igazolva.

| Mentési állomány | SHA-256 |
|---|---|
| `backup_manifest.json` | `9d20805e987036956bc373c4b74dad9a072ef957c53bc845bec0460dccaee064` |
| `SHA256SUMS.txt` | `f3c8ea4d56fb5eda3e36564d14f1a8e689effe43f6479a57de30dac5cbc58b14` |

### Következő mérföldkő

A 603 lezárásakor a 604 független held-out testértékelés még nem indult. A kijelölt modell a 603 baseline epoch 94 best checkpointja, az értékelő a meglévő `scripts/evaluate_galaxy_gnn.py`. A held-out test checkpoint- és hiperparaméter-választásra tilos. A megkezdésig a test gráfbatch-payload megnyitása, deszerializációja, inference, predikció és metrikaszámítás tilos. A korábban jóváhagyott adminisztratív preflight-hatókör érvényes. A részletes protokoll a 60401 tervezési lépésben készül.

## 604. lépés – Független produkciós held-out értékelés

A 60407 dokumentációs lezárásával a 604 teljesült. A következő mérföldkő még nem indult.

| Lépés | Eredmény | Helyi bizonyíték |
|---|---|---|
| 60401 | PASS · protokoll és checkpoint befagyasztása | `.venv/PRIVATE_EVIDENCE` |
| 60402 | PASS · technikai preflight | `.venv/PRIVATE_EVIDENCE` |
| 60403 | Történeti technikai FAIL · launcher exit 1, nulla natív evaluator-indítás | `.venv/PRIVATE_EVIDENCE` |
| 60403A | PASS · Windows venv redirector folyamatkapu javítása, 21/21 célzott ellenőrzés | `.venv/PRIVATE_EVIDENCE` |
| 60403B | PASS · első és egyetlen produkciós held-out értékelés | `.venv/PRIVATE_EVIDENCE/attempt-60403` |
| 60404 | PASS · független offline eredményaudit | `.venv/PRIVATE_EVIDENCE` |
| 60405 | PASS · tudományos elemzés | `.venv/PRIVATE_EVIDENCE` |
| 60406 | PASS · helyi mentés, izolált restore és külső visszatöltés | `.venv/PRIVATE_EVIDENCE` |
| 60407 | Dokumentációs lezárás és célzott konzisztencia-ellenőrzés | Ez a szakasz |

Az eredeti 9568-as PID pontos azonossága nyitott. A Windows venv redirector önazonosítási mechanizmusa ártalmatlan diagnosztikával reprodukálható volt. A célzott folyamatkapu-javítás megtartotta a független konkurens folyamatok blokkolását. A produkciós értékelési célt a 60403B teljesítette.

### Befagyasztott modell és tudományos eredmény

A `603-baseline-d-seed42` GalaxyGNN 6954 tanítható paraméteres, seed 42, 100 befejezett epoch. A kizárólag validation alapján kiválasztott best checkpoint indexe 94 (nullától), global step 73 720. Train batch 16, train-only balanced osztálysúlyok, Adam 0,001 learning rate, gradient clipping 1,0, scheduler nélkül. A testhalmaz a modell és checkpoint kiválasztása után került az értékelőhöz.

| Független referencia | SHA-256 |
|---|---|
| Baseline bemeneti config | `18fed9b6f8c22f20cb94846b032a2319e41982934b63084a3e5b829db08497b1` |
| Baseline manifest | `6a43eed670a078ee335fb42bf203eefd474971b3d1c76fc3a0c5d268181f8d81` |
| Baseline HEAD | `ac4552aae0f6e4823ef735f48ec8708e9717be928122c43c3c653acbdbc331c3` |
| Best checkpoint | `32fb0cdd1ca68045dc79aab9a67869773d51cf0d0b378a83f1ca67a643a7ba3f` |
| Produkciós referencia | `b00ac5ee646ba1d0881c579012d000b1599404fe4adbd9a208b1f664ec0903fb` |

| Metrika | Validation | Held-out test | Test − validation |
|---|---:|---:|---:|
| Macro F1 (elsődleges) | 0.39321821880833324 | 0.38404505496814456 | −0.917316 százalékpont |
| Accuracy | 0.3956374576908612 | 0.3919579105599399 | −0.367955 százalékpont |
| Balanced accuracy | 0.40925082240453914 | 0.39419899399712605 | −1.505183 százalékpont |
| Súlyozatlan cross-entropy | 1.6616238868771167 | 1.647477653591548 | −0.014146233285568632 |

Validationön 2659 mintából 1052 helyes és 1607 hibás, testen 2661 mintából 1043 helyes és 1618 hibás predikció született. A test macro F1 relatív eltérése −2.332843%. A közeli összmetrikák leíró generalizációs eredményt adnak egy seedre és egy rögzített splitre. A validation a checkpointválasztást is szolgálta. A túlilleszkedés mértéke és a különbségek statisztikai szignifikanciája nyitott.

Mind a tíz osztályban volt helyes testpredikció, minden metrikaérvényességi jelző `true`. A 8-as Edge-on without bulge F1-e a legmagasabb (0.630072), a 0-s Disturbed F1-e a legalacsonyabb (0.210526). A 4-es Cigar shaped smooth supportja 50, TP 20, FP 57, FN 30, recall 40%, precision 20/77. A 6 → 5 a leggyakoribb irányított hiba mindkét spliten, validation 81/274 és test 83/275. A train-only class weighting mellett jelentős osztálykülönbségek maradtak.

A train-majority test accuracy 0.14919203, macro F1 0.02596468. Az egyenletes véletlen referencia accuracyje és balanced accuracyje 0.1. A várható confusion matrixból számított macro F1 0.09556919, amely általánosan eltérhet a véletlen macro F1 egzakt várható értékétől. A részletes osztálymetrikákat és tévesztéseket a 60405 `report.md` fájlja tartalmazza. A `figures/` alkönyvtárban mind a 15 vizuálisan ellenőrzött PNG elérhető. A confusion matrix diagramok mindkét tengelyén a [Galaxy10 DECaLS adatgazda](https://github.com/henrysky/Galaxy10#introduction) és az [astroNN](https://astronn.readthedocs.io/en/stable/galaxy10.html#introduction) alapján hitelesített angol nevek szerepelnek.

### Technikai eredmény és offline hitelesítés

Egyetlen natív értékelés, launcher/evaluator exit 0/0. CPU float32, intra-op/inter-op 1/1, batch 4, LRU 1. A 2661 elfogadott minta 666 inference batchben érkezett, nulla hiány és duplikáció mellett. A cache 107 sikeres és 0 sikertelen betöltést, 2554 találatot és 95.978955% hit ratio-t adott. A subprocess-idő 32.656 s, a testbejárás és a végső integritás együtt 5.397 s, 493.09 minta/s. Ez összetett mérési szakasz. A minimum elérhető RAM 6.18 GiB, maximum commit 39.06%, mintavételezett working set/private bytes maximum 448.17/894.34 MiB, WARNING/CRITICAL 0/0. A külön CPU-számláló a redirectort mérte, így az evaluator CPU-kihasználtsága ebből nem állapítható meg. A natív stderr sikeres futás mellett `torch.jit.script` elavulási figyelmeztetést tartalmazott.

Az autoritatív v1 riport `PROJECT_ROOT\baseline-604\603-baseline-d-seed42\adf4006db4ab4c999f24e72ec0b109e3.json`, 33 185 bájt, SHA-256 `9d9b39622d9583b932f349377c73572a97819e09ff5980c31997782b5edb4e57`. A 60404 auditban 100/100 mátrixcella, mindkét CSV, és 33/33 újraszámítható metrika egyezett. A maximális float eltérés 0, az átlagok toleranciája 1 ULP. A sorrenddigest és a cache-minta függetlenül ellenőrzött. A CE aggregátuma konzisztens, a mintaszintű újraszámításhoz szükséges logitok és CE-értékek nem részei a riportnak. Az offline auditban nulla új evaluator indult. Egzakt inference-reprodukció nem igazolt.

### Külső mentés

A 60406 inkrementális készlet négy ZIP-ben 135 eredeti fájlt és 4 951 471 tömörítetlen bájtot őriz. A helyi izolált restore 135/135 méret- és hash-egyezést, bájtazonos riportot, 33/33 offline metrikaegyezést, konzisztens CE-aggregátumot és 15/15 megnyitható PNG-t adott. Mind a négy negatív kontrollt helyesen utasította el a visszatöltés-ellenőrző.

A hét fájl `held_out_604_report.zip`, `evidence_604_protocol_execution.zip`, `evidence_604_offline_audit.zip`, `evidence_604_scientific_analysis.zip`, `backup_manifest.json`, `RESTORE.md` és `SHA256SUMS.txt`. A teljes csomag 3 922 977 bájt. A manifest SHA-256 értéke `9cc958aabb7ea3a5f610204f7ce2a93a6fbcfb6449cda5f3e6c0fa0efb19ac55`. A checksumlista független SHA-256 értéke `335b5e089bb8e1bea070ff7ffd3c665ddb468537a0aa42f1fdd5ebcc9e1f33f8`.

A felhasználó 2026-12-09-én a Google Drive-ról ténylegesen visszatöltött csomagon `PASS: 7 files, 3922977 bytes` és exit `0` eredményt közölt. A külső visszatöltés-ellenőrzés PASS. A `PRIVATE_BACKUP` javasolt cél, a tényleges Drive-mappát külön nem igazolták vissza. A mentés az 581, 589, 594 és 603 csomagokra épül. Ezek jelenlegi külső elérhetősége, a teljes másik gépes visszaállítás és a tiszta környezet újratelepítése nyitott.

### A held-out halmaz használata

Az első produkciós testeredmény ismert és változatlanul megőrzendő. A jelenlegi testhalmaz ismétlődő hiperparaméter-hangolásra és modellkiválasztásra nem használható. Ha a megismert eredmények későbbi fejlesztési döntést befolyásolnak, az új modell végső független értékeléséhez új, érintetlen értékelési adatok szükségesek.

A 603 validation alapján nyitva maradt a többseedes reprodukálhatóság és tréningvariancia, a konvergencia, a hosszabb C–D összevetés, a learning rate, scheduler és clipping kontrollált vizsgálata, a modellkapacitás, gráfreprezentáció, node feature és metadata ablation. A morfológiai jellemzőtanulás közvetlen bizonyítása, a más felmérésre generalizálás és az egzakt inference-reprodukció külön vizsgálatot igényel. A 60407 új modellkonfiguráció kiválasztása nélkül zárult.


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

## 605. lépés – A projekt könyvtárstruktúrájának egységesítése

A 60501 felmérte a fizikai könyvtárneveket, az aktív útvonalakat és a történeti kötéseket. A 60502 rögzítette a kisbetűs célstruktúrát és a visszaállítási szerződést. A 60503 közös projektútvonalakat és kisbetűs szintetikus ellenőrzést vezetett be a `7f45b51` commitban. A 60504 a `063dae5` commitban `Source/` → `source/` átnevezést, egzakt importokat és a történeti cache hashpárjainak ellenőrzését rögzítette.

A 60505A ellenőrizte a fizikai inventárt, a 35 helyi mentési fájlt és a natív zárakat. A 60505B első kísérlete egy aktív notebook-kernel miatt az átnevezések előtt BLOCKED állapotban maradt. A megismételt ellenőrzés igazolta a kernel leállását. A `4d4aef5` commitban a három gyökér `galaxy/`, `cache/` és `runs/` névre került. Az 1649 fájl, 67 alkönyvtár és 2 905 075 009 bájt ugyanazon a köteten, fizikai azonossága megőrzésével maradt meg. A négy PNG változatlan blobbal került az új útvonalra. A produkciós HDF5, cache, runok és helyi bizonyítékok kívül maradtak a Git-indexen.

A 60506 teljes, szűretlen Windows-regressziója a `PRIVATE_HISTORY_REVISION` állapotot ellenőrizte a meglévő CPython 3.13.7 környezetben. Eredménye 2038 gyűjtött tesztből 2032 PASS, 6 SKIP, 0 FAIL, 0 ERROR és 0 deselected, tényleges exit 0. A skip-ek oka a Windows symlink-létrehozási jogosultság hiánya (WinError 1314). A JUnit által mért idő 2600.89 s, a figyelmeztetések száma 11641. A 455 erőforrásminta szerint a minimális elérhető RAM 5.12 GiB, a maximális rendszer-commit 16.69 GiB (45.24%). WARNING 0, CRITICAL 0. A 120 követett fájl futás előtti és utáni hashértéke egyezett.

Az izolált legacy restore forrásrevíziója az eredeti run manifestben rögzített `PRIVATE_HISTORY_REVISION`. A forrásfájlok helyi Git-blobokból, a baseline run eredeti bájtjai a hitelesített 603 ZIP-ből álltak helyre. Az izolált példány 455 fájlja 49412631 bájt. A natív run reader az eredeti abszolút run-útvonal kötése miatt `Run definition does not match the layout` hibával utasította el az izolált útvonalat. A natív záron belüli láncaudit a változatlan config, manifest és HEAD mellett sikerült. A run COMPLETED, 100 elfogadott epoch, 101 commit, best epoch 94 és last epoch 99. A best és last checkpoint biztonságos CPU-olvasása sikerült, a modell 6954 tanítható paramétere és a best validation macro F1 `0.39321821880833324` egyezett.

A 305 történeti és 711 quality batch fizikai leltára, a 609 runfájl statadatai, a hat történeti algoritmus-hashpár, a produkciós referencia és a 604 held-out riport egyezett. A hat run-zár és két cache-zár újra megszerezhető volt. A regresszió és a restore nem olvasott produkciós test gráfpayloadot, és nem indított produkciós tanítást vagy új held-out inference-t. A Windows ellenőrzést egzakt névalakú statikus ellenőrzés egészítette ki. Tényleges Linux-futtatás és teljes másik gépes környezet-helyreállítás nem történt.

A 60505B és a korábbi BLOCKED bizonyítékok megmaradtak. A 60506 naplói, a teljes regresszió, az izolált restore és a megőrzési ellenőrzés a `.venv/PRIVATE_EVIDENCE` könyvtárban találhatók. A 605 mérföldkő lezárult. A következő tervezett lépés a 606, a `Save/` törlése és az elavult aktív hivatkozások eltávolítása.

## 606. lépés – A legacy Save könyvtár eltávolítása

A felhasználó jóváhagyásával a közvetlen `PROJECT_ROOT\Save` könyvtár végleg megszűnt. Az öt ignorált CSV összesen 47 449 130 bájt logikai méretű volt. Alkönyvtár és követett fájl nem volt. A törlés előtt az egzakt útvonal, a fizikai azonosság, a folyamatállapot és a Windows DELETE hozzáférés ellenőrzése sikerült. Archívum, mentés és helyettesítő könyvtár nem készült.

A `DataPreparation.ipynb` két elavult, kikommentelt exportpéldája és a hozzájuk tartozó `Save/*.csv` ignore szabály megszűnt. A notebook végrehajtható kódja és mentett kimenetei változatlanok. A `Save` evaluator-kimenetként továbbra is védett, a negatív kontroll és a történeti hivatkozások megmaradtak. A szűkített tesztkör az útvonal- és publikációs védelmet, a `Save` negatív kontrollját, a konfigurációs defaultokat és az önálló evaluator CLI helpjét ellenőrizte. Eredménye 21 PASS, tényleges exit 0. A 60506 teljes regressziója változatlanul a lezárt forrásállapot bizonyítéka.

Az aktív könyvtárak neve `source/`, `galaxy/`, `cache/` és `runs/`. A három produkciós adatgyökér 1649 fájlja, 67 alkönyvtára és 2 905 075 009 bájtja fizikai azonosság, méret és mtime alapján egyezett. A külső `Evaluations/` fizikai leltára, a produkciós referencia és a 604 riport SHA-256 értéke egyezett. A tudományos algoritmusok, a Git-történet és a történeti provenance változatlanok.

A 606 bizonyítékai a `.venv/evidence-606-dd7c0e27c9e84704919552317815dbeb` könyvtárban találhatók. A 606 lezárult. A következő tervezett mérföldkő a 607, a publikus GitHub repository előkészítése.
