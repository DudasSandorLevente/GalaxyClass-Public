# GalaxyClass – projektkontextus

A történeti háttér forrása a GalaxyClass_devflow.pdf és a korábbi fejlesztési beszélgetés 514–580. lépése. Az 592-ben előállított teljes `quality_v1` gráfcache az 593 önálló validációján mindhárom bizonyítási szinten átment. Az 59308 lezárása és push-a teljesült a `PRIVATE_HISTORY_REVISION` commiton. Az 594 külső mentése bájtszinten és funkcionálisan visszaállítható a jóváhagyott forrásverzióval és a meglévő Python-környezettel. Az 59407 dokumentáció helyi commitja és push-a teljesült a `PRIVATE_HISTORY_REVISION` commiton (`Document verified external backup and isolated cache restoration`). Az 59504 kiindulásakor a helyi `master` és `origin/master` ezen a 87. commiton egyezett. [Mentés és visszaállítás](DEVELOPMENT_STATUS.md#594-lépés--ellenőrzött-külső-mentés-és-izolált-visszaállítás)

## Cél

Galaxisok osztályozása képi morfológia és csillagászati metaadatok alapján. A meglévő Neural Gas képfeldolgozásra építünk, a galaxisokat térbeli gráfként reprezentáljuk, majd GNN segítségével tanulható gráfembeddinget állítunk elő. A gráfembedding és a metaadatok egyesítése late fusion architektúrában történik.

## Környezet és komponensek

A helyi környezet Windows AMD64, PowerShell és CPython 3.13.7 alapú `.venv`. A közvetlen függőségek és a teljes verziópillanatkép verziókövetett. A PyTorch CPU-wheel eredeti forrása és a teljes tiszta újratelepítés igazolása nyitott. [Környezet-helyreállítás](ENVIRONMENT_SETUP.md)

- `Visualization.ipynb`: 11 cellás használati és vizualizációs bemutató az aktuális source API-kkal. A projekt `.venv` kerneléből a Run All öt train képet jelenít meg, egy Neural Gas gráfot épít, majd ugyanazzal a gráffal modell-forwardot futtat. A kétmintás, ideiglenes V2 bemutató alapértelmezetten kikapcsolt. A korábbi 60 cella a `1182cf1` commitból érhető el. Az automatizált regressziók elsődleges helye a `tests/`.
- `source/DataHandler.py`: HDF5-betöltés, sorrendtartó `selectByIndices()`, valamint a címkék és a nyers metaadatok képolvasás nélküli lekérése.
- `source/DatasetSplits.py`: rétegzett háromutas felosztás és a hat tömböt tartalmazó NPZ ellenőrzött mentése és betöltése.
- `source/MetadataPreprocessing.py`: train-alapú imputálás és standardizálás, transzformáció, valamint a joblib artefaktum ellenőrzött mentése és betöltése.
- `source/DatasetQuality.py`: a konstans RGB-képek szabálya, kizárási rekordok és az eredeti indextérben maradó származtatott splitek validálása.
- `source/QualityArtifacts.py`: aktív train sorokra illesztett előfeldolgozó és verziózott quality artefaktumok ellenőrzött publikálása és betöltése.
- `source/GraphDiagnostics.py`: strukturált gráfépítési és batchkontextus az eredeti kivétel megőrzésével.
- `source/ImageProcess.py`: kép-előfeldolgozás, CLAHE és pontmintavétel.
- `source/NeuralGas.py`: Neural Gas tanulás és vizualizáció, lokális sűrűség és kapcsolaterősség számítása.
- `source/FeatureExtraction.py`: Neural Gas-paraméterek, jellemzővektorok és CSV-export.
- `source/GraphProcessing.py`: izolált csúcsok eltávolítása.
- `source/GraphDataset.py`: Neural Gas-gráf konverziója címkézett PyG `Data` objektummá.
- `source/GalaxyGraphBuilder.py`: PyG gráfok, datasetek és batch-alapú cache előállítása és betöltése.
- `source/GraphCache.py`: közös V2 konfiguráció- és batch-validáció a cache építője, teljes betöltője és lazy betöltője számára.
- `source/GalaxyGNN.py`: GNN és MLP osztályozó.
- `source/CachedGalaxyDataset.py`: fájlonkénti lazy betöltés, LRU cache és számlálók.
- `source/BatchAwareSampler.py`: reprodukálható, cache-batch szerinti mintavételezés PyG DataLoaderhez.

## Képi és gráfreprezentáció

A dokumentált pipeline: 256×256 galaxiskép → előfeldolgozás és CLAHE → mintavételezett pontok → Neural Gas (kiindulásként 80 neuron) → izolált neuronok eltávolítása → lokális sűrűség → PyG gráf.

A gráf változó méretű, térbeli, sztochasztikus, és nem feltétlenül összefüggő. A `clean_weight` a neuronpozíciókat, a `clean_connection` a topológiát, a `weight_density` a pozíciókat és lokális sűrűséget tárolja. A `calculateStrength()` kapcsolaterősséget számít; a vizualizáció ezt külön színskálával mutatja. A sűrűség nem fizikai anyagsűrűség. Az élerősség nem automatikusan osztályozási fontosság.

A jelenlegi PyG reprezentáció `x` tenzorának `float32` oszlopai sorrendben: oszlopkoordináta / `width`, sorkoordináta / `height`, lokális sűrűség. A `2×E` alakú `edge_index` az irányítatlan éleket mindkét irányban és önhurok nélkül adja meg. A négy bemeneti metaadatból `(1, 4)` alakú `float32` tenzor készül, a `y` egyelemű egész címketenzor. Az élerősség szerepel a történeti vizualizációban és PyG-kísérletekben. A jelenlegi konverter és GNN az éltopológiát használja, az élerősség integrálása kísérleti irány.

## Modell

A `GalaxyGNN` alapértelmezésben két 64 dimenziós `GCNConv` réteget és `global_mean_pool` műveletet használ. A 64 elemű gráfembeddinghez négy metaadatot fűz. A 68 elemű bemenetből az MLP 32 elemű köztes rétegen át 10 osztálypontszámot állít elő. A `forward(graph, metadata)` egy gráfot és PyG-batch-et is fogad. A kis mintás előrecsatolást ellenőriztük. A modell betanítása és osztályozási teljesítménye nincs igazolva.

## Tréning-előkészítés

Az 595 tervezése és az 596 hitelesített tréningadat-infrastruktúrája lezárult. A változatlan produkciós quality V2 cache 17 733 gráfot tartalmaz 711 batchben. Az 59607 csak olvasó próbája 15 072 train és validation mintát fogadott el teljes lefedettséggel. [Interfészek, tesztek és adatfogyasztási mérés](DEVELOPMENT_STATUS.md#596-lépés--hitelesített-tréningadat-infrastruktúra)

Az 597 tréningmotor lezárult. A változatlan, 6954 tanítható paraméteres GalaxyGNN CPU/`float32` alapon, hitelesített train és validation menetekkel működik. Az Adam numerikus ellenőrzései, a súlyozatlan és opcionálisan súlyozott loss, a teljes splitmetrikák és a validation állapotmegőrzése szintetikus integrációban igazolt. [Tréningmotor szerződése](DEVELOPMENT_STATUS.md#597-lépés--ellenőrzött-tréningmotor)

Az 598 monitorozás lezárult. A tréningmotor mellett rendelkezésre áll az immutable v1 metrikarekord, a determinisztikus JSONL/CSV export és az attemptenkénti TensorBoard-, progress- és erőforrás-monitorozás. Az 59807-ben a súlyozott és súlyozatlan szintetikus futások tudományos eredményei observer nélkül, Disabled és Required módban pontosan egyeztek. Az 59808 teljes regressziójában 1455 teszt sikerült, 3 ismert Windows-jogosultsági skip mellett, köztük mind a 413 tréningmotor- és monitorozási teszt. [Monitorozási szerződés és bizonyítékok](DEVELOPMENT_STATUS.md#598-lépés--ellenőrzött-tréningmonitorozás)

Az 599 lezárult. A CPU tréning CLI hitelesített konfigurációt, writer lockot, bootstrap és epochhatári checkpointot, atomi HEAD-et, explicit resume-ot és RNG-helyreállítást használ. Az elfogadott láncból újraépíthető a JSONL és CSV, a TensorBoard attemptenként elkülönül. A folyamatközi egzakt egyezés egyszálas, determinisztikus CPU-konfigurációra, szintetikus adatokra és súlyozatlan loss-ra igazolt. A 600 lezárult. A trainer mellett önálló evaluator CLI érhető el hitelesített test-only adathozzáféréssel, autoritatív best modellel és atomi JSON-publikációval. Az elfogadás szintetikus adatokon igazolt. A [601 produkciós CPU-benchmark](DEVELOPMENT_STATUS.md#601-lépés--produkciós-cpu-benchmark) lezárult. Az első teljes quality_v1 train és validation epoch 25,307 s alatt futott le, hiteles checkpointtal és TensorBoard-publikációval. A vizsgált teljesítményjelöltek közül a 2/1 CPU szál és 64/64 batch ajánlott, LRU=1, workers=0, determinisztikus CPU float32 és required TensorBoard mellett. A [602 kontrollált produkciós kísérletei](DEVELOPMENT_STATUS.md#602-lépés--kontrollált-produkciós-tanítási-kísérletek) lezárultak. Négy train/validation runban összesen 80 epochot fogadott el a HEAD. A változatlan best validation macro F1 szerinti rangsor D > C > B > A. A [603 produkciós baseline](DEVELOPMENT_STATUS.md#603-lépés--produkciós-galaxygnn-baseline) lezárult a D-alapú, 100 epochos runnal és a visszaellenőrzött külső mentéssel. A validáció alapján kijelölt best checkpoint az epoch 94, macro F1 értéke 0,39321821880833324. A [604 első független produkciós held-out értékelése](DEVELOPMENT_STATUS.md#604-lépés--független-produkciós-held-out-értékelés) lezárult. A 60403 történeti technikai FAIL (0 natív indítás), a 60403B az egyetlen sikeres produkciós értékelés. Az epoch 94 test macro F1 értéke 0.38404505496814456 (2661 minta). A 60404 offline audit és a 60406 Google Drive-ról visszatöltött mentés ellenőrzése PASS. [Evaluator és elfogadási bizonyítékok](DEVELOPMENT_STATUS.md#600-lépés--független-held-out-evaluator) [Az 599 szerződése és bizonyítékai](DEVELOPMENT_STATUS.md#599-lépés--checkpoint-resume-és-tréning-cli)

Az első produkciós held-out eredmény ismert, az eredeti riport változatlanul megőrzendő. A jelenlegi testhalmaz ismétlődő hiperparaméter-hangolásra és modellkiválasztásra nem használható. Ha a megismert eredmények későbbi fejlesztést befolyásolnak, az új modell végső független értékeléséhez új, érintetlen értékelési adatok szükségesek.

Nyitott a learning rate, weight decay, Adam vagy AdamW, scheduler, clipping, loader-batchméret, CPU thread-szám, epochlimit, early stopping min_delta és patience, osztálysúlyozás, a monitorozás produkciós gyakorisága és a checkpoint retention. A többepochos tréningsebesség, a konvergencia és a végleges prediktív teljesítmény mérésre vár. [Elfogadott szerződés](DEVELOPMENT_STATUS.md#595-lépés--véglegesített-tréningarchitektúra)

## Metaadatok és reprodukálhatóság

A négy mező sorrendje `ascension`, `declination`, `scale`, `redshift`, a HDF5-ben rendre `ra`, `dec`, `pxscale`, `redshift`. A `SimpleImputer(strategy="median")` a nyers train sorokra, a `StandardScaler` az imputált train sorokra illeszkedik. A validation és test halmazon csak transzformáció fut.

A történeti notebook két, osztálycímke szerint rétegzett `train_test_split` hívással állította elő a 70/15/15 felosztást, 160-as random state-tel. Az eljárás az 585. lépéstől a `DatasetSplits.py` modulban érhető el. Az ellenőrzött helyi felosztás 17 736 galaxisból áll. A train 12 415, a validation 2 660, a test 2 661 sort tartalmaz. Az indexek, címkék, metaadatok és gráfok sorrendjének összhangját meg kell őrizni. [API és validáció](DEVELOPMENT_STATUS.md#befejezett-585-lépés--datasetlogika-és-automatizált-tesztek)

## Helyi adatok és mentések

A notebook a projekt gyökeréhez viszonyított `galaxy/Galaxy10_DECals.h5` bemenetet használja. A HDF5-re a `/galaxy/*.h5`, a kanonikus és quality split-artefaktumokra, valamint mindkét gráfcache-re a gyökérhez kötött `/cache/` Git-ignore szabály vonatkozik. Az 594 visszatöltéssel igazolta a kanonikus HDF5, a split- és preprocessing-artefaktumok, valamint a quality és történeti cache megőrzését. Az izolált példányon az I–II. szint és a fogyasztói integráció PASS. A III. szint az eredeti fizikai példányhoz kötött. A tiszta Python-újratelepítés továbbra is nyitott. [Külső referenciák és restore](DEVELOPMENT_STATUS.md#594-lépés--ellenőrzött-külső-mentés-és-izolált-visszaállítás)

A verziókövetett projekt privát GitHub-repositoryban érhető el, a `master` upstreamje `origin/master`. A GitHub-integráció során a felhasználó a `c29901c` commitnál ellenőrizte a távoli egyezést. Az ignorált helyi fájlokat a GitHub-checkout nem tartalmazza. A két split-artefaktum és a jelenlegi helyi HDF5 rendelkezik felhasználó által visszatöltéssel ellenőrzött Google Drive-mentéssel. Összméretük 2735532554 bájt. [GitHub-integráció](DEVELOPMENT_STATUS.md#github-integráció--2026-11-26)

| Helyi fájl | Ellenőrzött méret | SHA-256 |
|---|---:|---|
| `cache/splits/dataset_splits.npz` | 264 381 bájt | `bb5659dca33e18281273e19cf022a4434d155458d281aa1fd5c9a9de7c44c375` |
| `cache/splits/metadata_preprocessing.joblib` | 754 bájt | `d6e1ae4e4c2f4bd792b6500571f831f0a460734f94b387cc503c8212937935bd` |

- Az 579. lépés (56. cella) a fenti HDF5-ből előállított három index- és három előfeldolgozott metaadattömböt menti `np.savez_compressed` használatával. Meglévő célfájlnál leáll. Az 580. lépés (57. cella) `allow_pickle=False` beállítással olvas, és a korábbi cellák memóriabeli tömbjeihez, illetve címkeszámához hasonlít.
- Az 581. lépés (58. cella) a nyers HDF5-metaadatokat és a mentett NPZ-t együtt használja. Hiányzó `joblib` fájlnál a mentett train indexekkel illeszt, mindhárom transzformált tömb pontos egyezése esetén ment. Meglévő fájlnál az előfeldolgozókat, a mezősorrendet, a scikit-learn verzióját és a három tömb egyezését ellenőrzi. A helyi mentés verziója 1.9.1. Saját, megbízható `joblib` fájlt használjunk.
- Az 582. lépés (59. cella) önálló, csak olvasási validáció. A két mentést SHA-256 ellenőrzés után tölti be, majd a nyers metaadatokat a mentett indexsorrendben, újraillesztés nélkül transzformálja. A felhasználó notebookfuttatása mindhárom halmazon pontos egyezést igazolt.
- A két fenti artefaktum 2026-11-26-i külső biztonsági mentése a Google Drive `PRIVATE_BACKUP/splits/` könyvtárában van. A felhasználó manuális visszatöltés után PowerShellben ellenőrizte és átadta az eredményeket. Mindkét méret és SHA-256 hash egyezett a fenti helyi értékekkel. A validáció részleteit a [fejlesztési státusz](DEVELOPMENT_STATUS.md) rögzíti. Az eredeti HDF5 azonosságának ellenőrzése továbbra is nyitott.

## Gráfgenerálás és cache

A `build_galaxy_dataset(images, labels, metadata, **graph_params)` előfeldolgozott metaadatokat kap. Az egyetlen támogatott gráfcache-formátum a V2. A fingerprint a teljes HDF5 SHA-256 azonosítóját, a formátumverziót, a batchméretet, az effektív gráfparamétereket, valamint a normalizált indexek és metaadatok alakját és sorrendérzékeny tartalmát fedi le. Az építő a kész batch-eket kihagyja, a hiányzó batch-eket ideiglenes fájlon keresztül menti. A teljes és a lazy betöltő a hívó által önállóan kiszámított elvárt fingerprintet igényli. A közös validáció a betöltés előtt ellenőrzi a konfigurációt és a szükséges fájlokat, a batch elemszámát pedig betöltéskor. [API és konfiguráció](DEVELOPMENT_STATUS.md#befejezett-584-lépés--forrásellenőrzött-v2-gráfcache)

A `CachedGalaxyDataset` inicializáláskor a konfigurációt és a batch-fájlok meglétét ellenőrzi. A gráfokat az első hozzáféréskor tölti be. A `max_cached_batches` korlát elérésekor a legrégebben használt batch esik ki. A találati és betöltési számlálók mérhetők. A `BatchAwareSampler` a seed és az explicit `set_epoch()` alapján keveri a batch-eket, majd az azokhoz tartozó indexeket. Minden index egyszer kerül sorra, egy cache-batch indexei egybefüggően jelennek meg. PyG DataLoaderben a sampler mellé nem kapcsolunk `shuffle=True` beállítást.

Az 587. lépésben eltávolítottuk a V2 előtti helyi benchmarkcache-eket. Csak megbízható saját gráfcache-t töltsünk be. A V2 fingerprint a bemenetet azonosítja, a pickle-alapú `.pt` fájlok integritását független hashreferenciához kötött leltárral ellenőrizzük. [Törlési leltár és validáció](DEVELOPMENT_STATUS.md#befejezett-587-lépés--történeti-gráfcache-ek-eltávolítása)

Az 583. lépés 60. notebookcellája elkülönített train, validation és test cache-eket validált az akkori API-val. Az 584. lépés bevezette a kötelező teljes HDF5-forrásazonosítást, amelyet kis fixture-ökön teszteltünk. Az 588. lépés öt egyező olvasással azonosította a jelenlegi, 2735267419 bájtos helyi HDF5-öt. SHA-256: `19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571`. Az eredeti letöltéssel való történeti azonosság nyitott. A jelenlegi helyi HDF5 Google Drive-mentését a felhasználó 2026-11-28-án visszatöltéssel ellenőrizte. A megerősített HDF5 mentési mappa `PRIVATE_BACKUP/`. A méret és a SHA-256 egyezett. [Mentési eredmények](DEVELOPMENT_STATUS.md#befejezett-589-lépés--perzisztens-gráfgenerálás-előkészítése) Az elfogadott perzisztens V2 kiindulópont a 25-ös cache-batchméret, külön splitkönyvtárak, közös DataHandler és egybatch-es LRU. [Projektadatos validáció és becslések](DEVELOPMENT_STATUS.md#befejezett-588-lépés--projektadatos-v2-validáció-és-erőforrásmérés) [Validációs eredmény](DEVELOPMENT_STATUS.md#befejezett-584-lépés--forrásellenőrzött-v2-gráfcache)

A `scripts/build_graph_cache.py` eredeti futásából a `cache/graphs_v2/` alatt 305 train batch és 7625 gráf maradt meg. A `cache/splits/quality_v1/` három artefaktuma a három dokumentált konstans RGB-kép kizárását, a megtartott split-tagságot és sorrendet, valamint a 12 413 aktív train sorra illesztett előfeldolgozót rögzíti.

A `scripts/migrate_graph_cache.py` állította elő a végleges `cache/graphs_v2_quality_v1/` cache-t. A 3-as cache manifest és a 2-es batch-leltár külön rögzíti a történeti gráfépítést, a kizárólag metaadatcserével végzett migrációt és az új generálást. A V2 formátum és fingerprint megmaradt. A teljes cache 711 batch-ben 17 733 gráfot tartalmaz, ebből 7625 migrált és 10 108 generált. [Produkciós referenciák és audit](DEVELOPMENT_STATUS.md#592-lépés--produkciós-quality-gráfcache)

A `scripts/validate_graph_cache.py` a független `references/quality_v1.production.json` alapján, csak olvasási zárakkal ellenőrzi a teljes quality tartalmat és a fogyasztói integrációt. Opcionálisan összeveti a történeti cache-t, valamint hitelesített E4 inventárral a 305 migrált batch jelenlegi fizikai azonosságát. A sikeres 59307 futás mind a négy ellenőrzésre PASS állapotot adott. A fogyasztói próba a lazy datasetet, egybatch-es LRU-t, samplert, DataLoadert és a véges CPU GNN-forwardot igazolja. A modell betanítása és értékelése későbbi munkacsomag. [CLI és elfogadási bizonyítékok](DEVELOPMENT_STATUS.md#593-lépés--produkciós-gráfcache-validáció)

A jelenlegi layout gyökerei a `source/`, `galaxy/`, `cache/` és `runs/`. A kód és a notebookok aktív útvonalai ezeket használják. A `.venv/` és a külső `Evaluations/` megmaradt. A 606 során a legacy `Save/` könyvtár megszűnt. Az evaluator továbbra is védi ezt az útvonalat. [Eltávolítási ellenőrzés](DEVELOPMENT_STATUS.md#606-lépés--a-legacy-save-könyvtár-eltávolítása) A 605 teljes Windows-regressziója és az elkülönített, történeti forrásrevízióhoz kötött baseline-audit sikeres. A régi manifestek abszolút útvonalai és a tudományos eredmények változatlanok. [Migrációs és visszaállítási bizonyítékok](DEVELOPMENT_STATUS.md#605-lépés--a-projekt-könyvtárstruktúrájának-egységesítése)

## Kutatási irányok (nem kész funkciók)

- Gráf-only, metadata-only és kombinált modellek összehasonlítása azonos felosztáson.
- Élsúlyok és további node/edge feature-ök; GAT/GINE alternatívák.
- Geometriai görbület, kiralitás, radiális és tangenciális komponensek, anizotrópia, fokszám, komponensek, ciklusok és sűrűséggradiens.
- A felhasználó ötlete: AB élhez viszonyítva a két végpont szomszédainak oldalisága és súlyozott összegzése. Ez geometriai mutató, nem fizikai perdület. A végleges definíció nincs itt rögzítve; az irányítatlan utak előjelkioltását és a képi koordinátarendszert figyelembe kell venni.
- Forgatási érzékenység, izolált neuronok eltávolításának hatása, sztochasztikus gráfok reprodukálhatósága, metaadatokból eredő torzítás.

## Forráshelyek

GalaxyClass_devflow.pdf: 1–12. oldal (gráf és GNN alapok), 13–19. oldal (morfológiai ötletek), 32–35. oldal (late fusion), 48–52. oldal (embedding és modell), 101–116. oldal (metaadatok), 130–165. oldal (cache), 234–236. oldal (split mentése). A teljes fejlesztési státusz külön dokumentumba kerül.
