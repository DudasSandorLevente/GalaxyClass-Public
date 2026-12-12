# GalaxyClass – fejlesztési ütemterv

Az ütemterv történeti alapja a GalaxyClass_devflow.pdf 514–580. lépése. A további feladatok sorrendje javaslat.

## Az 581. lépés lezárva

A medián imputert és a standardizálót a mentett train felosztás alapján illesztettük, majd a `Cache/splits/metadata_preprocessing.joblib` fájlba mentettük. A cella újrafuttatáskor visszatölti és ellenőrzi a meglévő mentést. Külön Python-folyamatban mindhárom felosztás transzformált metaadatai elemenként pontosan egyeztek a mentett tömbökkel. A részletes eredményeket a `DEVELOPMENT_STATUS.md` rögzíti.

## Az 582. lépés lezárva

A felhasználó által futtatott önálló 59. notebookcella mindhárom halmazon pontos metaadat-egyezést igazolt, a mentett indexsorrend és a két split-artefaktum megőrzésével. [Validációs eredmény](DEVELOPMENT_STATUS.md#befejezett-582-lépés--önálló-visszatöltési-validáció)

## Az 583. lépés lezárva

Az önálló 60. notebookcella három elkülönített kis mintás cache építését, visszatöltését és újrafelhasználását igazolta. [Validációs eredmény](DEVELOPMENT_STATUS.md#befejezett-583-lépés--elkülönített-kis-mintás-gráfcache-ek)

A lokális Git-rendezés lezárult. Az A–H commitokat és a végső audit eredményét a [fejlesztési státusz](DEVELOPMENT_STATUS.md#git-rendezés-és-célzott-validációk) rögzíti.

## Jóváhagyott refaktorálási sorrend

584. Egységes V2 cache-architektúra és célzott pytest regressziók. **Lezárva.** [Validációs eredmény](DEVELOPMENT_STATUS.md#befejezett-584-lépés--forrásellenőrzött-v2-gráfcache)
585. Automatizált tesztelés és a split-, preprocesszor- és perzisztencialogika áthelyezése. **Lezárva.** [Validációs eredmény](DEVELOPMENT_STATUS.md#befejezett-585-lépés--datasetlogika-és-automatizált-tesztek)
586. A `Visualization.ipynb` újraszervezése az aktuális API-k köré. **Lezárva.** [Validációs eredmény](DEVELOPMENT_STATUS.md#befejezett-586-lépés--vizualizációs-notebook)
587. A nyolc történeti benchmarkcache-fájl eltávolítása a két kanonikus split-artefaktum megőrzésével. **Lezárva.** [Validációs eredmény](DEVELOPMENT_STATUS.md#befejezett-587-lépés--történeti-gráfcache-ek-eltávolítása)
588. Projektadatos V2 integrációs validáció, notebookpróba és erőforrásmérés. **Lezárva.** [Mérések és elfogadott kiindulópont](DEVELOPMENT_STATUS.md#befejezett-588-lépés--projektadatos-v2-validáció-és-erőforrásmérés)

Az 584–588. refaktorálási szakasz lezárult.

## A perzisztens gráfcache ütemterve

589. **Lezárva.** Előkészítés, műszaki audit, elfogadott architektúra és visszatöltéssel ellenőrzött HDF5-mentés. [Audit és mentés](DEVELOPMENT_STATUS.md#befejezett-589-lépés--perzisztens-gráfgenerálás-előkészítése)
590. **Lezárva.** Önálló generálóprogram, célzott auditjavítások és automatizált validáció. [CLI és teszteredmények](DEVELOPMENT_STATUS.md#befejezett-590-lépés--folytatható-v2-gráfcache-cli)
591. **Lezárva.** Kis mintás Windows-folyamatintegráció, írózár, 13 kényszerített leállítási határpont, öt kézi Ctrl+C próba és resume-integritás. [Audit és teszteredmények](DEVELOPMENT_STATUS.md#befejezett-591-lépés--windows-folyamatintegráció-és-megszakítás)
592. **Produkció és tartalmi audit lezárva (59201–59205).** A quality V2 cache 711 batch-ben 17 733 gráfot tartalmaz. Az 59206 adminisztratív lezárása a dokumentáció jóváhagyott commitjával válik véglegessé. [Produkciós eredmények](DEVELOPMENT_STATUS.md#592-lépés--produkciós-quality-gráfcache)
593. **Lezárva.** A produkciós CLI-validáció mindhárom bizonyítási szintje és a fogyasztói integráció PASS. Az 59308 dokumentáció commitja és push-a teljesült. [CLI, eredmény és bizonyítékok](DEVELOPMENT_STATUS.md#593-lépés--produkciós-gráfcache-validáció)
594. **Lezárva.** A privát külső mentés, a hitelesített visszatöltés és az 1208 fájlos izolált, funkcionális visszaállítás PASS. Az 59407 dokumentáció commitja és push-a teljesült a `PRIVATE_HISTORY_REVISION` commiton. [Mentési referenciák és restore](DEVELOPMENT_STATUS.md#594-lépés--ellenőrzött-külső-mentés-és-izolált-visszaállítás)

Az 595 tréningarchitektúrája, az 596 hitelesített tréningadat-infrastruktúrája, az 597 ellenőrzött tréningmotor és az 598 tréningmonitorozás lezárult. Az 599 checkpoint, resume és tréning CLI lezárult a vizsgált szintetikus hatókörben. A 600 evaluator és integráció lezárult szintetikus hatókörben. A 601 produkciós CPU-benchmark lezárult. A 602 kontrollált produkciós kísérletei lezárultak. A 603 produkciós baseline lezárult. A 604 első független produkciós held-out értékelése és dokumentációja lezárult. A következő mérföldkő még nem indult.

A privát GitHub-integráció elkészült. A felhasználó a `c29901c` commitnál ellenőrizte a helyi és távoli `master` egyezését. [Integrációs eredmények](DEVELOPMENT_STATUS.md#github-integráció--2026-11-26)

## Teljes gráfgenerálás előkészítése

A PDF 234–243. oldalán dokumentált cél a reprodukálható, újraindítható teljes gráfgenerálás. A split mentése és az ugyanazon notebook-munkamenetben végzett visszatöltési teszt sikeres volt (579–580).

- Az 588. lépés megállapította a jelenlegi helyi HDF5 teljes SHA-256 értékét. A felhasználó az 589. lépésben visszatöltéssel ellenőrizte a jelenlegi helyi HDF5 külső mentését. Az eredeti letöltés történeti azonossága nyitott.
- A közvetlen Python-függőségek és a helyi környezet verziópillanatképe rögzítve van. A PyTorch CPU-wheel eredeti forrásának megállapítása és a tiszta újratelepítés ellenőrzése nyitott. [Környezet-helyreállítás](ENVIRONMENT_SETUP.md)
- A teljes történeti notebook egyben futtatása nincs igazolva. A split és az előfeldolgozó-mentés külső biztonsági másolatát a felhasználó 2026-11-26-án visszatöltéssel és SHA-256 ellenőrzéssel validálta. A mentés helyét és a helyi függőségeket a [projektkontextus](PROJECT_CONTEXT.md#helyi-adatok-és-mentések) írja le.
- A split és a mentett előfeldolgozók együttes, külön Python-folyamatban végzett ellenőrzése sikerült az 581. lépésben.
- A batch-alapú cache kis mintás ellenőrzése sikerült az 583. lépésben, a V2 regressziók az 584. lépésben. Az 588. lépés a kanonikus futáshoz 25-ös batchméretet, 711 batch-et, becsült 7,04 órát és 79,8 MiB logikai méretet adott. Az 592. lépés a tényleges quality eredményeket és az egyszeri auditot rögzíti. A fizikai lemezfoglalást külön nem mértük.
- A gráfalgoritmus és a függőségek verzióváltozásához kötött cache-érvényességi szabályok meghatározása még nyitott.
- A 17 736 galaxis felosztása: train 12 415, validation 2 660, test 2 661. Megőrizni az indexek sorrendjét és a metaadatok hozzárendelését.
- A többórás teljes generálást csak külön jóváhagyás után indítani. A cache-konfiguráció eltéréseit nem szabad figyelmen kívül hagyni.

## Modell tanítása és értékelése

Az [elfogadott tréningarchitektúra](DEVELOPMENT_STATUS.md#595-lépés--véglegesített-tréningarchitektúra) a meglévő GalaxyGNN-t és a validált quality V2 cache-t használja.

| Lépés | Státusz |
|---|---|
| 59501 – Kiindulási audit | Teljesítve |
| 59502 – Tréningarchitektúra tervezése | Teljesítve |
| 59503 – Architekturális döntések véglegesítése | Teljesítve |
| 59504 – Dokumentáció és Git-lezárás | Teljesítve |

A 600–604 lezárult. A 604 a befagyasztott baseline és az integritási és splitizolációs kapuk teljesülése után, külön jóváhagyással futott.

| Lépés és cél | Függőség és fő hatókör | Elfogadási kapu és szükséges teszt | Fő kockázat |
|---|---|---|---|
| 596 – Hitelesített tréningadat-belépés | **Lezárva.** Hitelesített preflight, batch-loader, dataset, PyG loader és tényleges lefedettség. | Szintetikus integráció és Windows-próbák, teljes produkciós train és validation adatfogyasztás. [Bizonyítékok](DEVELOPMENT_STATUS.md#596-lépés--hitelesített-tréningadat-infrastruktúra) | A tréningmotor, a generátorállapot visszaállítása és a checkpoint későbbi munkacsomagok része. |
| 597 – Tréningmotor, loss, optimizer és metrikák | **Lezárva.** Hitelesített train/eval ciklus, Adam, numerikus védelem, CE-aggregáció, teljes splitmetrikák. | Két szintetikus train/validation epoch, célzott hibapróbák, teljes regresszió 1256 sikeres és 3 skip, 214/214 tréningmotor-teszt. [Bizonyítékok](DEVELOPMENT_STATUS.md#597-lépés--ellenőrzött-tréningmotor) | A produkciós teljesítmény és pontosság mérése későbbi feladat. |
| 598 – TensorBoard és tartós tréningmonitorozás | **Lezárva.** Verziózott epochrekord, JSONL/CSV export, attemptenkénti TensorBoard, progress és erőforrás-telemetria. | Szintetikus train/validation integráció, event-visszaolvasás, writerhiba és megszakítás, teljes regresszió. [Bizonyítékok](DEVELOPMENT_STATUS.md#598-lépés--ellenőrzött-tréningmonitorozás) | Böngészős megjelenítés és produkciós overhead mérése későbbi feladat. |
| 599 – Checkpoint, resume, modellkiválasztás, early stopping és tréning CLI | **Lezárva.** Hitelesített run, checkpoint, autoritatív HEAD, explicit visszaállítás és attempt monitorozás. | Szintetikus folyamatközi egzakt egyezés, Windows hard-kill és fizikai Ctrl+C, teljes regresszió. [Bizonyítékok](DEVELOPMENT_STATUS.md#599-lépés--checkpoint-resume-és-tréning-cli) | A produkciós teljesítmény, memóriaigény és konvergencia nyitott. |
| 600 – Integrációs és smoke tesztek, külön test evaluator | **Lezárva.** Hitelesített test-only evaluator, best checkpoint, kanonikus JSON és atomi publikáció. | Teljes projektregresszió, két tényleges Windows CLI integráció és 10/10 zárverseny- és megszakítási próba. [Evaluator és elfogadási bizonyítékok](DEVELOPMENT_STATUS.md#600-lépés--független-held-out-evaluator) | A tudományos elfogadás szintetikus adatokra vonatkozik. |
| 601 – Első teljes produkciós epoch és CPU-benchmark | **Lezárult.** Egy teljes produkciós train+validation epoch elfogadva (25,307 s, teljes CLI 67,349 s), ellenőrzött checkpointtal és required TensorBoarddal. | Lefedettség, véges mutatók, idő, throughput, memória és cache-számlálók tényleges mérése. | Környezeti zaj, memória- vagy I/O-korlát, túl korai extrapoláció. |
| 602 – Rövid kontrollált próba-tréning | **Lezárult.** Négy friss, 20 epochos produkciós train/validation run a batchméret és a train-only balanced loss 2×2 mátrixához. | Véges epochmetrikák, változatlan input, visszatöltés, megismételhető döntések és elfogadható erőforrás-használat. | Instabilitás, túlillesztés, resume-eltérés vagy hibás kiválasztás. |
| 603 – Produkciós baseline tréning | **Lezárult.** D-alapú baseline, 100 elfogadott epoch, epoch 94 best checkpoint, hitelesített export és külső mentés. | Lezárt run, visszaolvasható checkpoint és metrikatörténet, teljes lefedettség, megőrzési ellenőrzés. | Hosszú futás megszakadása, erőforráskimerülés, adatszivárgás. |
| 604 – Független produkciós held-out értékelés | **Lezárva.** Epoch 94, 2661 testminta, macro F1 0.38404505496814456. | Egyszeri natív értékelés, offline audit és visszatöltéssel igazolt külső mentés. | Az eredeti testeredmény befagyasztott. |

A 601 teljesítményajánlása a vizsgált jelöltek között 2/1 CPU szál, 64/64 batch, LRU=1, workers=0, determinisztikus CPU float32 és required TensorBoard. A 602 teljes 2×2 mátrixa alapján a best validation macro F1 rangsor D > C > B > A. A 603 a D-alapú konfigurációval, 100-as epochlimittel, 20-as patience és 0,001 min_delta mellett lezárult. [A 602 eredményei és a 603 előzetes iránya](DEVELOPMENT_STATUS.md#602-lépés--kontrollált-produkciós-tanítási-kísérletek) A 600 evaluatorának fejlesztése szintetikus ellenőrzésre terjed ki. A produkciós test split értékelése a 60403B-ben teljesült.

Az 598 és 599 közös elsődleges adata a commitált epochrekord. Az 598 a megjelenítést és a származtatott exportokat, az 599 az elfogadási commitpontot kezeli. A 600 integrációja lezárult a vizsgált szintetikus hatókörben. A 603 tényleges CLI-ideje 2277,198 s. [Baseline és külső mentés](DEVELOPMENT_STATUS.md#603-lépés--produkciós-galaxygnn-baseline)

A 604 teljesítése a 60401-ben előzetesen rögzített protokoll alapján történt. [Részletes bizonyítékok](DEVELOPMENT_STATUS.md#604-lépés--független-produkciós-held-out-értékelés).

| Lépés | Eredmény |
|---|---|
| 60401 | Tesztelési protokoll és az epoch 94 checkpoint véglegesítése |
| 60402 | Evaluator preflight, integritás és erőforráskapuk |
| 60403 | Történeti technikai FAIL, nulla natív evaluator-indítás |
| 60403A | PASS, Windows venv redirector folyamatkapu javítása, 21/21 célzott ellenőrzés |
| 60403B | PASS, az első és egyetlen natív produkciós értékelés |
| 60404 | Eredményhitelesítés és reprodukálhatósági audit |
| 60405 | Tudományos elemzés |
| 60406 | PASS, izolált restore és a Google Drive-ról visszatöltött hét fájl hitelesítése |
| 60407 | Dokumentációs lezárás |

Az első produkciós held-out eredmény ismert, az eredeti riport változatlanul megőrzendő. A jelenlegi testhalmaz ismétlődő hiperparaméter-hangolásra és modellkiválasztásra nem használható. Ha a megismert eredmények későbbi fejlesztést befolyásolnak, az új modell végső független értékeléséhez új, érintetlen értékelési adatok szükségesek.

A 603 igazolta a baseline végrehajtását és a D-pálya első 20 epochjának egzakt reprodukcióját a vizsgált CPU-környezetben. A 604 rögzítette a held-out teljesítményt. Nyitott a többseedes és eltérő környezetű reprodukálhatóság, valamint a monitorozás stabil nettó többletköltsége.

## A projektstruktúra lezárása

| Mérföldkő | Állapot | Hatókör |
|---|---|---|
| 605 | **Lezárva.** | Kisbetűs layout, teljes Windows-regresszió és izolált legacy baseline-audit. [Bizonyítékok](DEVELOPMENT_STATUS.md#605-lépés--a-projekt-könyvtárstruktúrájának-egységesítése) |
| 606 | **Lezárva.** | A legacy `Save/` archiválás nélküli törlése és az elavult exportpéldák eltávolítása. [Ellenőrzés](DEVELOPMENT_STATUS.md#606-lépés--a-legacy-save-könyvtár-eltávolítása) |
| 607 | Folyamatban. | A publikus repository előkészítése. |
| 60702E2A–D | **Lezárva.** | Önálló Windows CPU-környezet, publikus történeti tesztek, generált quality cache, szintetikus training–resume–evaluation és teljes regresszió. [Eredmények és korlátok](DEVELOPMENT_STATUS.md#60702e2ad) |
| 60702F | Következő, még nem indult el. | Licencelés és attribúció külön munkacsomagban. |
| 608 | Tervezett. | Végső ellenőrzés és publikálás. |

## Későbbi összehasonlító kísérletek

A PDF 34–35. oldala három összehasonlítást javasol: csak gráf (GNN + MLP), csak metaadatok (MLP), illetve gráf + metaadatok (late fusion). Az égbolti koordináták felmérési torzítást hordozhatnak. A BatchAwareSampler tanulásra gyakorolt hatása még nem igazolt; ezt is érdemes vizsgálni.

## Kutatási irányok – nem implementációs utasítások

A PDF 18., 25., 35., 47. és 107. oldalán felvetett lehetőségek:
- Topológia, geometria és explicit morfológiai jellemzők külön hozzájárulásának vizsgálata.
- Lokális görbület, kiralitás/csavarodás, radiális eloszlás, anizotrópia, fokszámeloszlás, komponensek, ciklusok, lokális sűrűséggradiens.
- Lokális node feature és globális galaxisszintű jellemzők összehasonlítása; élerősségek és alternatív pooling.
- Forgatásfüggetlenség vizsgálata; a hiányzó redshift jelzőváltozója mint opcionális későbbi kísérlet.

Ezek hipotézisek és kísérleti irányok, nem igazolt eredmények. A baseline elkészülte előtt ne bővítsük automatikusan az architektúrát.

## Munkamódszer

Kövesd az AGENTS.md szabályait. A DEVELOPMENT_STATUS.md dokumentálja a lezárt lépéseket. A PROJECT_CONTEXT.md a szakmai hátteret tartalmazza. A következő lépést mindig az előző ellenőrzött eredménye és a felhasználó jóváhagyása alapján határozd meg. A Codexre átállás nem új számozott fejlesztési lépés.
