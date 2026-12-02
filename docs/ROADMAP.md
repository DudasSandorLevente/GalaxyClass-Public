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
594. **Technikailag teljesítve.** A privát külső mentés, a hitelesített visszatöltés és az 1208 fájlos izolált, funkcionális visszaállítás PASS. Az 59407 dokumentáció Git-adminisztrációja külön jóváhagyásra vár. [Mentési referenciák és restore](DEVELOPMENT_STATUS.md#594-lépés--ellenőrzött-külső-mentés-és-izolált-visszaállítás)

A következő tervezett szakasz a modelltréning előkészítése. Minden munkacsomag külön jóváhagyást igényel.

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

Tervezett előkészítés a validált és visszaállítással ellenőrzött adatállományra:

- A tréningkód és modellarchitektúra auditja, a loss, optimizer, learning rate és checkpoint-kezelés ellenőrzése.
- Reprodukálhatóság és CPU-erőforrások felmérése, az osztályegyensúlytalanság kezelési lehetőségeinek vizsgálata.
- TensorBoard-alapú élő monitorozás, tartós metrikák és futtatási konfigurációk előkészítése.
- Kis mintás forward/backward és optimizer smoke test, majd teljes egyepochos teljesítménymérés és rövid kontrollált próba-tréning.
- Későbbi baseline tréning és modellértékelés. A hyperparaméterek, loss-súlyok, epochdarabszám és tréningstratégia nyitottak.

A PDF 35. és 119. oldala szerint a baseline GalaxyGNN adatfolyama működik, de a modell még nincs betanítva. A funkcionális forward teszt nem bizonyít osztályozási teljesítményt.

Javasolt sorrend:
1. A teljes cache és a train/validation/test DataLoader ellenőrzése.
2. Kis mintás tanítási próba, loss és gradiens ellenőrzése.
3. Baseline tanítás, validáció és reprodukálható konfiguráció; a BatchAwareSampler esetén epochonként set_epoch(), shuffle=True nélkül.
4. A végleges modell értékelése az elkülönített teszthalmazon. A metrikák, checkpointolás, hiperparaméterek és eszközhasználat részleteit külön egyeztetni kell.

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
