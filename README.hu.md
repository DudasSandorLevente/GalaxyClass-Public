# GalaxyClass

[English](README.md) | [Magyar](README.hu.md) | **[Telepítési és használati útmutató](docs/INSTALLATION_AND_USAGE.hu.md)**

Galaxisok morfológiai osztályozása Neural Gas és gráfneurális hálózatok alkalmazásával

## 1. Áttekintés

A GalaxyClass egy kutatási célú Python-projekt galaxisok morfológiai osztályozására, amely Neural Gas-alapú gráfreprezentációkat és gráfneurális hálózatokat alkalmaz, különös hangsúlyt fektetve a reprodukálhatóságra, az adatintegritásra, valamint a megbízható modelltanításra és kiértékelésre.

A GalaxyClass a galaxisképeket nem kizárólag szabályos pixelrácsként dolgozza fel, hanem gráfreprezentációkká alakítja. Ezek a gráfok a kiválasztott képrégiók közötti térbeli kapcsolatokat reprezentálják, és strukturált bemenetet biztosítanak egy gráfneurális hálózat számára.

A modell a gráfokból származtatott jellemzőket csillagászati metaadatokkal kombinálja, és a galaxisokat tíz morfológiai kategóriába sorolja.

A projekt teljes gépi tanulási feldolgozási folyamatot valósít meg, amely magában foglalja az adatkészlet előkészítését, a képfeldolgozást, a gráfgenerálást, a hitelesített gráfgyorsítótár kezelését, a modelltanítást, a modellállapotok mentését és a független tesztadatokon végzett kiértékelést.

A GalaxyClass a hagyományos képalapú osztályozási megközelítések alternatíváját vizsgálja, miközben ellenőrzött és reprodukálható környezetet biztosít a további kísérletekhez.

A GalaxyClass strukturált, emberi irányítású, AI-támogatott szoftverfejlesztési módszertannal készült, amely az emberi döntéshozatalt az OpenAI ChatGPT és Codex képességeivel ötvözi, explicit ellenőrzési és elfogadási követelmények mellett.

## 2. Főbb jellemzők

### Gráfalapú képreprezentáció

- Képek gráfokká alakítása a Neural Gas algoritmus alkalmazásával.
- Képi sűrűséginformációkon alapuló pontmintavételezés.
- Térbeli gráfok létrehozása galaxisképekből.
- Normalizált térbeli koordinátákat és lokális képsűrűséget reprezentáló csomóponti jellemzők.
- Változó méretű gráfreprezentációk.

### Gépi tanulás

- PyTorch és PyTorch Geometric alkalmazásával megvalósított gráfneurális hálózat.
- Gráfkonvolúciós rétegek és globális átlagoló pooling.
- Gráfbeágyazások és csillagászati metaadatok integrációja.
- Osztályozás tíz galaxismorfológiai kategóriába.
- Opcionális, osztálykiegyensúlyozott tanítás.
- Gradienskorlátozás és korai leállítás.
- Validációs macro-F1 alapján történő modellkiválasztás.

### Adat-előkészítés

- A Galaxy10 DECaLS adatkészlet támogatása.
- Reprodukálható, rétegzett adatkészlet-felosztás.
- Explicit képminőségi szűrés.
- Kizárólag a tanítóadatokon illesztett metaadat-imputáció és standardizálás.
- Elkülönített tanító-, validációs és tesztadatkészletek.

### Megbízhatóság és reprodukálhatóság

- SHA-256 integritás-ellenőrzéssel hitelesített gráfgyorsítótárak.
- Az adatok és a forráskód eredetének explicit nyomon követése.
- Változtathatatlan tanítási konfigurációk és futtatási manifestek.
- Megszakítások kezelésére felkészített gráfgenerálás.
- Checkpoint-alapú tanítási helyreállítás.
- Explicit folytatás kompatibilitás-ellenőrzéssel.
- Független tesztadatokon végzett modellkiértékelés.
- TensorBoard-monitorozás és strukturált metrikaexport.
- Kiterjedt automatizált regressziós és integrációs tesztelés.

### AI-támogatott szoftverfejlesztés

- Emberi irányítású fejlesztés és döntéshozatal.
- Strukturált együttműködés az OpenAI ChatGPT és Codex rendszerekkel.
- Explicit implementációs hatókör és elfogadási kritériumok.
- Ellenőrzési bizonyítékokon alapuló elfogadás.
- Kockázatarányos tesztelés és integritás-ellenőrzés.
- Nyomon követhető fejlesztés és szabályozott Git-műveletek.

## 3. Adatkészlet

A GalaxyClass a Galaxy10 DECaLS adatkészletet használja, amely 17 736 galaxisképet tartalmaz tíz morfológiai osztályba sorolva.

A képek a DESI Legacy Imaging Surveys felméréseiből származnak, míg a morfológiai osztályozások a Galaxy Zoo projektből erednek.

Minden kép 256 × 256 pixel felbontású, három színcsatornával rendelkezik.

### Galaxismorfológiai osztályok

| Osztály | Morfológia |
| --- | --- |
| 0 | Zavart morfológiájú galaxisok |
| 1 | Összeolvadó galaxisok |
| 2 | Kerek, sima galaxisok |
| 3 | Köztes alakú, sima galaxisok |
| 4 | Szivar alakú, sima galaxisok |
| 5 | Küllős spirálgalaxisok |
| 6 | Küllő nélküli, szorosan feltekeredett spirálgalaxisok |
| 7 | Küllő nélküli, lazán feltekeredett spirálgalaxisok |
| 8 | Éléről látható galaxisok központi dudor nélkül |
| 9 | Éléről látható galaxisok központi dudorral |

### Csillagászati metaadatok

A modell a képekből származtatott gráfjellemzők mellett négy metaadat-jellemzőt használ:

- Rektaszcenzió.
- Deklináció.
- Pixelskála.
- Vöröseltolódás.

A hiányzó metaadatértékek kezelése mediánalapú imputációval történik, amelyet standardizálás követ. Mindkét előfeldolgozási művelet illesztése kizárólag a tanítóadatokon történik.

### Adatminőség

Az adat-előkészítési folyamat explicit képminőségi szabályt alkalmaz, amely kizárja a konstans RGB-értékekkel rendelkező képeket.

A szabály alkalmazása az eredeti Galaxy10 DECaLS adatkészletből három képet zárt ki, így 17 733 felhasználható minta maradt.

Az eredeti adatkészlet változatlan formában megmarad.

### Az adatkészlet felosztása

| Adatkészlet | Mintaszám |
| --- | --- |
| Tanítóadatok | 12 413 |
| Validációs adatok | 2 659 |
| Tesztadatok | 2 661 |
| Összesen | 17 733 |

Az adatkészlet osztályeloszlása kiegyensúlyozatlan, ezért a macro-F1 és a kiegyensúlyozott pontosság különösen fontos kiértékelési metrikák.

### Az adatkészlet elérhetősége

A Galaxy10 DECaLS adatkészlet nem része a repository-nak, azt külön kell beszerezni.

- Adatkészlet: [Galaxy10 DECaLS a Zenodón](https://zenodo.org/records/10845026)
- Dokumentáció: [astroNN – Galaxy10 DECaLS](https://astronn.readthedocs.io/en/latest/galaxy10.html)
- DOI: [10.5281/zenodo.10845026](https://doi.org/10.5281/zenodo.10845026)
- Adatlicenc: [Creative Commons Nevezd meg! 4.0 Nemzetközi](https://creativecommons.org/licenses/by/4.0/)

A GalaxyClass MIT licence nem terjed ki automatikusan az adatkészletre és az abból származtatott állományokra.

## 4. Feldolgozási folyamat

A GalaxyClass feldolgozási folyamata a nyers csillagászati képeket és metaadatokat gépi tanulásra alkalmas gráfalapú bemenetekké alakítja.

```mermaid
flowchart TD
    A["Galaxy10 DECaLS<br/>Képek és metaadatok"]
    B["Adat-előkészítés<br/>Rétegzett felosztás és minőségi szűrés"]
    C["Képi előfeldolgozás"]
    D["Sűrűséginformáción alapuló pontmintavételezés"]
    E["Neural Gas"]
    F["Gráfépítés<br/>Csomóponti jellemzők és élek"]
    G["Hitelesített gráfgyorsítótár"]
    H["Gráfkonvolúciós hálózat"]
    I["Globális átlagoló pooling"]
    J["Metaadat-előfeldolgozás<br/>Illesztés kizárólag tanítóadatokon"]
    K["Gráfbeágyazás és metaadatok egyesítése"]
    L["Osztályozás<br/>10 morfológiai osztály"]
    M["Tanítás és validáció"]
    N["Legjobb checkpoint kiválasztása"]
    O["Független tesztkiértékelés"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    B --> J
    I --> K
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
```

### Reprodukálható feldolgozási folyamat

A determinisztikusan előállított, szintetikus RGB spirálgalaxis képét szürkeárnyalatossá alakítjuk, Gauss-szűrővel simítjuk, majd CLAHE-val javítjuk a helyi kontrasztot. A jelenlegi publikus `quality_v1` paraméterekkel ebben a futásban 368 mintapontot kaptunk. A Neural Gas 80 neuront illesztett ezekre a pontokra. Egyik sem volt izolált, így a tisztítás után mind a 80 csúcs és 91 irányítatlan él megmaradt.

[![Nyolc panelen a szintetikus spirálgalaxis, a képfeldolgozás, a mintapontok, a Neural Gas, a képre vetített gráf és a sűrűség szerint színezett végső gráf](docs/images/galaxy-pipeline.png)](docs/images/galaxy-pipeline.png)

*Az utolsó panel csak a gráfot mutatja. A három csúcsjellemző a normalizált x és y koordináta, valamint a helyi mintavételi sűrűség. A PyG minden élet mindkét irányban tárol, így 182 élbejegyzés keletkezik. A külön metaadatbemenet nem szerepel az ábrán.*

### Valódi galaxison alapuló példa

A történeti GalaxyClass-példa a [Galaxy10 DECaLS v1](https://zenodo.org/records/10845026) adatkészlet 9834-es indexű képét dolgozza fel. A Gauss-szűrő mérete itt 3 × 3, a jelenlegi változatban 5 × 5. Az ábra nem a mai `quality_v1` profil hitelesített kimenete.

[![A képfeldolgozás négy állapota alatt két gráfvetület látható. Az elsőn piros keresztek jelölik az öt izolált neuront, a másodikon a tisztított gráf látszik.](docs/images/galaxy-real-example.png)](docs/images/galaxy-real-example.png)

*A Neural Gas 816 mintapontra 80 neuront illesztett. Az 5 izolált neuron eltávolítása után 75 csúcs és 102 irányítatlan él maradt. Az élszín történeti diagnosztikai adatot mutat. A jelenlegi GNN nem kapja meg a kapcsolaterősséget éljellemzőként.*

A [Galaxy10 DECaLS v1, W. Henry Leung és Jo Bovy (2024)](https://doi.org/10.5281/zenodo.10845026) 9834-es indexű képének feldolgozása, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Képforrás [Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/). Az osztályozás a Galaxy Zoo önkénteseinek munkája. A GalaxyClass végezte a szürkeárnyalatos átalakítást, a szűrést, a kontrasztjavítást, a mintavételt, a Neural Gas gráfok rávetítését és a panelek összeállítását. A kód MIT licence erre az ábrára nem terjed ki.

Mindkét ábrára a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licenc vonatkozik. A szintetikus ábra szerzője Sandor Levente Dudas / GalaxyClass, 2026. A forráskódra, a generálóprogramra és a tesztekre az [MIT licenc](LICENSE) vonatkozik.

A bemenetek és a beállítások eltérnek. A példák a feldolgozási lépéseket szemléltetik, kontrollált algoritmikus összehasonlításra és a modell pontosságának igazolására nem alkalmasak. [Az ábrák eredete, paraméterei és a reprodukálás menete](docs/images/README.md)

### Képek gráfokká alakítása

A képfeldolgozási folyamat minden galaxisképen térbeli információt hordozó pontokat azonosít.

A Neural Gas algoritmus reprezentatív pontok halmazát igazítja a mintavételezett képi eloszláshoz. Ezekből a pontokból ezt követően olyan gráf épül fel, amely a képen belüli térbeli kapcsolatokat írja le.

Minden gráf tartalmazza a csomóponti jellemzőket, az éleket, a morfológiai osztálycímkét és a kapcsolódó, előfeldolgozott csillagászati metaadatokat.

A gráfreprezentáció célja a kiválasztott térbeli struktúrák tömör leírása anélkül, hogy az osztályozónak közvetlenül a teljes képi pixelrácsot kellene feldolgoznia.

### Gráfgyorsítótár

A gráfgenerálás a modelltanítástól elkülönítve történik.

Az előállított gráfok kötegekben, hitelesített gráfgyorsítótárban kerülnek tárolásra. Ez lehetővé teszi, hogy az ismételt tanítási kísérletek újra felhasználják a korábban előállított gráfreprezentációkat a teljes kép–gráf átalakítás megismétlése nélkül.

A gyorsítótár manifestjei, kötegnyilvántartásai, ujjlenyomatai és kriptográfiai hashértékei az adatok azonosságának és integritásának ellenőrzését szolgálják.

## 5. Modellarchitektúra

A GalaxyGNN osztályozómodell a gráfkonvolúciós feldolgozást csillagászati metaadatokkal kombinálja.

A modell két gráfkonvolúciós rétegből, globális átlagoló poolingból, metaadat-egyesítésből és teljesen összekapcsolt osztályozó rétegekből áll.

```mermaid
flowchart TD
    A["Gráfbemenet<br/>3 jellemző csomópontonként"]
    B["GCNConv<br/>3 → 64"]
    C["ReLU"]
    D["GCNConv<br/>64 → 64"]
    E["ReLU"]
    F["Globális átlagoló pooling<br/>64 dimenziós beágyazás"]
    G["Csillagászati metaadatok<br/>4 jellemző"]
    H["Összefűzés<br/>68 jellemző"]
    I["Lineáris réteg<br/>68 → 32"]
    J["ReLU"]
    K["Lineáris réteg<br/>32 → 10"]
    L["Osztályozási logitok<br/>10 osztály"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> H
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
```

### Az architektúra összefoglalása

| Komponens | Konfiguráció |
| --- | --- |
| Csomóponti bemeneti jellemzők | 3 |
| Első gráfkonvolúció | 3 → 64 |
| Második gráfkonvolúció | 64 → 64 |
| Gráfpooling | Globális átlagoló pooling |
| Gráfbeágyazás | 64 jellemző |
| Csillagászati metaadatok | 4 jellemző |
| Egyesített reprezentáció | 68 jellemző |
| Osztályozó rejtett rétege | 32 jellemző |
| Kimeneti osztályok | 10 |
| Tanítható paraméterek | 6 954 |

A modell nyers osztályozási logitokat állít elő.

A tanítás keresztentrópia-veszteségfüggvényt és Adam optimalizálót használ. Az opcionális osztálysúlyozás a kizárólag a tanítóadatokból számított súlyokkal kompenzálja az osztályeloszlás kiegyensúlyozatlanságát.

A modellkiválasztás elsődleges kritériuma a validációs macro-F1, másodlagos kritériuma a súlyozatlan validációs veszteség.

## 6. Kísérleti eredmények

Az alábbi eredmények a GalaxyClass önálló publikus gráfgenerálási folyamatának bevezetése előtt létrehozott történeti kísérleti alapmodellt, azaz baseline-t mutatják be.

Az alapmodell tanítása a minőségi szűrésen átesett Galaxy10 DECaLS adatkészleten történt, olyan gráfgyorsítótár használatával, amely migrált és újonnan generált gráfreprezentációkat egyaránt tartalmazott.

### Tanítási konfiguráció

| Paraméter | Érték |
| --- | --- |
| Véletlenszám-generálás kezdőértéke (seed) | 42 |
| Tanítási eszköz | CPU |
| Maximális epochszám | 100 |
| Befejezett epochok | 100 |
| Tanítási kötegméret | 16 |
| Validációs kötegméret | 64 |
| Optimalizáló | Adam |
| Tanulási ráta | 0,001 |
| Súlycsökkentés (weight decay) | 0 |
| Osztálysúlyozás | Kiegyensúlyozott |
| Gradienskorlátozás | 1,0 |
| Korai leállítás türelmi ideje | 20 epoch |
| Korai leállítás minimális javulása | 0,001 |
| Tanulásiráta-ütemező | Nincs |
| Legjobb epoch | 95. (nullától indexelve: 94) |

### Validációs és független teszteredmények

| Metrika | Validáció | Független teszt |
| --- | --- | --- |
| Mintaszám | 2 659 | 2 661 |
| Pontosság (accuracy) | 39,56% | 39,20% |
| Macro-F1 | 39,32% | 38,40% |
| Kiegyensúlyozott pontosság | 40,93% | 39,42% |
| Súlyozatlan keresztentrópia-veszteség | 1,66162 | 1,64748 |

A független tesztkiértékelés a kizárólag a validációs adatkészlet alapján kiválasztott legjobb checkpoint használatával történt.

### Összehasonlítás egyszerű referenciamódszerekkel

| Módszer | Tesztpontosság | Teszt macro-F1 |
| --- | --- | --- |
| Többségi osztály predikciója | 14,92% | 2,60% |
| Egyenletes véletlen predikció – elméleti várható érték | 10,00% | 9,56%\* |
| GalaxyClass történeti alapmodell | 39,20% | 38,40% |

\* Az egyenletes véletlen predikció macro-F1 értéke a várható konfúziós mátrixból számított érték, nem egy ténylegesen lefuttatott véletlen predikciós kísérlet mérési eredménye.

### Osztályonkénti teszteredmények

| Osztály | Morfológia | F1-érték |
| --- | --- | --- |
| 0 | Zavart morfológiájú | 21,05% |
| 1 | Összeolvadó | 44,60% |
| 2 | Kerek, sima | 41,60% |
| 3 | Köztes alakú, sima | 43,17% |
| 4 | Szivar alakú, sima | 31,50% |
| 5 | Küllős spirál | 32,91% |
| 6 | Küllő nélküli, szorosan feltekeredett spirál | 27,84% |
| 7 | Küllő nélküli, lazán feltekeredett spirál | 26,63% |
| 8 | Éléről látható, központi dudor nélkül | 63,01% |
| 9 | Éléről látható, központi dudorral | 51,74% |

A történeti modell felülmúlta az egyszerű osztályozási referenciamódszereket. Teljesítménye azonban jelentősen eltér az egyes morfológiai osztályok között, így számottevő lehetőség maradt a további javításra.

Ezek az eredmények a jövőbeli kutatások viszonyítási alapját jelentik, nem pedig az osztályozási teljesítmény jelenlegi tudományos élvonalához tartozás állítását.

A kísérletek egyetlen adatkészlet-felosztással és egyetlen véletlenszám-generálási kezdőértékkel történtek. A statisztikai szignifikancia és a független csillagászati felmérésekre való általánosíthatóság nem igazolt.

A történeti eredmények nem értelmezhetők az önálló publikus gráfgenerálási folyamat mért prediktív teljesítményeként. Ezt a folyamatot szintetikus, teljes feldolgozási láncot lefedő integrációs tesztekkel validáltuk, azonban a Galaxy10 DECaLS adatkészleten elérhető teljes kísérleti teljesítményét még nem mértük meg.

## 7. Reprodukálhatóság és adatintegritás

A GalaxyClass a reprodukálhatóságot és az adatintegritást explicit rendszerkövetelményként kezeli.

A projekt olyan mechanizmusokat tartalmaz, amelyek célja az adatkészletek, a generált gráfok, a forráskód, a tanítási konfigurációk és a mentett modellállapotok nem szándékos változásainak észlelése.

### Adateredet és származási információk (provenance)

Az adat-előkészítési és gráfgenerálási folyamat információkat rögzít az alábbiakról:

- A forrásadatkészlet azonossága.
- Adatkészlet-felosztások és előfeldolgozási állományok.
- Képminőségi szűrés.
- Gráfgenerálási paraméterek.
- Forráskód-revíziók és fájlhashértékek.
- Releváns futtatási környezet.
- Gráfgyorsítótár-manifestek és kötegnyilvántartások.

### Hitelesített gráfgyorsítótárak

A gráfkötegekhez kriptográfiai hashértékek és explicit indexlefedettségi információk tartoznak.

A gyorsítótár validálási és betöltési mechanizmusai ellenőrzik az elvárt adatazonosságot, a kötegek integritását, a gráfstruktúrát és a megfelelő referenciaállománnyal való konzisztenciát.

A `quality-v1-generated-v1` publikus gráfgenerálási profil lehetővé teszi valamennyi gráfreprezentáció önálló előállítását történeti gráfgyorsítótárak vagy privát Git-objektumok nélkül.

A referencia jóváhagyása elkülönül a gráfgenerálástól. Az elvárt referenciahashértékeket megbízható eljárással kell beszerezni és megőrizni.

A kriptográfiai integritás-ellenőrzés a jóváhagyott állományokkal való konzisztenciát igazolja; önmagában nem bizonyítja a tudományos helyességet.

### A tanítás eredetének nyomon követése

A tanítási futtatások megőrzik:

- A változtathatatlan tanítási konfigurációkat.
- Az adatkészlet és a gyorsítótár azonosságát.
- A forráskód eredetére vonatkozó információkat.
- A numerikus futtatási környezet adatait.
- A modell és az optimalizáló állapotát.
- A véletlenszám-generátorok állapotát.
- Az adatbetöltő állapotát.
- Az epochonkénti metrikákat.
- A checkpointok és commitok láncolatát.

### Megszakítás és helyreállítás

A gráfgenerálás és a modelltanítás explicit helyreállítási eljárásokat támogat.

A korábban elfogadott állományok ellenőrzése megtörténik a feldolgozás folytatása előtt. A rendszer elutasítja az inkompatibilis konfigurációkat, a módosított forráskódot, az érvénytelen checkpointokat és az inkonzisztens adatazonosságokat.

A helyreállítás nem tér vissza automatikusan és észrevétlenül egy korábbi checkpointhoz.

### Független kiértékelés

A tesztadatkészlet a független modellkiértékelés számára van fenntartva.

A modelltanítás és a validáció során nem történik prediktív kiértékelés a tesztadatkészleten.

A kiértékelő komponens a független tesztinferencia végrehajtása előtt ellenőrzi a befejezett tanítási futtatást, annak checkpointtörténetét, a kiválasztott legjobb checkpointot és a kapcsolódó adatazonosságot.

A kiértékelési jelentések a tanítási állományoktól elkülönítve kerülnek tárolásra.

## 8. Technológiai háttér

A GalaxyClass Python nyelven készült, és széles körben alkalmazott tudományos számítási és gépi tanulási könyvtárakat használ.

| Technológia | Felhasználási terület |
| --- | --- |
| Python | Alapvető programozási nyelv |
| NumPy | Numerikus műveletek és tömbfeldolgozás |
| SciPy | Tudományos számítások |
| OpenCV | Képfeldolgozás |
| h5py | HDF5 adatkészletek elérése |
| scikit-learn | Adatkészlet-felosztás és metaadat-előfeldolgozás |
| PyTorch | Neurális hálózatok tanítása |
| PyTorch Geometric | Gráfneurális hálózatok és gráfadatok feldolgozása |
| Matplotlib | Vizualizáció és kísérleti elemzés |
| TensorBoard | Tanításmonitorozás |
| joblib | Előfeldolgozási állományok szerializálása |
| pytest | Automatizált tesztelés |
| psutil | Erőforrás-monitorozás |

A projekt Jupyter notebookokat is tartalmaz az interaktív vizsgálatokhoz, fejlesztéshez és vizualizációhoz.

A validált referenciakörnyezet:

- Python 3.13.7.
- PyTorch 2.15.0, kizárólag CPU-t támogató kiadás.
- PyTorch Geometric 2.8.1.
- Windows operációs rendszer AMD64 architektúrán.

A validált környezethez teljes függőségverzió-pillanatkép áll rendelkezésre.

## 9. Első lépések

A GalaxyClass helyi Python-fejlesztési környezetből történő használatra készült.

A javasolt kiindulási pont a repository teljes Git-munkapéldánya.

Bizonyos történeti regressziós tesztekhez a teljes Git-történet szükséges. A sekély klónozással létrehozott munkapéldányok és a kizárólag forráskódot tartalmazó archívumok nem feltétlenül tartalmazzák az ezekhez szükséges Git-objektumokat.

### Általános telepítési és használati folyamat

1. A repository teljes munkapéldányának beszerzése.
2. Izolált Python virtuális környezet létrehozása.
3. A szükséges függőségek telepítése a rendelkezésre álló függőségfájlok alapján.
4. A Galaxy10 DECaLS adatkészlet külön beszerzése.
5. A kanonikus adatkészlet-felosztások és metaadat-előfeldolgozási állományok elkészítése.
6. A minőségi szűrésen átesett adatkészlet állományainak előállítása.
7. A publikus gráfgyorsítótár generálása és validálása.
8. Jóváhagyott tanítási konfiguráció elkészítése.
9. A modell tanítása.
10. A kiválasztott checkpoint független kiértékelése.

A publikus gráfgyorsítótár előállításához nincs szükség az eredeti privát fejlesztési repository-ra vagy annak történeti gráfgyorsítótáraira.

### Függőségfájlok

- [requirements.txt](requirements.txt) – a projekt függőségei.
- [requirements-win-amd64-py313-cpu.freeze.txt](requirements-win-amd64-py313-cpu.freeze.txt) – a validált Windows AMD64 CPU-környezet verziópillanatképe.

### Dokumentáció

További technikai információk a [docs/](docs/) könyvtárban találhatók.

A projekt explicit konfigurációs fájlokat, referenciahashértékeket és validált adatállományokat használ. Új tanítási vagy kiértékelési futtatás előkészítésekor ezeket a követelményeket be kell tartani, nem pedig megkerülni.

## 10. Repository-struktúra

A repository fő komponensei az alábbi struktúrában helyezkednek el:

```text
GalaxyClass/
├── source/
├── scripts/
├── tests/
├── references/
├── docs/
├── requirements.txt
├── requirements-win-amd64-py313-cpu.freeze.txt
├── AGENTS.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── README.md
└── README.hu.md
```

| Komponens | Leírás |
| --- | --- |
| [source/](source/) | A képfeldolgozás, gráfgenerálás, modell, tanítás és kiértékelés alapvető implementációja |
| [scripts/](scripts/) | Parancssori eszközök az adat-előkészítéshez, gráfgyorsítótár-kezeléshez, tanításhoz és kiértékeléshez |
| [tests/](tests/) | Egység-, regressziós, integritási, megszakítási és integrációs tesztek |
| [references/](references/) | A validálási mechanizmusok által használt referenciaállományok |
| [docs/](docs/) | Technikai dokumentáció és projektfejlesztési információk |
| [AGENTS.md](AGENTS.md) | Fejlesztési munkafolyamat és repository-specifikus mérnöki utasítások |
| [LICENSE](LICENSE) | A GalaxyClass MIT licence |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Harmadik fél licencei, attribúciói és tudományos hivatkozások |

Az adatkészlet, a generált gráfgyorsítótárak, a helyi Python-környezetek és a tanítási állományok a verziókövetett forráskódtól elkülönítve kerülnek kezelésre.

## 11. Tesztelés és validálás

A GalaxyClass kiterjedt automatizált tesztkészlettel rendelkezik, amely a tudományos és szoftvermérnöki követelményeket egyaránt lefedi.

A tesztek az alábbi területekre terjednek ki:

- Képfeldolgozás és gráfépítés.
- A Neural Gas algoritmushoz kapcsolódó regressziós viselkedés.
- Adatkészlet-előkészítés és metaadat-előfeldolgozás.
- Gráfgyorsítótár-generálás és -validálás.
- Adatintegritás és eredetellenőrzés.
- Gráfbetöltés és adatátadás.
- Tanítás és metrikaszámítás.
- Checkpointintegritás.
- Megszakítás és helyreállítás.
- Modellkiválasztás és korai leállítás.
- Független kiértékelés.
- Érvénytelen és manipulált állományok elutasítása.

### Teljes regressziós eredmények

A [használati útmutató](docs/INSTALLATION_AND_USAGE.hu.md) 6. fejezete külön ismerteti a legutóbbi teljes regressziót (60705-R1B, 2286 sikeres, 9 kihagyott teszt) és a 60706 független telepítési próbát.

Az alábbi táblázat egy korábbi teljes regresszió eredményeit őrzi.

| Eredmény | Darabszám |
| --- | --- |
| Összegyűjtött tesztek | 2 069 |
| Sikeres tesztek | 2 063 |
| Sikertelen tesztek | 0 |
| Hibák | 0 |
| Kihagyott tesztek | 6 |

A hat kihagyott teszt a Windows operációs rendszer szimbolikus linkek létrehozásához szükséges jogosultságát igényli, amely a validált környezetben nem állt rendelkezésre.

Ezek a kihagyott tesztek nem tekinthetők sikeresen végrehajtott teszteknek.

### Teljes feldolgozási láncot lefedő integráció

Az önálló publikus feldolgozási folyamat tesztelése izolált, mind a tíz morfológiai osztályt tartalmazó szintetikus adatkészlettel történt.

Az integrációs teszt lefedte a teljes munkafolyamatot az adat-előkészítéstől és gráfgenerálástól a modelltanításon, megszakításon és explicit folytatáson át a független kiértékelésig.

A folyamatos, valamint a megszakított és folytatott tanítási futtatások azonos ellenőrzött tudományos állapotokat eredményeztek, beleértve a modellparamétereket, az optimalizáló állapotát, a véletlenszám-generátorok állapotát, a minták sorrendjét és a tanítási metrikákat.

A szintetikus integrációs tesztek a funkcionális működést és a reprodukálhatóságot igazolják a vizsgált körülmények között. Nem a galaxisosztályozási teljesítmény mérésére szolgálnak.

## 12. Fejlesztési módszertan és AI-támogatott szoftverfejlesztés

A GalaxyClass strukturált, emberi irányítású, AI-támogatott szoftverfejlesztési módszertannal készült.

A fejlesztési folyamat az emberi döntéshozatalt az OpenAI ChatGPT és Codex egymást kiegészítő képességeivel ötvözi.

### Szerepek és felelősségi körök

- **Projektgazda:** meghatározza a projekt céljait, tudományos követelményeit, architekturális döntéseit, fejlesztési prioritásait és elfogadási kritériumait. Megőrzi a végső döntési jogkört és a projektért viselt felelősséget.
- **ChatGPT:** támogatja az architekturális tervezést, a technikai elemzést, a feladatok specifikálását, az implementációs jelentések értékelését és a dokumentáció elkészítését.
- **OpenAI Codex:** meghatározott hatókörű implementációs feladatokat, automatizált tesztelést, hibajavítást, technikai ellenőrzéseket és helyi Git-műveleteket végez a fejlesztési környezetben.

### Szabályozott fejlesztési munkafolyamat

A fejlesztés explicit módon meghatározott munkacsomagokra tagolódik, világos célokkal, korlátozásokkal, elfogadási kritériumokkal és megállási feltételekkel.

Egy tipikus fejlesztési ciklus a következő lépésekből áll:

1. A fejlesztési feladat meghatározása és jóváhagyása.
2. Strukturált implementációs specifikáció elkészítése.
3. Implementáció a jóváhagyott hatókörön belül.
4. Célzott automatizált tesztelés és ellenőrzés.
5. A módosítások áttekintése és integritás-ellenőrzés.
6. Helyi Git-commit és strukturált implementációs jelentés.
7. Az eredmények értékelése és a következő feladat jóváhagyása.

Az ellenőrzés mélysége a feladat jellegétől és kockázatától függ. A normál fejlesztési feladatok célzott tesztelést alkalmaznak, a jelentős mérföldkövek teljes regressziós és integrációs tesztelést igényelnek, a kritikus adatműveletek pedig további integritás-ellenőrzéseket és helyreállítási biztosítékokat követelnek meg.

A repository-specifikus mérnöki utasításokat az [AGENTS.md](AGENTS.md) tartalmazza.

### Ellenőrzés és felelősség

Az AI által generált kód és technikai javaslatok elfogadása nem kizárólag az AI saját állításain alapul.

Az elfogadást a feladat jellegének megfelelően automatizált tesztek, reprodukálható futtatási eredmények, Git-diffek, integritás-ellenőrzések, kriptográfiai hashértékek és dokumentált ellenőrzési bizonyítékok támasztják alá.

A tudományos döntések, a kritikus követelmények módosítása, a destruktív műveletek és a publikálással kapcsolatos döntések továbbra is explicit emberi jóváhagyáshoz kötöttek.

Az AI-támogatott fejlesztés nem helyettesíti a tudományos validálást, az empirikus kiértékelést vagy az emberi felelősséget.

A módszertan célja az AI-támogatott szoftverfejlesztés hatékonysági előnyeinek ötvözése a fegyelmezett fejlesztési gyakorlattal, a nyomon követhetőséggel, a reprodukálhatósággal és a szabályozott döntéshozatallal.

## 13. Korlátok és további kutatási irányok

A GalaxyClass kutatási célú projekt és kísérleti osztályozási alapmodell.

### Jelenlegi korlátok

- A történeti osztályozási teljesítmény jelentős lehetőséget hagy a további javításra.
- A közölt tudományos eredmények egyetlen adatkészlet-felosztáson és véletlenszám-generálási kezdőértéken alapulnak.
- Az adatkészlet jelentős osztályegyensúlytalanságot mutat.
- A független csillagászati felmérésekre való általánosíthatóság nem igazolt.
- Az önálló publikus gráfgenerálási folyamat kiértékelése a teljes produkciós adatkészleten még nem történt meg.
- A történeti migrált gráfok és az újonnan generált publikus gráfok pontos azonossága nem igazolt.
- A validált referenciakörnyezet Windows AMD64, kizárólag CPU-t támogató PyTorch-kiadással.
- A teljes Linux-kompatibilitás és a GPU-alapú futtatás független validálása még nem történt meg.
- Bizonyos szimbolikus linkekkel kapcsolatos biztonsági tesztek további operációs rendszerbeli jogosultságokat igényelnek.

### Lehetséges kutatási irányok

A jövőbeli kísérletek az alábbi területeket vizsgálhatják:

- Alternatív gráfreprezentációk és csomóponti jellemzők.
- Különböző gráfneurális hálózati architektúrák.
- Az osztályegyensúlytalanság hatékonyabb kezelése.
- A gráfgenerálási paraméterek optimalizálása.
- További képi és csillagászati metaadat-jellemzők.
- Több véletlenszám-generálási kezdőértékkel végzett kísérletek és kiterjedtebb statisztikai elemzés.
- Összehasonlítás hagyományos képalapú osztályozási módszerekkel.
- Kiértékelés független csillagászati adatkészleteken.

Ezek lehetséges kutatási irányok, nem megvalósított funkciókra vonatkozó állítások vagy konkrét fejlesztési ütemtervre tett vállalások.

A meglévő független teszteredményeket rögzített történeti referenciaként kell megőrizni. Az ezen eredmények által befolyásolt jövőbeli modellfejlesztés megfelelő, független kiértékelési protokollt igényelne.

## 14. Hivatkozások és köszönetnyilvánítás

A GalaxyClass nyilvánosan elérhető csillagászati adatkészletekre, tudományos módszerekre és nyílt forráskódú szoftverekre épül.

### Adatkészlet és csillagászati felmérések

- Leung, W. H., & Bovy, J. (2024). Galaxy10 DECaLS (v1). Zenodo. [https://doi.org/10.5281/zenodo.10845026](https://doi.org/10.5281/zenodo.10845026)
- Dey, A., et al. (2019). Overview of the DESI Legacy Imaging Surveys. [arXiv:1804.08657](https://arxiv.org/abs/1804.08657)
- [Galaxy Zoo](https://www.galaxyzoo.org/)
- [Galaxy Zoo adatkiadások](https://data.galaxyzoo.org/index.html)
- [DESI Legacy Imaging Surveys](https://www.legacysurvey.org/)

A Galaxy10 DECaLS képei a DESI Legacy Imaging Surveys felméréseiből származnak.

Kötelező képattribúció:

[Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/)

Az adatkészlet alapján képeket vagy tudományos eredményeket publikáló felhasználóknak követniük kell az alkalmazandó adatlicenc attribúciós követelményeit és a hivatalos Legacy Surveys köszönetnyilvánítási irányelveket.

### Tudományos módszerek

- Martinetz, T., & Schulten, K. (1991). A Neural-Gas Network Learns Topologies. [Publikáció](https://www.tcbg.illinois.edu/Publications/Papers/PDF/MART91B/MART91B.pdf)
- Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
- Fey, M., & Lenssen, J. E. (2019). Fast Graph Representation Learning with PyTorch Geometric. [arXiv:1903.02428](https://arxiv.org/abs/1903.02428)
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)

További licencelési információk, adatattribúciós követelmények és tudományos hivatkozások a [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) dokumentumban találhatók.

## 15. Licenc

A GalaxyClass saját forráskódja MIT licenc alatt kerül közzétételre.

Copyright (c) 2026 Sandor Levente Dudas

A teljes licencszöveg a [LICENSE](LICENSE) fájlban található.

A harmadik féltől származó adatkészletekre, szoftverkönyvtárakra és egyéb külső tartalmakra továbbra is azok saját licencei és attribúciós követelményei vonatkoznak.

További információkért lásd a [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) dokumentumot.

## 16. Szerző

Sandor Levente Dudas

A GalaxyClass kutatási célú szoftverprojektként készült, amely a Neural Gas-alapú gráfreprezentációk és gráfneurális hálózatok csillagászati képosztályozásban történő alkalmazását vizsgálja.

A projekt a tudományos kísérletezést olyan szoftvermérnöki gyakorlatokkal ötvözi, amelyek középpontjában a reprodukálhatóság, az adatintegritás és a megbízható gépi tanulási munkafolyamatok állnak.
