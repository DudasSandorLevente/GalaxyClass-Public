# GalaxyClass – fejlesztési utasítások

## Kommunikáció és munkamenet
- Magyarul kommunikálj; a meglévő angol kódazonosítókat és elnevezési konvenciókat őrizd meg.
- Folytasd a számozott fejlesztési lépéseket. Az utolsó véglegesített lépés és az aktuális munkacsomag állapotát a `docs/DEVELOPMENT_STATUS.md`, a `docs/ROADMAP.md` és a tényleges projektállapot alapján ellenőrizd.
- Egyszerre egy jól körülhatárolt lépést végezz. Ismertesd a célt, az érintett fájlokat és az elvárt eredményt, majd várj jóváhagyásra a módosítás előtt.
- Az implementáció és az önálló funkcionális teszt külön számozott lépés is lehet, az eddigi gyakorlat szerint. Ne lépj tovább a felhasználó visszajelzése nélkül.
- Ne változtass meg működő komponenseket indokolatlanul; ne végezz mellékes refaktorálást.

## Tesztelés
- Kövesd a meglévő projektstruktúrát és Python-környezetet; ne telepíts csomagokat jóváhagyás nélkül.
- Az automatizált regressziós tesztek elsődleges helye a `tests/` könyvtár. A `Visualization.ipynb` célja az aktuális rendszer használata és vizualizációja. A történeti notebookállapotokat a Git őrzi.
- Ellenőrizd az importokat és szükség esetén a módosított modul újratöltését, az aktuális függvényaláírást, a tömbök alakját, típusát és a releváns invariánsokat. Adj meg egyértelmű elvárt eredményt.
- Csak ténylegesen lefuttatott tesztet jelölj sikeresnek; a felhasználó által futtatott notebookcellák eredményét kérd be, ha nem férsz hozzá.
- Többórás gráfgenerálást, teljes tanítást, cache törlését vagy felülírását csak külön jóváhagyással indíts. Őrizd meg a reprodukálható adatfelosztást; ne illessz előfeldolgozót validációs vagy tesztadatokra.
- A produkciós gráfcache-validátort a projekt `.venv` interpreterével, jóváhagyott referenciákkal futtasd. A validátor és a writer külön fusson. A meglévő lockfájlokat, a cache-eket, a referenciákat és az eredeti E4 inventárt őrizd meg. Teljes bizonyításhoz kérd a történeti és a fizikai szintet is, és rögzítsd a kilépési kódot, a stdoutot, a stderr-t és az új fájlba publikált jelentést. [CLI és elfogadási feltételek](docs/DEVELOPMENT_STATUS.md#593-lépés--produkciós-gráfcache-validáció)
- Őrizd meg a hitelesített produkciós cache-eket, a történeti cache-t és a provenance-t. A mentési manifest és hashlista a mentéskori állapotot rögzíti. Tartalmukat utólag ne írd át.
- Restore során független hashreferenciával hitelesített külső letöltéseket használj új, elkülönített célkönyvtárban. Külön azonosítsd az eredeti, letöltött és visszaállított példányokat. A produkciós állományok restore-helyettesítőként nem használhatók. A III. fizikai folytonossági szint az eredeti fizikai példányra vonatkozik.
- A produkciós és történeti cache változtathatatlan bemenet. Követelj független adatbizalmi referenciát és explicit referenciahash-t. A cache saját ledgeréből vagy configjából vett önhitelesítés tilos. A ténylegesen deszerializált batch-bájtokat hitelesítsd, és védd az LRU objektumait a fogyasztói módosításoktól.
- Az adatfogyasztás alatt tartsd a kooperatív olvasási zárat. A zár a protokollt követő írókkal koordinál. A külső módosítások ellen külön ellenőrizd az azonosságot, a méretet és a tartalmat.
- Ellenőrizd a train és validation minták teljes lefedettségét. A test split prediktív használata a külön végső értékelésre korlátozódik. Tréninghez, hangoláshoz, schedulerhez, early stoppinghoz és modellkiválasztáshoz tilos használni. A test bájtszintű integritásellenőrzése megengedett.
- A run-kimeneteket a védett adatgyökerektől elkülönítve tárold. A félbeszakadt epoch elfogadatlan, a korábbi hiteles checkpoint felülírása tilos. A commitált epochrekord az elsődleges adat, a TensorBoard megjelenítési nézet.
- A produkciós tréninghez külön jóváhagyás szükséges. A tervet és a futtatással igazolt tulajdonságokat egyértelműen jelöld.

## Git
- A Git-ellenőrzés, staging és commit egyetlen összevont művelet legyen az adott jóváhagyott fejlesztési egységen vagy commitcsoporton belül.
- Ellenőrizd a git status --short, git diff és git diff --cached kimenetét; csak az adott feladathoz tartozó fájlokat stage-eld.
- Jóváhagyás után készíts rövid, angol nyelvű commit üzenetet, majd ellenőrizd a munkakönyvtár állapotát.
- Ne commitolj idegen módosításokat, ne pusholj automatikusan, ne használj destruktív Git-parancsokat.

## Kontextus és folytonosság
- A munkakezdéskor olvasd el a docs/PROJECT_CONTEXT.md, docs/DEVELOPMENT_STATUS.md és docs/ROADMAP.md fájlokat, ha léteznek.
- A történeti dokumentáció állításait ellenőrizd a forráskóddal és Git-állapottal; eltérés esetén jelezd azt, ne javíts automatikusan.
- Lezárt lépés után aktualizáld a fejlesztési státuszt a felhasználó jóváhagyásával: lépésszám, módosítások, teszteredmény, következő feladat.
- A letöltéseket, a restore-példányt és a helyi bizonyítékokat külön jóváhagyásig őrizd meg. [Mentési bizonyítékok](docs/DEVELOPMENT_STATUS.md#594-lépés--ellenőrzött-külső-mentés-és-izolált-visszaállítás)
- A kontextusfájlok létrehozása nem új számozott GalaxyClass fejlesztési lépés.
