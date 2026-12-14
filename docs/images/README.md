# GalaxyClass figures / GalaxyClass-ábrák

[English README](../../README.md) · [Magyar README](../../README.hu.md)

| PNG | Pixels / Képpont | Bytes / Bájt | SHA-256 |
| --- | --- | --- | --- |
| [Synthetic / Szintetikus](galaxy-pipeline.png) | 2400 × 1400 | 689746 | `2d35d31c59e181de50f56aa783bfaa371e3c86323a620f61340fd74a9a82d44c` |
| [Historical / Történeti](galaxy-real-example.png) | 2048 × 1720 | 651640 | `e459610732c32ae5d3cbdea243ce81a884dde14ec26c2279e4649a3a082ad9f7` |

| Parameter / Paraméter | Synthetic / Szintetikus | Historical / Történeti |
| --- | --- | --- |
| neuron_count | 80 | 80 |
| blur | 5 | 3 |
| bottom / top | 50 / 255 | 50 / 255 |
| window_half_size / density_window | 4 / 4 | 4 / 4 |
| Sampled points / Mintapontok | 368 | 816 |
| Isolated neurons / Izolált neuronok | 0 | 5 |
| Retained nodes / Megmaradt csúcsok | 80 | 75 |
| Undirected edges / Irányítatlan élek | 91 | 102 |

## English

### Synthetic spiral

[The renderer](../../scripts/render_pipeline.py) creates a 256 × 256 RGB illustration from mathematical functions without observational data. After rotating the centered pixel grid by 0.48 radians and correcting for an axis ratio of 0.80, it computes radius r and angle θ. The two arms follow the zeros of `sin(θ − 2.45 ln(1 + r/12) + 0.55)`. Their light fades with radius. An exponential disk with scale 34 pixels, a Gaussian nucleus with σ = 13 pixels, correlated arm texture and Gaussian sky noise complete the image.

The three seeds are 60820 for the image, 60821 for point selection and jitter, and 60822 for Neural Gas. The third panel captures the first Gaussian blur of the normalized grayscale image before thresholding. Sharpening and morphological processing precede CLAHE. The point panel shows the actual coordinates passed to Neural Gas. With the public `quality_v1` parameters no node was removed. The graph panel reads normalized x, normalized y and local density from `Data.x` (80 × 3, float32) and both edge directions from `Data.edge_index` (2 × 182, int64). Separate metadata and the label are placeholders and are not displayed. No classifier runs.

Two independent runs matched exactly across all 14 recorded arrays and produced identical PNG bytes. A separate call to `build_galaxy_graph` with freshly seeded generators matched the tensors exactly, including shape and dtype, with zero tolerance. The [tests](../../tests/test_render_pipeline.py) also check the coordinates supplied to training. Rendering libraries, fonts and platform differences can change the PNG digest. The renderer is [MIT-licensed software](../../LICENSE). The synthetic PNG is original GalaxyClass documentation with no third-party image input.

**`galaxy-pipeline.png`** © Sandor Levente Dudas / GalaxyClass, 2026. Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

### Historical observation

The three original full-resolution notebook figures show the same zero-based row 9834 in `Galaxy10_DECals.h5` from the [v1 release](https://zenodo.org/records/10845026). Selecting five rows without replacement using NumPy default_rng(160) and taking the fifth identifies this row. The filtered panel includes intensity remapping. The cleaned graph retains 75 of 80 neurons. Node color gives the fraction of selected pixels in a 9 × 9 neighborhood. Edge color gives the smaller endpoint density, a historical diagnostic absent from today's GNN inputs. Original random states for sampling and fitting were not recorded, so the exact historical graph cannot be regenerated from the selection seed. The two figures use different inputs and settings and cannot establish comparative performance or accuracy.

**`galaxy-real-example.png`** is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), including the image processing, graph overlays and layout contributed by GalaxyClass.

Adapted from [Galaxy10 DECaLS v1, W. Henry Leung & Jo Bovy (2024)](https://doi.org/10.5281/zenodo.10845026), image index 9834, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Imaging credit [Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/). Classifications by Galaxy Zoo volunteers. GalaxyClass converted the image to grayscale, filtered it, enhanced contrast, sampled points, overlaid Neural Gas graphs and assembled the panels. The repository’s MIT code license does not apply to this figure.

## Magyar

### Szintetikus spirálgalaxis

[A generálóprogram](../../scripts/render_pipeline.py) megfigyelési adatok nélkül, matematikai függvényekből állít elő 256 × 256 képpontos RGB-illusztrációt. A középponthoz igazított koordinátarendszert 0,48 radiánnal elforgatja, majd 0,80-as tengelyaránnyal korrigálja. Az így kapott r sugár és θ szög alapján a két kart a `sin(θ − 2,45 ln(1 + r/12) + 0,55)` zérushelyei mentén rajzolja ki. A karok fényessége a sugárral csökken. A képet 34 képpont skálahosszú exponenciális korong, 13 képpont szórású Gauss-mag, a karok korrelált textúrája és Gauss-eloszlású háttérzaj egészíti ki.

A kép véletlenmagja 60820, a pontkiválasztásé és a koordináták eltolásáé 60821, a Neural Gasé 60822. A harmadik panel a normalizált szürkekép első Gauss-szűrését mutatja a küszöbölés előtt. A CLAHE-t élesítés és morfológiai feldolgozás előzi meg. A mintapontok a Neural Gas tényleges bemeneti koordinátái. A publikus `quality_v1` paraméterekkel egyetlen csúcsot sem kellett eltávolítani. A gráfpanel a normalizált x és y koordinátát és a helyi sűrűséget a `Data.x` (80 × 3, float32), az élek két irányát a `Data.edge_index` (2 × 182, int64) tenzorból olvassa. A külön metaadat és a címke helykitöltő, az ábrán nem jelenik meg. Osztályozás nem történik.

Két független futás mind a 14 rögzített tömbje és a PNG minden bájtja megegyezett. A frissen inicializált véletlenszám-generátorokkal külön meghívott `build_galaxy_graph` tenzorai alak, adattípus és érték szerint nulla toleranciával egyeztek. A [tesztek](../../tests/test_render_pipeline.py) az illesztéshez átadott koordinátákat is ellenőrzik. Más platform, betűkészlet vagy rajzolókönyvtár eltérő PNG-hashértéket eredményezhet. A generálóprogramra az [MIT licenc](../../LICENSE) vonatkozik. A szintetikus PNG a GalaxyClass saját dokumentációs ábrája, külső kép felhasználása nélkül készült.

**`galaxy-pipeline.png`** © Sandor Levente Dudas / GalaxyClass, 2026. A kép licence [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

### Történeti megfigyelés

A három eredeti, teljes felbontású notebookábra a [v1 kiadás](https://zenodo.org/records/10845026) `Galaxy10_DECals.h5` fájljának ugyanazt a nullától számított 9834-es sorát mutatja. A NumPy default_rng(160) generátorával visszatevés nélkül választott öt sorból az ötödik azonosítja ezt a képet. A szűrt panel az intenzitások átskálázását is tartalmazza. A tisztítás után 80 neuronból 75 maradt. A csúcsok színe a kiválasztott képpontok arányát mutatja 9 × 9-es környezetben. Az élszín a két végpont sűrűségének minimuma, történeti diagnosztikai adat, amelyet a mai GNN nem kap meg. A mintavétel és az illesztés eredeti véletlenállapotait nem rögzítették, ezért a képválasztás magjából a pontos történeti gráf nem állítható elő újra. A két ábra bemenete és beállításai eltérnek, így teljesítmény-összehasonlításra és pontosság igazolására nem alkalmasak.

A **`galaxy-real-example.png`** ábrára a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licenc vonatkozik. Ez kiterjed a GalaxyClass képfeldolgozási, gráfvetítési és ábra-összeállítási munkájára is.

A [Galaxy10 DECaLS v1, W. Henry Leung és Jo Bovy (2024)](https://doi.org/10.5281/zenodo.10845026) 9834-es indexű képének feldolgozása, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Képforrás [Legacy Surveys / D. Lang (Perimeter Institute)](https://www.legacysurvey.org/acknowledgment/). Az osztályozás a Galaxy Zoo önkénteseinek munkája. A GalaxyClass végezte a szürkeárnyalatos átalakítást, a szűrést, a kontrasztjavítást, a mintavételt, a Neural Gas gráfok rávetítését és a panelek összeállítását. A kód MIT licence erre az ábrára nem terjed ki.

## PowerShell

From the repository root, activate the project environment so that `python` resolves to its interpreter. Run the synthetic renderer in its own process because the temporary constructor bindings are shared within a process. It needs no dataset. The parent directory must already exist under `.venv` and the lowercase `.png` path must be new.

A projekt gyökerében aktiváld a projekt környezetét, hogy a `python` annak interpreterét indítsa. A szintetikus ábrát önálló folyamatban készítsd, mert az ideiglenes konstruktorbeállítások az egész folyamatra hatnak. Adatkészlet nem szükséges. A szülőkönyvtárnak a `.venv` alatt már léteznie kell, a kisbetűs `.png` kiterjesztésű fájlnak újnak kell lennie.

```powershell
$out = ".venv/demo-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $out | Out-Null
python -B scripts/render_pipeline.py --output "$out/galaxy-pipeline.png"
if ($LASTEXITCODE -ne 0) { throw "Rendering failed" }
Get-FileHash -Algorithm SHA256 -LiteralPath "$out/galaxy-pipeline.png"
```

Check the file hash against the CLI output. A failed write may leave an incomplete file. Retry in a fresh directory. This command produces only the synthetic example.

Vesd össze a fájl hashértékét a program kimenetével. Íráshiba után csonka fájl maradhat. Új könyvtárban ismételd meg a futtatást. A parancs csak a szintetikus példát készíti el.
