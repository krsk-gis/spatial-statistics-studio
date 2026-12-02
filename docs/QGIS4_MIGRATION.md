# Spatial Statistics Studio 2.3.8 · QGIS 4 kompatibilitás

## Röviden

A 2.3.8-as változat egyetlen ZIP-csomagként fut QGIS 3.40-től QGIS 4.x-ig. A kódot a hivatalos PyQGIS 4 Checker hibátlannak találja, és a bővítményt valódi QGIS 3.40, 3.44 és 4.4 környezetben ténylegesen betöltöttük és lefuttattuk.

## A jelentett hiba oka

A hibaüzenetben szereplő sor (`icons.py`, 131. sor, `pixmap.fill(Qt.transparent)`) a 2.3.6-os kódból származik. A repository 2.3.7-es commitjában ez a sor már `Qt.GlobalColor.transparent`, és a 148. sorban van. A 2.3.6-os kódot QGIS 4.4 alatt betöltve pontosan a jelentett `AttributeError` jelenik meg, a 2.3.7-es és a 2.3.8-as kód viszont hiba nélkül töltődik be. A QGIS 4.4 alatt tesztelt példány tehát a javítás előtti kódot tartalmazta. Érdemes ellenőrizni, hogy a plugins.qgis.org oldalra feltöltött 2.3.7-es ZIP melyik kódból készült. A 2.3.8-as csomag ettől függetlenül minden javítást tartalmaz.

## Ellenőrzés

### Statikus ellenőrzés

| Eszköz | Eredmény |
|---|---|
| PyQGIS 4 Checker (`ghcr.io/qgis/pyqgis4-checker:main-ubuntu`, `pyqt5_to_pyqt6.py`) a 2.3.8-as ZIP tartalmán | 0 találat, kilépési kód 0 |
| Ugyanez a 2.3.6-os kódon (kontroll) | 137 találat, köztük `icons.py:131 add 'GlobalColor' before 'transparent'` |
| Közvetlen `PyQt5` / `PyQt6` import | nincs, minden import `qgis.PyQt` alól jön |
| `exec_()`, `QVariant`, `QRegExp`, `QDesktopWidget` | nincs |
| flake8 és black (120 karakteres sorhossz) | az új tesztfájl tiszta, a black az egész bővítményt rendben találja, a flake8 csak a self-test HTML-sablonjának három korábbi hosszú sorát jelzi |

### Futásteszt valódi QGIS-ben

A `tests/qgis_runtime_test.py` szkript valódi Qt-widgetekre épülő QGIS-interfésszel tölti be a bővítményt. A tesztet a kész ZIP kicsomagolt tartalmán futtattuk.

| Környezet | Qt | Python | NumPy / SciPy / scikit-learn | Eredmény |
|---|---|---|---|---|
| QGIS 3.40.15 Bratislava | 5.15.13 | 3.12.3 | 1.26.4 / 1.11.4 / 1.9.1 | 81/81 ellenőrzés, self-test 24/24 |
| QGIS 3.44.16 Solothurn | 5.15.18 | 3.14.4 | 2.3.5 / 1.18.1 / 1.9.1 | 81/81 ellenőrzés, self-test 24/24 |
| QGIS 4.4.0 Auckland | 6.10.2 | 3.14.4 | 2.3.5 / 1.18.1 / 1.9.1 | 81/81 ellenőrzés, self-test 24/24 |

A tesztelt területek:

| Terület | Mit ellenőriz a teszt |
|---|---|
| Inicializálás és eltávolítás | `classFactory`, `initGui`, `unload`, a menü kiürül, a dokk eltűnik |
| Menü és almenük | 6 csoport-almenü ikonnal, 20 eszközmenüpont ikonnal |
| Eszköztár | saját eszköztár, gomb és legördülő menü |
| Ikonok | mind a 21 algoritmus ikonja mind a négy stílusban (QPainter, QPixmap, QSvgRenderer) |
| Processing provider | regisztráció, 21 algoritmus, paraméterdefiníciók, súgószöveg |
| Párbeszédablakok | mind a 21 eszköz Processing-párbeszédablaka a Studio előtöltött paramétereivel, és a modális `open_algorithm` útvonal |
| Studio panel | megnyitás, 8 színtéma, nézetmenü, katalógusszűrés, rövid nevek, alaphelyzet, helyi menü, legutóbbi eszközök |
| Mintarétegek | mindkét minta GeoPackage betöltése |
| Térbeli regresszió | GLR (OLS, logisztikus, Poisson, NB2), GWR, GWPR, logisztikus GWR, MGWR, SAR, SEM, SAC, feltáró regresszió, Random Forest regresszió és osztályozás, mentett GLR-modell alkalmazása |
| Sűrűségalapú klaszterezés | HDBSCAN (burkolóval is), OPTICS, paraméterérzékenység |
| Pontmintázat | legközelebbi szomszéd, szórásellipszis, Ripley K/L, KDE raszter |
| Térbeli autokorreláció | globális Moran I, Geary C, lokális Moran I, Gi*, súlymátrix-diagnosztika |
| Többléptékű rácsháló | négyzet és hatszög rács együtt, LISA-val |
| Eredményrétegek, szimbolizáció | a self-test és a kiegészítő futások minden kimeneti réteget és HTML-jelentést létrehoznak |
| Számszerű egyezés | a determinisztikus kimenetek 10⁻⁶ relatív tűréssel egyeznek a tárolt referenciaértékekkel |

## Módosítások a 2.3.8-ban

| Fájl | Módosítás |
|---|---|
| `metadata.txt` | `version=2.3.8`, `qgisMaximumVersion=4.99`, changelog, `experimental=True` marad |
| `studio.py`, `guide_en.html`, `guide_hu.html`, `CITATION.cff`, `README.md` | verziószám és a QGIS 4 támogatás feltüntetése |
| `selftest.py`, `selftest_expected.json` | a HDBSCAN referencia-összevetése holtversenymentes beállítással fut (lásd lent) |
| `guide_en.html`, `guide_hu.html` | az önellenőrzés leírása kiegészült a HDBSCAN-magyarázattal |
| `tests/qgis_runtime_test.py` | új futásteszt QGIS 3 és 4 alá (nem kerül a ZIP-be) |

A Qt6-os enumerációs migráció (teljesen minősített `Qt`, `QPainter`, `QgsWkbTypes`, `QgsProcessing` stb. enumok) már a 2.3.7-es commitban megtörtént. A 2.3.8 ezt valódi QGIS 4 futással igazolja, és nem talált további Qt- vagy QGIS-API-hibát.

### HDBSCAN és a self-test

QGIS 4.4 alatt az első futásnál a self-test HDBSCAN-esete eltérést jelzett. A vizsgálat szerint ez nem Qt6-hiba. Az alapbeállításnál (minimális mintaszám = minimális klaszterméret = 8) a 765 MST-élből csak 693-nak van különböző súlya, mert sok kölcsönös elérhetőségi távolság egy magtávolsággal egyenlő. Az egyenlő élek sorrendjét a NumPy `argsort` függvénye adja, ennek megvalósítása pedig a processzor utasításkészletétől függ (AVX-512, AVX2 vagy általános kód). Ugyanazon a gépen a bővítmény eredménye bitre megegyezik a scikit-learn `HDBSCAN` eredményével (korrigált Rand-index 1,0, azonos tagsági erősség), és a scikit-learn ugyanígy gépfüggő. A három rendezési változat 5 vagy 6 klasztert ad ugyanarra az adatra.

A klaszterező algoritmus ezért nem változott. A self-test most 2-es minimális mintaszámmal hasonlítja össze a HDBSCAN-t, ennél nincs érdemi holtverseny, mindhárom rendezési változaton bitre azonos az eredmény (12 klaszter, egyezik a scikit-learnnel), és NumPy 1.26 alatt (QGIS 3.40) is egyezik a referenciával. Az alapbeállítású HDBSCAN-eset továbbra is lefut, de a számait nem hasonlítja össze.

## Fennmaradó kockázatok és nyitott pontok

1. A tesztek Linuxon, Docker-konténerben futottak, a grafikus felület képernyő nélküli (offscreen) módban. Windows OSGeo4W alatt nem volt lehetőség tesztelni. A Windows-specifikus részek (fájltársítással megnyitott HTML-jelentés, betűtípusok, magas DPI-s ikonok) kézi ellenőrzést igényelnek.
2. A felület működését programból ellenőriztük. Tényleges kattintgatás, vizuális áttekintés és a futtatás gombbal indított eszközök kézi kipróbálása QGIS 4.4 alatt még javasolt.
3. QGIS 4.0 és 4.2 külön nem volt tesztelve, csak a 4.4-es kiadás. Mivel a QGIS 4.x sorozat API-ja stabil, ez kis kockázat.
4. Az XGBoost-ág nem volt tesztelve, mert a tesztkörnyezetekben nincs `xgboost` csomag. A scikit-learn hiányát a bővítmény érthető hibaüzenettel jelzi (QGIS 3.40 alatt ellenőrizve).
5. Az alapbeállítású HDBSCAN eredménye gépenként kissé eltérhet a holtversenyben lévő távolságok miatt, ugyanúgy, mint a scikit-learnben. Ha gépfüggetlen eredmény kell, a stabil rendezés (`kind="stable"`) bevezetése megfontolható, de ez a jelenlegi eredményeket és a scikit-learnnel való egyezést is megváltoztatná, ezért ebben a kiadásban nem került be.
6. Az `experimental=True` beállítás marad. A kézi Windows-teszt után `experimental=False` megfontolható.

## A teszt újrafuttatása

```bash
docker run --rm -v "$PWD:/w" -w /tmp -e QT_QPA_PLATFORM=offscreen ghcr.io/qgis/pyqgis4-checker:main-ubuntu bash -c "pip install --break-system-packages -q scipy scikit-learn && python3 /w/tests/qgis_runtime_test.py /w"
```

QGIS 3 alatt ugyanez a `qgis/qgis:3.40` vagy `qgis/qgis:3.44` image-dzsel fut. A hivatalos checker:

```bash
docker run --rm -v "$PWD:/workspace" -w /workspace ghcr.io/qgis/pyqgis4-checker:main-ubuntu pyqt5_to_pyqt6.py --dry_run --logfile /workspace/pyqt6_checker.log spatial_statistics_studio
```
