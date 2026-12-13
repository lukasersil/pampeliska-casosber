# Pampeliška a první poryv větru

Dvacetisekundová 3D animace sleduje jeden úbor pampelišky od kvetení po odlet nažky. Obraz i zvuk vznikly lokálně z kódu napsaného v Codexu.

## Přehrát video

https://github.com/user-attachments/assets/a52baeaa-fcf2-4ea3-a71e-d48666340d78

[Otevřít přehrávač na samostatné stránce](https://github.com/lukasersil/pampeliska-casosber/issues/1) · [Stáhnout originální MP4 ve Full HD](https://github.com/lukasersil/pampeliska-casosber/releases/download/v3.1/Pampeliska-se-zvukem.mp4)

## Vykreslení

Na Macu s Apple Silicon potřebuješ Python 3 s NumPy, kompilátor Apple clang++ z Command Line Tools a FFmpeg s enkodéry libx264 a AAC. Na vykreslení si nech alespoň 3 GB volného místa. V rozbalené složce spusť tento příkaz.

```sh
python3 render.py --output Pampeliska-se-zvukem.mp4
```

Výchozí export má 1920 × 1080 pixelů, 24 snímků za sekundu a stereofonní zvuk. Pro rychlejší kontrolu pohybu stačí menší obraz a méně vzorků objektivu.

```sh
python3 render.py --width 960 --samples 8 --output nahled.mp4
```

## Zvuk louky

`soundtrack.py` vytváří stereofonní zvuk při 48 kHz. Krátká vzdálená ptačí volání vznikají změnou frekvence oscilátoru. Při proměně květu kolem 7,5 s se ozve tření suchých kvítků a při sklouznutí chomáčku krátké zašustění. Poryv před odletem nažky proběhne trávou zleva doprava. Jeho časování vychází z hodnoty `RELEASE` ve scéně.

Samostatnou zvukovou stopu vytvoříš příkazem `python3 soundtrack.py louka.wav`. Běžný export přes `render.py` ji přidá do videa automaticky.

## Úpravy scény

- V souboru `anthesis.py` třída `Corollas` určuje délku, zakřivení, kroucení a barvu jednotlivých kvítků. Ohyb postupuje od báze ke špičce. Třída `Involucre` vytváří dvě různě dlouhé řady zelených listenů. Jejich pohyb postupně omezuje prostor uvnitř úboru.
- Kolem 7,5 s se mezi zaschlými kvítky objevují první světlé špičky. Odhalené konce vláken se začnou ohýbat do stran, zatímco jejich báze ještě svírají zelené listeny. Zaschlé korunky se skládají dovnitř. Malý chomáček zachycený na okraji se nakloní a sklouzne.
- V souboru `scene.py` řídí `seed_growth` dozrávání nažek, `folded_pappus` rozevírání jejich chmýru a `hero_matrix` dráhu jedné odlétající nažky. Okamžik jejího uvolnění určuje `RELEASE`. Funkce `camera` po celou proměnu drží úbor v záběru a k rozvinutému chmýří se plynule přiblíží. Časy jsou v sekundách a délky v centimetrech.
- `renderer.mm` přenáší geometrii jednotlivých fází na grafickou kartu. `optics.metal` počítá prosvítání tkání, stíny ve štěrbinách, odlesky vláken a hloubku ostrosti. `render.py` vykreslí snímky a spojí je se zvukem do MP4.

Pro výtvarnou kontrolu tvaru odkvetlého úboru, vyčnívajících zaschlých korunek a počátečního sevření chmýru posloužila fotografická série. Obrazová data filmu vytváří renderer. [Fotografická sekvence na Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Loewenzahn_Taraxacum_officinale.jpg)
