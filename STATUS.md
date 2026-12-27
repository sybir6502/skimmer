# Stan prac i zadania

Plik do synchronizacji pracy między komputerami. Przed rozpoczęciem pracy
przeczytaj go, a po zakończeniu zaktualizuj: co zrobione, co w toku, co dalej.

Ostatnia aktualizacja: 2026-12-19

## Gdzie co jest

| Co | Gdzie |
|---|---|
| Kod programu | to repozytorium (`main`) |
| Skrypt treningu | `train/train_cw.py` (aktualna wersja, z `--chunk-words`, `--join`, `--no-amp`, `--min-snr`, `--init`, `--dilations`) |
| Dane treningowe | poza repo: `skimmer dataset --out dane --count 30000` (seed 1, ok. 1,8 GB) |
| Modele `.cwnn` | poza repo (zob. niżej); do dołączenia do release, gdy będą gotowe |
| Komputer treningowy | Windows 10, GTX 1070 8 GB, 16 GB RAM, venv w `D:\projekty\skimmer` (PyTorch 2.14.1+cu126) |

## Zrobione

### Dekoder neuronowy: przyczyna porażki i poprawka

* Pierwszy trening (`train_cw.py` bez zmian, 30 epok) dał CER walidacyjny
  0,73 i model nieużywalny. Więcej epok, większy model, niższy LR, mniejsze
  batche ani samo filtrowanie po SNR nic nie zmieniały.
* Wykluczone: dane (tekst zgadza się z kluczowaniem w 100% przykładów, cechy
  z kluczowaniem bez przesunięcia), CTC na GPU (zgodne z CPU), BatchNorm.
* **Przyczyna:** za długie przykłady (6–40 s, 20+ znaków). CTC utyka na
  plateau, na którym zgaduje tylko częste słowa („CQ”, „TEST”, „5NN”). Na
  sztucznym Morse'ie z jednym słowem na przykład ta sama sieć uczy się
  bezbłędnie (CER 0,000), a z 2–4 słowami nie uczy się wcale; tak samo BiLSTM.
* **Poprawka:** `--chunk-words 3` tnie przykłady na fragmenty 1–3 słów
  (cięcie w środku przerwy między słowami, wyznaczonej z kluczowania).

### Wyniki modeli (walidacja offline, pełne przykłady)

Procent poprawnych znaków / całych komunikatów:

| SNR | mały, 96 kan. (`model_chunk.cwnn`) | duży, 128 kan., 12 bloków (`model_chunk_big.cwnn`) |
|---|---|---|
| ≥ 15 dB | 97,6% / 71,1% | 96,4% / 57,9% |
| 10–15 dB | 88,3% / 47,3% | 88,1% / 37,5% |
| 5–10 dB | 56,3% / 2,7% | 59,6% / 3,6% |
| < 5 dB | ~5–10% / 0% | ~4–18% / 0% |

### `skimmer bench` (seed 7, 100 przebiegów)

IQ, 1200 stacji. Spot = stacja zgłoszona z poprawnym znakiem; błędne spoty
na 100 stacji:

| | klasyczny | mały model | duży model |
|---|---|---|---|
| zgłoszone / CER (wszystkie) | 43,8% / 49,2% | 44,1% / 42,9% | 47,8% / 41,4% |
| 10–15 dB, zgłoszone / CER | 63,9% / 27,9% | 67,3% / 15,3% | 71,7% / 13,1% |
| 15–20 dB, zgłoszone / CER | 85,6% / 13,7% | 84,7% / 7,5% | 89,8% / 5,7% |
| błędne spoty na 100 stacji | **0,2** | 6,9 | 5,1 |

Audio (600 stacji): klasyczny 43,0% / 53,4%, 0,7 błędnych spotów; mały
41,3% / 50,0%, 8,8; duży 44,7% / 48,8%, 5,0.

W skimmerze duży model wypada lepiej niż mały (odwrotnie niż offline).

**Problem:** sieć nie wstawia spacji w przerwie między powtórzeniami nadania
(1,5–3,5 s w generatorze), np. `PSE K CQ` → `PSE KCQ`. Gdy nadanie kończy się
znakiem, powstają błędne spoty typu `VE5MCQ`. W treningu każdy przykład był
jednym nadaniem, więc długiej przerwy oznaczonej spacją sieć nie widziała.
Poprawka: `--join` (pary nadań z 0,5–3 s szumu między nimi, etykieta ze spacją).

### Hermes Lite 2 (`--source hl2`)

* Moduł `src/hl2.rs`: wykrywanie rozgłoszeniem UDP, protokół 1, odbiór
  (MOX nieustawiany i drive 0, chyba że włączono nadawanie, zob. „Nadawanie przez HL2”), wzmocnienie LNA, filtry N2ADR według pasma.
* Sprawdzone z prawdziwym HL2 (gateware 73.2, 192.168.1.21) na 40 m: decode
  i GUI czytają stacje. I/Q z radia jest lustrzane względem pozostałych źródeł,
  dlatego jest sprzęgane (sprawdzone przestrojeniem o 3 kHz: stacje zostają
  na swoich częstotliwościach).
* Filtry N2ADR: bity OC zgodne z `Hermes_BandDict` z Quiska i stroną N2ADR.
  Sprawdzone pomiarem (2026-12-19): na 7,1 MHz filtr 160 m tłumi o ok. 48 dB
  wobec 0x44; na 14,05 MHz filtr 40 m tłumi o ok. 30 dB wobec 0x48; na 28 MHz
  filtr 15 m obniża szum o 7 dB wobec 0x60. Działania HPF (bit 6) nie
  udało się jednoznacznie pokazać (na 1 MHz szum -6 dB, najsilniejszy prążek
  bez zmian, może to prążek wewnętrzny).
* Częstotliwość próbkowania dobierana tak, żeby szerokość po decymacji
  odpowiadała `--span` (25/50 kHz: 48/96 kHz, 60–100 kHz: 192 kHz,
  200 kHz: 384 kHz); sprawdzone dla 25–200 kHz.
* Niesprawdzone: Windows. Po Ctrl-C radio nie dostaje polecenia stop
  (strumień leci dalej, następne uruchomienie go przejmuje).

### Windows

* Program kompiluje się i działa na Windows dla źródeł IQ (commit `0fbf3ab`);
  sprawdzone: testy, `gen`, `decode` z pliku, GUI, `bench`, `--model`.
* Paczka `skimmer-0.1.0-windows-x86_64.zip` (statyczny runtime C) zbudowana
  lokalnie; **nie opublikowana** jako release.
* README opisuje wersję Windows (commit `3718df0`).
* Decyzja: audio z radia i CAT na Windows na razie nie robimy.

### Douczenie z `--join`: `RC_model_join_big.cwnn`

Duży model douczony 20 epok z `--chunk-words 3 --join` (start z
`model_chunk_big`). SHA-256 pliku:
`da55109ffb5e3cc6fe738d543146e7926dc0f303df1dcaecdabcdc0e55844ae8`.

`skimmer bench --seed 7 --runs 100`, zgłoszone / CER / błędne spoty na 100 stacji:

| | klasyczny | duży bez `--join` | **RC_model_join_big** |
|---|---|---|---|
| IQ, wszystkie | 43,8% / 49,2% / 0,2 | 47,8% / 41,4% / 5,1 | **47,9% / 40,9% / 3,3** |
| IQ, 10–15 dB | 63,9% / 27,9% | 71,7% / 13,1% | **75,1% / 12,5%** |
| IQ, 15–20 dB | 85,6% / 13,7% | 89,8% / 5,7% | **92,6% / 4,7%** |
| audio, wszystkie | 43,0% / 53,4% / 0,7 | 44,7% / 48,8% / 5,0 | **45,3% / 48,3% / 3,3** |

Słów sklejonych z `CQ` w odczytach IQ: 39 zamiast 295. Pozostałe błędne spoty
to zwykłe błędy odczytu znaku (np. `K0D`, `C1ERR`), nadal ok. 15× więcej niż
z klasycznego dekodera.

## W toku

* `RC_model_join_big.cwnn` do testu w terenie (Hermes Lite 2, porównanie z RBN).
* Douczenie sieci (szerszy SNR, wolne tempo): plan w `train/DOUCZENIE.md`.

## Modele: nazwy i obieg

* Modele nie trafiają do repozytorium (`*.cwnn` i `*.checkpoint` są
  w `.gitignore`). Wybrany, gotowy model dołączamy do release.
* Obiecujące modele po treningu dostają prefiks `RC_` w nazwie pliku (np.
  `RC_model_join_big.cwnn`). Pliki `RC_` przenosimy przez Google Drive na
  stanowisko testowe.
* Checkpointy (do wznawiania treningu) przenosimy poza GitHubem.

## Test w terenie: Hermes Lite 2 i RBN

Plan: modele `RC_` uruchomić w innej lokalizacji z Hermes Lite 2 i dobrą
anteną, równolegle z klasycznym dekoderem, i porównać spoty z tym, co
w tym samym czasie i paśmie pokazuje RBN (Reverse Beacon Network).

* Źródło dla HL2 jest gotowe: `--source hl2` (zob. wyżej „Hermes Lite 2”).

### Pierwsze porównanie z RBN (2026-12-19, 13:05–13:34 UTC)

40 m (7001–7055 kHz), HL2 z N2ADR, klasyczny dekoder (bez modelu), 29 min;
spoty RBN z telnetu (login SQ5TK). Skrypty i dane poza repo (scratchpad).

* RBN: 2823 spotów CW w tym paśmie, 144 znaki; połowa (72) słyszana tylko
  przez dalekie skimmery (USA, Azja). My: 19 spotów, 15 znaków.
* Częstotliwości zgadzają się z RBN co do 0,1 kHz (kalibracja HL2 dobra),
  prędkości też (np. 28/27, 16/16, 26/26 WPM).
* **Poprawne znaki:** 8 stacji (SM4OTI, E71A, DH2UAI, DD7CW, RT85ZK, OK5NZ,
  HG5C, IQ3AAY). **Błędne:** 7 z 15 naszych znaków: IK1SOW→`IK1SOE`,
  DL1NCH→`DL1NTEH`, OH2CIP→`H2CIP`, 9A0V→`9A2T`, RQ6OG→`RQ6OM`,
  DD7CW→`DD7CWDT`, `I5E`. W `bench` klasyczny dekoder ma 0,2 błędnych spotów
  na 100 stacji; na prawdziwym paśmie jest dużo gorzej.
* **Silne stacje bez spotu:** ok. 50 stacji słyszanych przez pobliskie
  skimmery RBN (np. DK4AC 12 WPM, DL3YEE, EA4BB, F4HXJ), u nas kanał z
  tekstem-śmieciami. U DK4AC kanał oszacował 49–60 WPM zamiast 12 WPM
  (`DE DK SEATN SKHEAC`), obok silna stacja 170 Hz dalej. Do zbadania:
  śledzenie prędkości (zawyżanie przy wolnych stacjach) i separacja sąsiednich
  sygnałów.
* **SNR:** dla poprawnych spotów nasz SNR = SNR pobliskich skimmerów RBN
  + ok. 16 dB (odch. std. 7 dB, n=12). Różnica to głównie inna szerokość
  odniesienia (my: 50 Hz).
* Następny krok: to samo z modelem `RC_model_join_big.cwnn` (brak go na tym
  komputerze) i dłuższy pomiar.
* Do porównania z RBN: zapisywać spoty z obu dekoderów z czasem
  (klaster DX skimmera, port 7300) i pobrać spoty RBN z tego samego okresu.

### Ocena na nagraniu (2026-12-19, zawody na 40 m)

Nagranie HL2 `--record` (192 kHz, 7001–7055 kHz) i log RBN w
`~/skimmer-nagrania/2026-12-19_40m/` (poza repo; 2 h od 14:01 UTC).
Fragment 29 min (`test30/`), klasyczny dekoder, `tools/rbn_eval.py`:

| wersja | trafność | pokrycie | błędne znaki |
|---|---|---|---|
| start | 65% | 55% | 62 |
| + odrzucanie doklejonych/uciętych wariantów (`overlaps`), bez `5NN…` | 73% | 55% | 42 |
| + MASTER.SCP (znak spoza bazy: 3 odczyty z kontekstem albo 5) | 89% | 55% | 14 |
| + rozdzielanie sklejonych słów (`CQRZ9LR` → `CQ RZ9LR`) | 88% | 57% | 16 |

Trafność = znaki, które RBN widział (≥2 skimmery); pokrycie = stacje
potwierdzone przez ≥2 pobliskie skimmery RBN, które zgłosiliśmy.
Przeoczone (`tools/missed.py`): ok. 19 kanałów z tekstem-śmieciami (6 z
prędkością zawyżoną o >30%), 12 z prawie dobrym znakiem.

Śledzenie prędkości: długi znak przed zablokowaniem tempa jest kreską
wolnej stacji, a nie zakłóceniem (`decoder.rs`, `commit_mark`). `bench`
8–14 WPM: zgłoszone 28,6% → 36,1%, CER przy ≥ 20 dB 26,4% → 13,0%;
14–40 WPM bez zmian. Na `test30`: 88% / 57% (82 ze 143).

Całe 2 h (673 stacje potwierdzone, 452 w pobliżu):

| wersja | znaków | nieznane RBN | trafność | pokrycie |
|---|---|---|---|---|
| przed zmianami (`398ee2d`) | 550 | 216 | 61% | 44% |
| po zmianach (SCP, warianty, sklejone słowa, prędkość) | 376 | 66 | 82% | 44% |

### Sieć na prawdziwym paśmie (`RC_model_join_big`, 2026-12-19)

* **Silne sygnały:** sieć uczona do 20 dB, na paśmie stacje mają 25–60 dB
  i sieć je psuła (`test6`: pokrycie 15% wobec 62% klasycznego; `bench`
  25–45 dB: zgłoszone 9,2%, CER 59,6%). Poprawka: wejście sieci ściszane do
  18 dB nad szumem (`NN_MAX_LEVEL_DB` w `analyzer.rs`): `bench` 25–45 dB
  84,2% / CER 6,2%; `test6` 77% / 57%.
* **Szybkość:** było 2,3× wolniej niż czas rzeczywisty (60 kHz, zawody,
  i5-6300U). Teraz: tanh z aproksymacji Padé zamiast `f32::tanh` (40% czasu),
  wersja AVX2 wybierana w czasie działania, pomijanie okien z samym szumem
  (ok. 18%), pula wątków (wszystkie rdzenie, kolejność wyników zachowana,
  najwyżej 2 okna w toku na kanał). Okno 4 s: 83 → 31 ms; `test6` (6 min):
  828 → 170 s, czyli ok. 0,5 czasu rzeczywistego.
* **Gubione znaki w środku znaku wywoławczego** (US1VM → U1VM, US1M): nie
  przez granice okien (okno 4× dłuższe daje to samo) ani wagę kluczowania;
  to błąd samej sieci. Opis w `train/DOUCZENIE.md`.
* **Oba dekodery naraz** (z `--model`): spoty klasycznego jak dotąd, spot
  z sieci tylko gdy klasyczny ma na tym kanale dokładnie to samo słowo.
  `test6`:

| | trafność | pokrycie |
|---|---|---|
| klasyczny | 87% | 62% |
| sama sieć | 78% | 55% |
| oba, potwierdzenie przez klasyczny | 84% | 68% |

### Ucięte fragmenty znaków i pewność odczytu (2026-12-19)

* Znak spoza MASTER.SCP jest odrzucany, gdy na tym kanale co najmniej 2×
  częściej czytany znak ma ten sam początek lub koniec (BG0T obok BG0DLA,
  T4LM obok RU4LM, Z3U obok Z32TO; `same_ends` w `spots.rs`). Spot z sieci
  wymaga też, żeby klasyczny tracker nie wolał wariantu (YO4N przy YO4NF).

| | trafność | pokrycie |
|---|---|---|
| 6 min, oba dekodery | 84% → 87% | 68% → 65% |
| 30 min, klasyczny | 88% → 90% | 57% → 57% |
| 30 min, oba dekodery | 85% → 90% | 62% → 59% |
| 2 h, klasyczny | 82% → 87% (nieznane 66 → 45) | 44% → 44% |

* Pewność odczytu z sieci (maks. prawdopodobieństwo znaku w CTC, słowo =
  najsłabszy znak) dobrze rozdziela odczyty (30 min, 7335 słów: próg 0,7
  zostawia 92,5% prawdziwych i 65% pomyłek), ale nie zmienia spotów: spoty
  z sieci i tak potwierdza klasyczny, a pozostałe pomyłki pochodzą
  z klasycznego, który pewności nie ma. Domyślny próg 0,5
  (`SKIMMER_CONF_MIN`, zapis `SKIMMER_CONF_LOG`) działa dla sieci i dla
  dekodera bayesowskiego.
* Porównanie z RBN tylko na stacjach wołających CQ (RBN to w 99,5% spoty
  CQ): stacja liczy się, gdy w tekście jej kanału stoi przy CQ/TEST. 30 min,
  przed poprawką fragmentów: klasyczny 91% / 55%, oba 89% / 59%; mediana 47
  pobliskich skimmerów RBN 99% / 58%, najlepszy (S53A) 92% / 76%.

### Dekoder bayesowski (eksperymentalny, 2026-12-19)

`src/bayes.rs`, włączany `--decoder bayes` (też `decoder = bayes` w pliku konfiguracyjnym i w `bench`). Przód wspólny
z klasycznym (obwiednia, próg, korekta zniekształcenia długości): klasyczny
oddaje surowe odcinki (długość i średnia odległość od progu w dB). Tył:
wiązka 48 hipotez, każda z własną prędkością i długością przerwy między
znakami; znak klucza = kropka / kreska / zakłócenie, przerwa = między
elementami / znakami / słowami / zanik w elemencie; długości log-normalne,
częstości znaków; tekst zatwierdzany przy zgodzie 98% prawdopodobieństwa,
pewność znaku = udział zgodnych hipotez. Parametry strojone na `bench
--seed 11`, sprawdzone na `--seed 7` (100 przebiegów).

| | klasyczny | bayesowski |
|---|---|---|
| bench seed 7, zgłoszone / CER | 44,1% / 49,2% | 49,0% / 50,9% |
| bench, 5–10 dB / ≥ 20 dB / wydłużone przerwy | 12,7 / 83,3 / 33,3% | 21,2 / 92,3 / 46,0% |
| 6 min, trafność / pokrycie | 87% / 62% | 93% / 60% |
| 30 min | 90% / 57% | 92% / 57% |
| 2 h | 87% / 44% | 90% / 43% |

Na paśmie zysk jest w trafności (próg pewności 0,5, `SKIMMER_CONF_MIN`),
pokrycie bez zmian: obie wersje mają ten sam przód i tam giną stacje.
Szybkość: 2 h w 831 s (0,12 czasu rzeczywistego).

Sprawdzone i odrzucone (bez zysku na nagraniach):
* głosowanie po literach z powtórzeń znaku (wyrównanie odczytów do
  środkowego, większość na pozycji): pokrycie +0–1 stacji, trafność −2–3 pkt,
  także przy ostrych warunkach (prawdziwa większość, tylko znaki z bazy);
* premia za znak z MASTER.SCP wewnątrz dekodera bayesowskiego: przesuwa
  wynik między pokryciem a trafnością (6 min: 87% / 65% przy sile 4), nie
  poprawia obu; zostaje parametrem (`SKIMMER_BAYES`, pola 7–8), domyślnie 0.

### Viterbi na ramkach (2026-12-20)

Dekoder bayesowski czyta teraz obwiednię ramka po ramce zamiast odcinków
z progu (`SKIMMER_BAYES_FRAMES=0` przywraca odcinki). Dla ramki: logarytm
ilorazu wiarygodności „nośna w szumie” (rozkład Rice'a, mieszanina poziomów
1 / 0,5 / 0,25 sygnału z wagami 0,85 / 0,12 / 0,03 na zaniki) do „sam szum”,
obcięty do ±8 i podzielony przez długość uśredniania (ramki skorelowane),
waga 3. Hipoteza zmienia stan klucza z wyprzedzeniem 3 ramek, kara 1 za
zmianę; poniżej 4 dB sygnał/szum ramka liczy się jako przerwa. Hipotezy bez
alokacji (krótkie bufory w miejscu Stringów): 6 min w 68 s zamiast 145 s,
2 h w 35 min (0,29 czasu rzeczywistego).

| | klasyczny | bayes (odcinki) | bayes (ramki) |
|---|---|---|---|
| bench seed 7, zgłoszone / CER | 44,1% / 49,2% | 49,0% / 50,9% | 48,5% / 47,7% |
| 6 min, tylko CQ: trafność / pokrycie | 89% / 57% | 95% / 55% | 92% / 60% |
| 30 min, wszystkie (nowa ocena) | 90% / 60% | 92% / 61% | 85% / 65% |
| 30 min, tylko CQ | 94% / 59% | 94% / 59% | 91% / 64% |
| 2 h, wszystkie (nowa ocena) | 87% / 48% | 90% / 47% | 88% / 51% |

Niższa trafność to głównie prawdziwe stacje wołające (np. „HA4FY 5NN 28”),
których RBN nie zgłasza; z 11 nieznanych znaków w 30 min tylko T7X (DM7X)
był pomyłką. Ranking wśród 47 pobliskich skimmerów RBN (30 min, ta sama
miara): 18. miejsce, mediana 60%, najlepsze OK2PMU 78% i S53A 76%.

Ocena `rbn_eval.py` poprawiona: stacja zmieniająca częstotliwość pasuje do
każdej swojej częstotliwości z RBN (wcześniej tylko do mediany).

Brakujące stacje (30 min, 50 ze 143): 15 za słabych w naszym nagraniu
(< 15 dB w 47 Hz; antena i QTH), ok. 7 przekłamanych przez RBN (HB9N zamiast
HB9NE, G0DLA zamiast BG0DLA…), ok. 28 z sygnałem — część to wołający, których
nie zgłaszamy bez kontekstu CQ.

Sprawdzone i odrzucone: obniżenie progu squelch klasycznego dekodera (6 → 3
dB) — więcej słabych odczytów, ale gorszy CER i mniej zgłoszonych; wyższy
próg pewności dla ramek (0,7–0,95) — trafność rośnie wolniej, niż spada
pokrycie.

### Odejmowanie silnych sąsiadów (2026-12-20, odrzucone)

Przeciek nośnej silnego kanału do koszyków ±3 przewidziany z widma okna
Hanna (X(k) = X(s)·H(k−q)/H(s−q), sprawdzone testem z dokładnością 0,1%)
i odjęty w dekoderze oraz w wykrywaniu kanałów (lokalne maksimum na widmie
po odjęciu, kanał już 2 koszyki od innego). 30 min:

| | bez | odejmowanie | + wykrywanie (6 dB) | + wykrywanie (12 dB) |
|---|---|---|---|---|
| kanały | 653 | 653 | 1278 | 994 |
| czas | 7 min | 7 min | 13 min | 11,4 min |
| pokrycie | 92 | 91 | 93 | 93 |
| trafność | 86% | 86% | 83% | 85% |

Mało do wygrania: z 35 słyszalnych, a nieznalezionych stacji 24 leżą na
częstotliwości stacji, którą znajdujemy (wołający na częstotliwości
prowadzącego, nadający na zmianę z nim, i przekłamania RBN), tylko ~6 jest
100–200 Hz od silnej stacji. Zysk 1 stacji za 60% więcej obliczeń i nowe
śmieci (I7B, NC5MPR). Łatka: scratchpad `subtract_experiment.patch`
(niezachowana w repo).

### Równoległe kanały (2026-12-20)

Analizator kolejkuje wejście każdego kanału przez 16 ramek (43 ms) i potem
dekoduje kanały równolegle (`std::thread::scope`, kanały rozdawane po jednym;
`SKIMMER_THREADS` ogranicza liczbę wątków). Spoty na test6 są identyczne jak
przed zmianą. Czas test6 na i5-6300U (2 rdzenie, 4 wątki): 69 s → 42 s.

Pomiar w jednym wątku (test6, 68 s): dekoder klasyczny 11 s, Bayes 41 s,
z czego `prune` 19 s (2,85 mln wywołań, średnio 71 hipotez), rozwinięcia
przejść 11,5 s, LLR 2,4 s, commit 2 s. Sortowanie indeksów zamiast hipotez
nic nie dało; następny krok to mniej hipotez do przycięcia (scalanie list
już posortowanych, tańszy `key`) albo mniejsza wiązka.

### Kilka odbiorników HL2 (2026-12-20)

`skimmer decode --source hl2 --bands 7028,14035,18085,21035`: do 4 odbiorników
(rejestr 0x00 C4 bity 5:3, częstotliwości w 0x02–0x05, 19 próbek na ramkę
przy 4 RX), wątek `hl2` rozdziela I/Q na strumienie, jeden silnik na pasmo.
Test na żywo (13:11 UTC, 60 kHz na pasmo, 192 kHz): wszystkie cztery pasma
dekodują, obciążenie DSP 17–38% na pasmo na i5-6300U, SIGTERM zatrzymuje
wszystko. Brakuje: GUI (wybór pasma, kilka wodospadów), `--record` dla wielu
pasm, ustawienia w pliku konfiguracyjnym.

### Sklejone słowa i kopie silnego sygnału (2026-12-24)

Wywołania bez odstępów (`CQCQCQDESQ5TKSQ5TKSQ5TKPSEK`) są dzielone na słowa:
znak powtórzony w ciągu albo jeden znak otoczony samymi znanymi słowami
(`split_run` w `spots.rs`). Wcześniej słowa ponad 20 znaków przepadały.
Spoty czekają 3 s i kopie sygnału słabsze o 10 dB lub więcej, na innych
częstotliwościach, są pomijane (przesterowany odbiornik). Lokalne CQ na 2 m
z HackRF: przed zmianą 0 spotów, po samym dzieleniu 23, z filtrem kopii 1.
`skimmer bench --runs 12`: Bayes 47,2% → 51,4% stacji (długie przerwy 41,5% →
56,1%), błędnych znaków 0; dekoder klasyczny bez zmian.

Poprawka z tego samego dnia: CQ `SP5POT` (60 dB) dało spot na częstotliwości
kopii, a na właściwej żadnego, bo Bayes dawał ostatniej literze pewność ok.
0,4 (próg 0,5) i odczyty się nie liczyły. Teraz:
* powtórzony zgodny odczyt się liczy (`CallTracker::repeats`, tylko Bayes);
* znak zgłoszony przez kopię dostaje częstotliwość i siłę silnego oryginału,
  który ten znak odczytał, choćby niepewnie (`heard`, `release_spots`).

Porównanie z wersją sprzed obu zmian (489aa55): `bench --runs 12` Bayes 47,2% →
52,1%, błędnych 0. Po 20 minut nagrań 40 m z HL2 (Bayes): wieczór 18 → 19 spotów,
ranek 9 → 15, żadna stacja nie ubyła; klasyczny 14 → 14 i 9 → 8 (ubył powtórzony
spot R1OA). Na 15 m i 12 m obie wersje bez spotów, więc te nagrania nic nie mówią.
Z RBN (`rbn_eval.py`, 23.12 22:00–22:59 UTC, 7 MHz, 45 pobliskich stacji): przed
i po zmianach 87% / 24% (13 z 15 znaków, 11 z 45 stacji), klasyczny 93% / 24%.
Zmiany pomagają przy sklejonym nadawaniu i silnych sygnałach, a tu ich nie było.
Większości brakujących stacji pobliskie skimmery RBN też nie słyszały mocno
(zwykle 7–19 dB). Po drodze trzaski (ciąg kropek) dały fałszywy `5H5H`: powtórzony
„znak” z samych kropek liczy się tylko, gdy jest w bazie albo w ciągu z CQ, DE,
TEST, QRZ (`only_dots`), a niepewne odczyty tylko przy CQ/DE.
Kilka skimmerów pod jednym znakiem numeruje się w konfiguracji: `mycall = SQ5TK-1`.

### Test w terenie na 2 m (2026-12-25)

Malina z HackRF w Siedlcach, FT-817 w terenie, wołania ok. 23 WPM, czas UTC.

| Odległość | Moc | Godzina | kHz | SNR |
|---|---|---|---|---|
| ok. 1000 m | najniższa | 15:37:38 | 144100 | 59 dB |
| ok. 1000 m | średnia | 15:38:52 | 144100 | 61 dB |
| ok. 1500 m, drzewa | najniższa | 15:42:43 | 144115 | 61 dB |
| ok. 1500 m, drzewa | najniższa | 15:44:20 | 144115 | 60 dB |
| ok. 1500 m, drzewa | najniższa | 15:44:41 | 144115 | 52–57 dB |

Znak odczytany w każdym wołaniu, spoty na właściwych częstotliwościach
(15:39 i 15:40). Zapas do granicy dekodera to ok. 50 dB, więc test nic nie mówi
o czułości: trzeba 5–10 km albo tłumika. Przy ok. 60 dB tekst sygnału
pojawia się też w kanałach 9–39 kHz dalej (bez spotów).

Tekst był sklejony (`CQCQCQDESQ5TK`), bo przerwy między słowami (3,9–5,0 kropki)
są takie jak między literami (2,9–5,6; przed `PSE` tylko 2,1–2,3): z czasów nie da się
ich odróżnić. Wołanie z 15:37 nie dało spota, bo dekoder zgubił `E` z `DE`
(`CTCCQCQD SQ5TKSQ5TK EEQ5T…`): ciąg się nie dzielił, znak nie miał kontekstu,
a dwa odczyty to wtedy za mało. Poprawki w `spots.rs`:
* ciąg z co najmniej dwoma CQ i przekręconym DE na końcu (`D`, `DI`, `TE`, `NE`)
  jest dzielony i liczy się jako kontekst CQ (`GARBLED_DE`);
* gdy jedna kopia znaku jest przekręcona, wygrywa znak z bazy (SQ5TK, nie
  częstsza część Q5TK);
* na ekranie, w logu i na stronie WWW tekst jest rozklejony (`readable_tail`);
  strumień `--words-port` bez zmian.

Stara i nowa wersja na nagraniach (Bayes): 40 m wieczór 8 → 8, ranek 7 → 7, zawody
209 → 209 spotów, te same; test w terenie: spot już z 15:37 zamiast 15:39.

### Fałszywe spoty z szumu (2026-12-26)

Skimmer 2 m w Warszawie spotował `E5E` i `EI9E`: 6–7 dB, 46–60 WPM, na kanałach
z ciągłym zakłóceniem. Kanał żyje wtedy godzinami, licznik odczytów znaku nie
wygasa, więc przypadkowy ciąg w końcu zbiera ich dość na spot. Teraz sygnał
poniżej 12 dB i od 45 WPM (`like_noise`) daje spot tylko wtedy, gdy wśród
ostatnich 16 słów znak stoi przy CQ, DE, TEST lub QRZ albo jest dwa razy
(`CallTracker::borne_out`). Zwykłych sygnałów to nie dotyczy.

Sprawdzone: 12 h dziennika z Warszawy odtworzone przez `CallTracker` (bez pewności
odczytu): z 12 kandydatów odpada 10, same przypadkowe; zostają SN5WLF i S52ATS
(9 WPM, 11 dB, pewnie też fałszywy, ale skimmer go nie wysłał). Zawody na 40 m,
4 × 4 min: 322 → 322 spoty, te same. Nieusunięta przyczyna: licznik bez wygasania.

Wgrane na oba skimmery 2 m 26.12: Warszawa 08:23, malina 08:58. Na malinie do tego
czasu działała wersja z 24.12: wdrożenie 25.12 zbudowało stare źródła, więc rozklejanie
z testu w terenie (`974cb7b`) działa tam dopiero od 26.12. Przy wgrywaniu porównywać
sumy plików źródłowych z repozytorium, nie tylko patrzeć, czy usługa ruszyła.

### HL2 znika z sieci co 12 godzin (2026-12-26)

24.12 o 23:33:34, 25.12 o 11:33:36 i 23:33:36 CET HL2 przestaje odpowiadać na ok. 80 s
(„not found on the network”), potem wraca samo. Nagranie dzieli się wtedy na dwa pliki
z luką ok. 80 s. Skrypty nagrywania to wytrzymują.

Przyczyna: **mostek Wi-Fi D-Link**, a nie HL2. Pomiar pingami co sekundę 26.12: o 11:33:33
zniknęły w tej samej sekundzie mostek, NAS i HL2 (oba za nim), wróciły po 67–76 s; router
i malina bez jednej straty. Rezerwacja adresu HL2 w routerze nic nie zmieniła. Nieustalone,
dlaczego mostek robi to co 12 godzin (własna dzierżawa DHCP? zaplanowany restart?).

### Douczanie na osłabionych prawdziwych sygnałach (2026-12-26)

Gałąź `nn-rbn` (z `words` + etykiety RBN z `sdrplay-rbn`).

* **Dlaczego wcześniejsze douczanie nic nie dawało:** podpisane prawdziwe nadawania są silne
  (mediana 35 dB), więc klasyczny dekoder i tak je czyta. `train_cw.py --weak 0.6` osłabia
  je do 5–16 dB i dodaje szum o korelacji takiej jak w analizatorze; tekst zostaje pewny.
  `--max-same 40` ogranicza powtórki tego samego tekstu. Walidacja podaje CER także po
  osłabieniu do 12, 9 i 6 dB.
* **Błąd:** przy 64 kHz (wszystkie nagrania od 21.12) i 250 kHz FFT dawało prążki 62,5 Hz
  i 500 ramek/s, a sieć uczyła się na 375–390. Poprawione w `fft_size` (`analyzer.rs`).
  Klasyczny dekoder bez zmian w wyniku (234 stacje przed i po).
* `cudnn.benchmark` wyłączone: pierwsza epoka 10 razy szybsza.
* `dataset-real`: przyjmuje raporty z DOK (`TU 5NN P01`), nie „poprawia” znaku, który sam
  jest w bazie (OK2PWX / OK2PXX). Spokojne pasmo daje najwyżej kilkadziesiąt pewnych nadawań
  na godzinę, zawody tysiące.
* `model_szum1`: start z `model_rbn1`, dane syntetyczne + zawody 19.12 i 26.12, 16 epok, 85 min.
  CER na ostatnich 11 min nagrania (te same stacje co w nauce, więc wynik zawyżony),
  przy 12 / 9 / 6 dB: 0,070 / 0,115 / 0,213; `model_rbn1` 0,222 / 0,367 / 0,574.

Egzaminy po 24 minuty, stacje poprawne / nieznane w RBN. „DARC”: koniec zawodów 26.12 poza nauką
(311 stacji słyszanych przez RBN w okolicy, w tabeli tylko one); „+15 dB”: to samo z dodanym szumem; „zwykły”:
40 m 26.12 o 18:00, cały dzień poza nauką (wszystkie stacje potwierdzone przez RBN).

| dekoder | DARC | DARC +15 dB | zwykły |
|---|---|---|---|
| bayes | 234 / 5 | 159 / 3 | 20 / 2 |
| + `model_rbn1`, sam | 247 / 8 | 170 / 7 | 22 / 4 |
| **+ `model_szum1`, z potwierdzaniem (normalny tryb)** | 246 / 7 | 175 / 6 | 21 / 2 |
| **+ `model_szum1`, sam** | **255 / 8** | **185 / 6** | 22 / 3 |
| + `model_szum2`, sam | 251 / 8 | 181 / 6 | 22 / 6 |

„Sam” to `SKIMMER_NN_ALONE=1`. **Wybrany `model_szum1`.** `model_szum2` (jeszcze 60 000 nowych
sztucznych przykładów i 2351 nadawań ze zwykłego ruchu, 10 epok) ma niższy CER (przy 6 dB 0,137 zamiast 0,213),
ale nie więcej spotów: dalsze uczenie na tych danych nic już nie daje. Na zwykłym ruchu próba
jest za mała, żeby sieci rozróżnić.

Większość brakujących stacji bayes też odczytał (78 znaków), głównie jako wołających kogoś
innego; na ich własnej częstotliwości była u nas silniejsza stacja. Koszt: z siecią
ok. 4 rdzenie laptopa na 54 kHz pasma w zawodach.

**Na żywo od 2026-12-27, 6:23, na HL2 w Siedlcach** (potacat, normalny tryb z potwierdzaniem):
`~/skimmer/skimmer-siec` z `~/skimmer/model_szum1.cwnn`, włączane drop-inem `00-siec.conf`.
`~/skimmer/siec.sh off` wraca do starego programu, `on` włącza. Nagrania, latarnie i TTC używają
starych programów. Potacat (4 rdzenie, bez AVX2) nadąża w zwykłym ruchu (2 min nagrania w 34 s),
w zawodach nie: wtedy sieć pomija część kroków (`SHED_JOBS` w `neural.rs`, komunikat „The neural
decoder is behind”), a klasyczny dekoder nie traci próbek. W teście na zawodach pominięta była
połowa kroków, a opóźnienie nie narastało.

### Miejsce wśród skimmerów RBN (te same egzaminy, 2026-12-27)

Pobliskie skimmery RBN i my, ta sama reguła dla wszystkich (stacja zgłoszona gdziekolwiek w paśmie;
odniesienie: co najmniej 2 pobliskie skimmery, bez ocenianego). Nasze wyniki z pliku, bez pomijania kroków.

| | DARC, 54 odbiorniki, 329 stacji | zwykły ruch, 49 odbiorników, 65 stacji |
|---|---|---|
| Bayes | 72%, miejsce 9 | 23%, miejsce 17 |
| Bayes + `model_szum1` | 76%, miejsce 7 | 25%, miejsce 15 |
| `model_szum1` sam | 79%, miejsce 5 | 26%, miejsce 11 |
| mediana RBN | 63% | 22% |
| najlepsze | S53A 85%, OK2PMU 83%, S50ARX 82% | OK2PMU 48%, S53A 44%, DK3WW 42% |

Doliczenie spotów RBN z 10 minut przed oknem (powtórki są wysyłane rzadko) daje w DARC miejsca 24 / 12 / 9
i medianę 65%. Uwaga: ±0,5 kHz od mediany tylko dla skimmerów RBN zaniża ich wyniki i daje fałszywe 1. miejsce.

### Kierunki anteny w Siedlcach na 40 m (2026-12-27)

Punkt odniesienia przed porównaniem z GP na RSP1B. FD4 ok. 20 m (pół fali), odwrócone V, północ–południe,
9 nagrań 24–27.12, siła tych samych stacji u nas i w pobliskich skimmerach RBN (dopasowany poziom każdego
odbiornika), stacje do 2500 km, dB:

| | N | E | S | SW | W | NW |
|---|---|---|---|---|---|---|
| my | +2,6 | +3,7 | +1,3 | +0,1 | -1,2 | +0,9 |
| SP5GQ | +6,8 | +5,7 | -0,8 | -1,6 | -0,3 | +1,1 |
| SQ5J | +5,6 | +0,9 | -1,0 | -1,1 | +0,4 | +3,4 |

Wartości mówią o położeniu (większość odbiorników jest na zachód od nas), więc liczy się różnica do sąsiadów
z Warszawy: wyraźnej dziury nie ma, na północ prawdopodobnie 3–4 dB słabiej (tylko ok. 20 stacji), na południe
ok. 2 dB lepiej. NE i SE: za mało stacji. Skrypt i dane na laptopie: `~/skimmer-nagrania/kierunki/kier.py`.

### Próba na sucho przed wysyłaniem do RBN (od 2026-12-27)

`tools/rbn_dryrun.py log` zapisuje równolegle spoty z portu telnet skimmera w Siedlcach i cały strumień RBN
(niczego nie wysyła), `report` liczy znaki niepotwierdzone przez RBN w ciągu 15 minut i pokrycie, dla
wszystkich spotów i dla samych CQ, oraz to samo dla pobliskich skimmerów RBN. Działa na laptopie
w Warszawie jako usługa użytkownika `rbn-proba` do 2027-01-02, dane w `~/skimmer-nagrania/rbn-proba/`:

    python3 tools/rbn_dryrun.py report ~/skimmer-nagrania/rbn-proba

TTC 29.12 idzie z wyłączonym telnetem, więc jego `spots_live.txt` trzeba dołączyć osobno.
Cel: niepotwierdzonych poniżej 1%.

Sprawdzenie na spotach na żywo z DARC 26.12 (stary program, bez sieci, 9:00–11:00 UTC, tylko 40 m;
wcześniejsza wersja tej tabeli liczyła też 80 m, stąd było 52% i 45%):

| | znaki | niepotwierdzone | pokrycie | miejsce wśród 57 |
|---|---|---|---|---|
| wszystkie spoty | 353 | 15 (4,2%) | 71% | 10 |
| tylko CQ | 301 | 3 (1,0%) | 61% | 31 |
| mediana pobliskich skimmerów RBN | | 0,8% | 64% | |
| najlepszy z nich | | | 83% | 1 |

To samo nagranie policzone od nowa z pliku na laptopie (27.12, 9:00–11:00 UTC, te same reguły):

| wszystkie spoty / tylko CQ | znaki | niepotwierdzone | pokrycie | miejsce wśród 57 |
|---|---|---|---|---|
| Bayes | 353 / 304 | 4,8% / 1,3% | 71% / 63% | 10 / 31 |
| Bayes + `model_szum1` | 362 / 311 | 5,2% / 1,3% | 72% / 65% | 9 / 29 |

`model_szum1` uczył się na pierwszych ok. 100 min tego nagrania. Na końcówce, której nie widział
(10:35–10:57): 218 znaków zamiast 198 (+10%), spotów 1119 zamiast 995. W ciągu dwóch godzin
ta różnica prawie znika. Prawdopodobnie Bayes i tak trafia na większość tych stacji później,
więc sieć daje głównie szybsze spoty, nie nowe stacje (nie sprawdzone). Laptop pominął ok. 16% okien sieci (8 wątków).

Spoty `DE` (stacje bez CQ/TEST) dają prawie wszystkie niepotwierdzone znaki.

### Sieć liczona na innym komputerze (`nn-server`, `--nn-remote`, 2026-12-27)

Potacat to maszyna wirtualna na Pentium Silver J5005: 4 rdzenie, bez AVX2 (typ procesora `host`
w Proxmoxie nic nie zmienił). `skimmer nn-server --model M` liczy okna sieci dla skimmera
uruchomionego z tym samym modelem i `--nn-remote HOST:PORT` (`src/nnremote.rs`). Lokalne wątki
i połączenie biorą zadania z jednej kolejki; gdy serwer nie odpowiada przez 3 s albo zniknie,
zadania wracają do kolejki, a połączenie jest ponawiane co 5 s. Bez hasła i szyfrowania, więc
tylko przez tunel SSH, zestawiany z komputera z serwerem:

    skimmer nn-server --model model_szum1.cwnn
    ssh -N -R 127.0.0.1:7390:127.0.0.1:7390 tom@potacat
    skimmer decode --model model_szum1.cwnn --nn-remote 127.0.0.1:7390   # na potacat

2 minuty zawodów DARC w czasie rzeczywistym na potacat, serwer na laptopie w Warszawie:

| | kroki sieci policzone | pominięte | znaki |
|---|---|---|---|
| bez sieci | – | – | 83 |
| sam potacat | 2016 | 1781 | 86 |
| z laptopem | 3757 (2913 na laptopie) | 40 | 90 |
| z laptopem, serwer wyłączony na 30 s | 3275 (2178 na laptopie) | 522 | 88 |

Łącze: ok. 3,7 Mbit/s w stronę serwera. Na żywo jeszcze nie włączone (najpierw TTC 29.12).

**Dalej:** (1) stacje wołające TEST, odczytane przez bayesa, a niezaspotowane (DK9IW, F/DK9HE, YU0X);
(2) wpuszczanie znaków z samej sieci przy wysokiej pewności; (3) uczenie na następnych zawodach.

## Słowa dla innych programów (2026-12-25)

`--words-port` (na żywo) i `skimmer words` (z nagrania) podają każde odczytane
słowo z czasem, częstotliwością i pewnością. Korzysta z tego ContestCompanion:
program do zawodów, od 2026-12-25 w osobnym repozytorium. Stara gałąź `contest`
to jego początek, już nierozwijana. Do poprawy po stronie skimmera: ostatnie
słowo nadania przychodzi z medianą 1,5 s po jego końcu, a pewność z dekodera
Bayesa jest wysoka także dla szumu z samych kropek.

`--audio-port` (`listen.rs`): do 16 programów naraz słucha pojedynczych stacji, każdy
innej. Klient wysyła częstotliwość, dostaje próbki I/Q wokół niej (8 kHz).
Zwyczajowo to port słów + 1.

Poprawka tego samego dnia: koniec słowa rozpoznaje się po tym, że Bayes nic nie
dopisał przez 16 kropek. Wcześniej ciszę mierzył klasyczny dekoder, który słabszych
stacji nie słyszy, i słowa były rozcinane. Na 2 × 4 min zawodów: dobrych odczytów
wymiany 119 zamiast 110, stacji 111 zamiast 98, opóźnienie bez zmian.

`--bands` z `--record` zapisuje osobny plik na pasmo. Tak nagra się TTC
2026-12-29 (80 i 40 m naraz, `ttc.timer` w Siedlcach, wynik w `rec/`).

Próba `--audio-port` na żywym HL2 (2026-12-25, 40 m, dwaj słuchacze naraz na dwóch
komputerach): dźwięk po przestrojeniu po 18–99 ms (mediana 22 i 48), odstępy
między blokami wahają się zwykle do 90 ms, dwa razy ok. 175 ms, więc zapas
0,12 s w ContestCompanion może czasem nie wystarczyć. Obciążenie bez zmian (DSP 10%).

## Nadawanie przez HL2 (`transmit.rs`, `--tx-port`, `--tx-drive`)

Od 2026-12-25, **na prawdziwym HL2 jeszcze nieuruchomione**. Decyzja użytkownika: najpierw
wspólnie sprawdzamy cały tor antenowy i stroimy, co trzeba. Do tego czasu nie dawać
`--tx-drive` nigdzie. Samo `--tx-port` to próba na sucho: MOX nigdy nie jest ustawiany.

* ContestCompanion wysyła `send HZ WPM TEKST`, skimmer kluczuje nośną (obwiednia 5 ms,
  próbki 48 kHz w pakietach, które i tak idą do radia). Filtry N2ADR przełączają się 30 ms
  przed MOX, a drive i PA są niezerowe tylko z MOX.
* Zabezpieczenia: port tylko lokalny, pasma odbierane i amatorskie, bez latarni, najwyżej
  25 s, stop przy rozłączeniu klienta, końcu programu, SWR > 3 (dwa razy po 0,1 s),
  > 50 °C i przerwie w danych > 80 ms.
* Rejestry porównane z Quiskiem 4.2.51 i biblioteką radio-utils-protocol (0x09 drive i PA, 0x0e LNA
  w czasie nadawania −12 dB, 0x17 bufor 20 ms, telemetria mocy i temperatury). Tabela
  mocy z Quiska, dla płytki filtrów E3.
* Sprawdzone na sztucznym HL2 (UDP): z obwiedni odczytany nadany tekst, bez MOX
  żadnych próbek, po Ctrl-C ostatnie ramki bez MOX, bez nadawania pakiety identyczne jak dotąd.
* **Do sprawdzenia, po kolei:** (1) próba na sucho na prawdziwym HL2, czy odbiór i dekodowanie
  bez zmian; (2) sztuczne obciążenie, `--tx-drive 1`: moc miernikiem i z telemetrii, czystość
  tonu, tempo, stop; (3) na obciążeniu `kill -9` skimmera w czasie nadawania: po jakim
  czasie radio samo wyłączy nadajnik (układ watchdog w HL2, czas nieznany); (4) antena: SWR na każdym
  paśmie; (5) ile traci odbiór na innych pasmach, gdy nadajemy, i czy skimmer nie spotuje
  własnych nadań.

## Etykiety z RBN dla `dataset-real` (2026-12-25)

`--rbn LOG` (z `tools/rbn_log.py`, nagrany w tym samym czasie): znaki podane
przez co najmniej 2 odbiorniki RBN, do 0,3 kHz i 300 s od nadania, poprawiają
błędne odczyty (do dwóch znaków różnicy), a nadania z nimi są brane przy każdej
pewności. `SKIMMER_NN_ALONE=1` podaje znaki z sieci bez potwierdzenia
w tekście z dekodera: tylko do prób.

## Zadania na przyszłość

0. **Pokrycie:** wołający na częstotliwości prowadzącego (dekodowani, ale
   bez kontekstu CQ nie zgłaszani; RBN ich zgłasza).
1. **Douczenie sieci:** wolne tempo, dane bliższe prawdziwemu pasmu; plan
   w `train/DOUCZENIE.md`. (Błędne spoty z sieci: rozwiązane potwierdzaniem
   przez klasyczny dekoder, zob. wyżej.)
2. **Wybór i publikacja modelu.** Najlepszy model dołączyć do release
   i opisać w README, który plik `.cwnn` pobrać.
3. **Release v0.1.0 na GitHub** z zipem dla Windows (wymaga `gh` albo ręcznie
   przez stronę). Tag na commicie z poprawką dla Windows lub nowszym.
4. **Słabe sygnały (< 5 dB).** Sieć prawie nic nie czyta. Pomysły: więcej
   danych z niskim SNR (`skimmer dataset` z większym `--count`), trening
   z naciskiem na 0–10 dB. Większy model sam nie pomógł.
5. **Lżejszy model RC:** douczyć mały model (`model_chunk`, 96 kanałów)
   z `--join` jako tańszą obliczeniowo wersję `RC_` (ok. 2× mniej CPU niż duży);
   na GTX 1070 ok. 1 h. Odłożone na po teście w terenie.
6. **Opóźnienie sieci:** dekodowanie krokami po ~4 s, tekst pojawia się
   kilka sekund później niż z klasycznego dekodera.
   Sprawdzić też na żywo z HL2, czy pula wątków nadąża (na pliku 0,5 czasu
   rzeczywistego).
7. **Windows:** sprawdzić `--source rtlsdr` i `--source hackrf` z prawdziwym
   sprzętem. Audio z radia (WASAPI) i CAT (port COM) odłożone.
8. **SDRplay RSP1:** nadal nie odbiera sygnałów na testowanym klonie (zob. README).

## Uwagi praktyczne

* GTX 1070 (Pascal): PyTorch tylko z indeksu `cu126` (nowsze buildy nie
  obsługują sm_61): `pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126`.
  Trening z `--no-amp` (fp16 na tej karcie jest wolniejsze) i
  `--batch-frames 600000` (500000 dla `--channels 128`); domyślne 1,5M nie
  mieści się w 8 GB.
* Czas na GTX 1070: mały model 60 epok z `--chunk-words` ok. 70 min, duży
  ok. 100 min.
* `skimmer bench` na Windows: 100 przebiegów (1200 stacji) to kilka minut.
