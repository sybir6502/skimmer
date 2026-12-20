# Douczenie sieci: co zrobić na komputerze z GPU

Zadania zebrane po teście w terenie (HL2 + RBN, 2026-12-19). Najpierw
przeczytaj „Czy to w ogóle potrzebne”, potem rób po kolei.

## Czy to w ogóle potrzebne

Model `RC_model_join_big.cwnn` uczono na SNR -6..20 dB (dB w 50 Hz). Na
prawdziwym paśmie (HL2, GP, 40 m, zawody) większość stacji ma 25–60 dB i na
nich sieć się sypała:

| `skimmer bench`, 25–45 dB | zgłoszone | CER |
|---|---|---|
| klasyczny | 89,2% | 9,9% |
| sieć, bez ograniczenia | 9,2% | 59,6% |
| sieć, wejście ograniczone do 18 dB | 84,2% | 6,2% |

Obejście jest w programie (`NN_MAX_LEVEL_DB` w `src/analyzer.rs`). Kanał
głośniejszy niż 18 dB nad szumem jest ściszany do 18 dB, zanim trafi do sieci.
Na prawdziwym nagraniu to wystarczyło (wynik niżej), więc douczanie na silne
sygnały nie jest pilne. Zostają wolne stacje (punkt 2) i błędy z listy
pod tabelą.

Wynik na prawdziwym nagraniu (6 min zawodów, porównanie z RBN):

| | precyzja | czułość |
|---|---|---|
| klasyczny | 87% | 62% |
| sieć bez ograniczenia | 73% | 15% |
| sieć z ograniczeniem 18 dB | 77% | 57% |

Ograniczenie wystarcza, żeby sieć w ogóle działała na silnych sygnałach (15%
→ 57%). Sieć znalazła 6 stacji, których klasyczny nie znalazł, a klasyczny
9, których nie znalazła sieć. Błędne znaki sieci to głównie:

* **zgubiony znak w środku znaku wywoławczego:** U1VM (US1VM), YO4N
  (YO4NF), R9C (RT9C), R9I (RM9I), H7T (HG7T). Pełny tekst kanału US1VM
  (18 dB, 32 WPM): `TEST US1M TEST US1M ... TEST U1VM CQ US1V`, czyli
  znak gubiony w różnych miejscach, a klasyczny czyta tam US1VM.
  Sprawdzone i wykluczone:
  * granice okien dekodowania (4 s + 1,5 s kontekstu): z oknem 4× dłuższym
    te same błędy; pole widzenia sieci ok. ±520 ramek mieści się
    w kontekście 576;
  * ograniczenie poziomu: ten sygnał ma ok. 18 dB, więc prawie nie działa;
  * waga kluczowania: prawdziwe stacje mają znaki dłuższe od wzorcowych
    tylko o ok. 0,06–0,09 kropki (pomiar z `SKIMMER_TRACE` wobec
    `skimmer gen`), za mało, żeby to tłumaczyć.

  Najpewniej to zwykły błąd sieci (CER ok. 8% przy 10–20 dB w `bench`), który
  na prawdziwym sygnale ujawnia się częściej. Pomogą dane bliższe prawdziwym
  (szum pasma, sąsiedzi, kształt kluczowania) i głosowanie z dekoderem
  klasycznym w programie.
* **sklejone z CQ:** UP0LCQ, H7TCQ. W danych z `--join` przerwa wynosi
  0,5–3 s; w zawodach „TEST UP0L CQ” leci bez długiej przerwy.

Sieć działa też tylko 0,39× czasu rzeczywistego na 60 kHz pasma. To sprawa
programu (pomijanie kanałów z samym szumem, wątki), nie treningu.

## 1. Szerszy zakres SNR (jeśli ograniczenie nie wystarczy)

Dane z SNR do ok. 50 dB:

```
skimmer dataset --out dane_snr50 --count 30000 --snr-min -6 --snr-max 50 --seed 2
```

**Uwaga, zgodność wejścia.** `skimmer dataset` zapisuje cechy przez
`nn_input` (bez ograniczenia), a dekodowanie używa `nn_input_capped`
(ograniczenie 18 dB). Przed generowaniem danych trzeba zdecydować:

* model uczony do 50 dB → w programie podnieść `NN_MAX_LEVEL_DB` do ok. 50
  (albo usunąć ograniczenie);
* albo zostawić ograniczenie i użyć go także w `dataset.rs` (tap), wtedy
  dane powyżej 18 dB nic nowego nie wniosą.

Douczanie od obecnego modelu:

```
python train/train_cw.py --data dane dane_snr50 --out RC_model_snr50_big.cwnn ^
  --init RC_model_join_big.checkpoint --channels 128 ^
  --dilations 1,2,4,8,16,32,1,2,4,8,16,32 --chunk-words 3 --join --no-amp --epochs 20
```

(`RC_model_join_big`: 128 kanałów, rozszerzenia jak wyżej, zapisane w
nagłówku pliku .cwnn; `--dilations` i `--channels` muszą
się zgadzać z `--init`).

## 2. Wolne tempo (8–12 WPM)

Generator domyślnie daje 12–45 WPM. Na nagraniu z zawodów źle szły stacje
wolne (ręczny klucz, 8–14 WPM). Dla dekodera klasycznego jest już poprawka,
sieć takich przykładów nie widziała.

```
skimmer dataset --out dane_wolne --count 8000 --wpm-min 8 --wpm-max 16 --seed 3
```

Dodać do `--data` w tym samym treningu co punkt 1 (jeden trening na oba).

## 3. Sprawdzenie po treningu

Na komputerze testowym (tam są nagrania):

```
skimmer bench --seed 7 --runs 100 --model NOWY.cwnn
cd ~/skimmer-nagrania/test6
skimmer decode --no-config --source file --file iq.cs16 --freq 7028 --span 60 \
  --telnet-port 0 --scp ../MASTER.SCP --model NOWY.cwnn > spots_nowy.txt
python3 -I tools/rbn_eval.py --rbn ../2026-12-19_40m/rbn.txt --spots spots_nowy.txt \
  --meta iq.cs16.meta --band 7001.1-7054.9
```

Porównać z tabelą wyżej. Obiecujący model dostaje prefiks `RC_` i idzie przez
Google Drive (zob. STATUS.md, „Modele: nazwy i obieg”).

## 4. Dane z prawdziwych nagrań

`skimmer dataset-real` tnie nagranie (`--record`) na nadawania i podpisuje
je tekstem dekodera bayesowskiego. Zostają tylko pewne: każdy znak z
pewnością co najmniej `--min-conf`, SNR co najmniej `--min-snr`, każde słowo
ze słownika, liczba albo znak z MASTER.SCP, i co najmniej jeden znak z bazy.
Kluczowanie jest nieznane (`keys.u8` = 255), więc `train_cw.py` liczy dla
nich tylko stratę tekstu.

```
skimmer dataset-real --file iq.cs16 --out dane_real --scp MASTER.SCP
python train/train_cw.py --data dane dane_real dane_real dane_real ^
  --init RC_model_join_big.checkpoint --channels 128 ^
  --dilations 1,2,4,8,16,32,1,2,4,8,16,32 --chunk-words 3 --join --no-amp ^
  --epochs 4 --lr 5e-4 --val-after <unix> --out model_real.cwnn
```

`--val-after`: nadawania od tej chwili (czas UNIX) idą do walidacji, a po
każdej epoce wypisuje się osobno CER na prawdziwych nagraniach.
`--eval-only` liczy tylko CER modelu z `--init`.

## Później (nie teraz)

* Bardziej realistyczny generator: QRM sąsiadów na kilkadziesiąt Hz,
  pile-upy, sklejone słowa (`5NNTU`, `CQTEST`), szum impulsowy. Wtedy nowe
  dane od zera.
