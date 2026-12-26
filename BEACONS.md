# Monitor propagacji na radiolatarniach NCDXF

Projekt zaproponowany przez Claude'a i wybrany 2026-12-23. Przed pracą
przeczytaj ten plik, a po pracy zaktualizuj „Stan” i „Następne kroki”.

## Pomysł

18 radiolatarni NCDXF/IARU nadaje na 14100, 18110, 21150, 24930 i 28200 kHz,
każda w swoim 10-sekundowym oknie, w cyklu 3-minutowym: znak (22 WPM) i kreska
1 s z mocą 100 W, potem kreski 10 W, 1 W i 0,1 W. Z zegara wiadomo, kto nadaje,
więc nic nie trzeba dekodować: mierzymy moc w wąskim paśmie. Daje to mapę
otwarć pasm i uczciwe porównanie anten.

## Plan

1. Próba na nagraniach (`tools/beacons.py`): **w toku**.
2. Na żywo w skimmerze: drugi odbiornik HL2 zmienia pasmo co 3 minuty (komplet
   co 15 minut), pierwszy dalej dekoduje CW. Musi to być w skimmerze, bo HL2
   obsługuje jeden program naraz. Sprawdzić, czy wspólny filtr dolnoprzepustowy
   ustawiony na 28 MHz nie pogarsza odbioru na 40 m.
3. Mapa świata w panelu WWW: kolor to SNR, do tego historia dobowa pasm.
4. Porównanie anten: HL2 i RSP1B (FD4) mierzą tę samą latarnię jednocześnie.

## Pliki

| Plik | Do czego |
|---|---|
| `tools/beacons.py` | analiza nagrań z `--record` (potrzebny numpy); opis w `--help` |
| `tools/beacons_record.sh` | nagrywa pięć częstotliwości po 370 s i przywraca usługę skimmera |
| `tools/beacons_analyse.sh` | analizuje najnowsze nagranie, zapisuje `wynik.txt` i `wynik.csv` |

Na komputerze przy HL2 skrypty nazywają się `~/skimmer/latarnie.sh`
i `~/skimmer/latarnie-analiza.sh`, a wyniki są w `~/skimmer/latarnie/<data_godzina UTC>/`.

## Stan (2026-12-26)

* Sztuczne latarnie dodane do prawdziwego szumu z 12 m: od -16 dB (w 500 Hz)
  wykryte wszystkie, przy -18 dB 4 z 6, od -20 dB żadna.
* Fałszywe alarmy na tym szumie: 0 na 5744 próby (próg 32; przy progu 26 było 38).
* Obcy sygnał na częstotliwości jest odrzucany jako „QRM”, jeśli nie milknie
  w przerwach znaku albo nie słabnie po pierwszej kresce. Na zatłoczonych
  wycinkach 40 i 20 m fałszywie przeszło 16 z 426 okien, więc pojedyncze
  wykrycie to jeszcze nie dowód: sprawdź, czy zgadzają się kolumny Hz i late.
* **Pierwszy odbiór prawdziwych latarni:** 2026-12-24, 08:15–08:46 UTC, HL2 na
  starej antenie, KO12DD, po dwa cykle na pasmo. SNR to lepszy z dwóch cykli:

  | kHz | Latarnia | Odebrana | SNR (100 W, 500 Hz) | Najsłabsza kreska | Odchyłka |
  |---|---|---|---|---|---|
  | 14100 | 4X6TU | 2/2 | -11 dB | 100 W | -7 Hz |
  | 14100 | CS3B | 2/2 | -8 dB | 100 W | +1 Hz |
  | 18110 | 4X6TU | 1/2 | -3 dB | 10 W | -9 Hz |
  | 21150 | 4X6TU | 2/2 | +7 dB | 1 W | -10,5 Hz |
  | 24930, 28200 | żadna | | | | |

  Początek zgadza się z zegarem do 0,02 s, a odchyłka 4X6TU rośnie
  z częstotliwością. Kontrola: 1 fałszywy alarm na 2768 prób.
* **Drugie nagranie: 2026-12-25, ta sama godzina, antena FD4** (odwrócone V):

  | kHz | Latarnia | Odebrana | SNR (100 W, 500 Hz) | dzień wcześniej, stara antena |
  |---|---|---|---|---|
  | 14100 | 4X6TU | 2/2 | +5 dB | -11 dB |
  | 14100 | CS3B | 2/2 | -1 dB | -8 dB |
  | 14100 | 4S7B | 2/2 | -16 dB | brak |
  | 14100 | RR9O | 1/2 | -23 dB | brak |
  | 18110 | 4X6TU | 2/2 | +6 dB | -3 dB |
  | 18110 | 4S7B | 1/2 | -12 dB | brak |
  | 21150 | 4X6TU | 2/2 | +14 dB | +7 dB |
  | 21150 | 4S7B | 2/2 | -11 dB | brak |

  To dwa różne dni, więc różnicy nie można przypisać samej antenie.
* **Pasmo 24930 z 2026-12-25 jest niewiarygodne:** „wykryte” zostały też latarnie
  zgłoszone jako wyłączone, wszystkie ledwo nad progiem (32–52), a kontrola dała
  12 fałszywych alarmów na 416 prób (dzień wcześniej 0 na 576). Tak samo
  wątpliwe są 4U1UN i JA2IGY na 18110. Pewne są wyniki od ok. 70 w górę.
* **Trzecie nagranie: 2026-12-26, ta sama godzina i antena FD4:**

  | kHz | Latarnia | Odebrana | SNR (100 W, 500 Hz) | Najsłabsza kreska | 25.12 |
  |---|---|---|---|---|---|
  | 14100 | 4X6TU | 2/2 | +2 dB | 1 W | +5 dB |
  | 14100 | CS3B | 2/2 | -12 dB | 100 W | -1 dB |
  | 14100 | 4S7B | 2/2 | -16 dB | 100 W | -16 dB |
  | 14100 | OH2B | 2/2 | -16 dB | 100 W | brak |
  | 18110 | 4X6TU | 2/2 | -4 dB | 1 W | +6 dB |
  | 18110 | 4S7B | 2/2 | -11 dB | 100 W | -12 dB |
  | 21150 | 4X6TU | 2/2 | +18 dB | 0,1 W | +14 dB |
  | 21150 | 4S7B | 2/2 | -9 dB | 10 W | -11 dB |
  | 24930 | 4X6TU | 2/2 | +11 dB | 1 W | niewiarygodne |
  | 28200 | żadna | | | | |

  OH2B ma wynik tylko 51, ale oba cykle i czas zgodny do 0,01 s. Niepewne,
  po jednym cyklu: VK6RBP na 18110 (56, czas zgodny do 0,02 s), JA2IGY na 18110,
  ZL6B i RR9O na 14100, OH2B na 21150.
* Sam wynik powyżej 70 nie wystarcza: 26.12 na 18110 wyłączona 4U1UN dostała 189,
  ale z czasem 0,34 s obok, w jednym cyklu, przy -26 dB. Kontrola na 18110 dała
  31 fałszywych alarmów na 448 prób. Lepsze kryterium: oba cykle, `late` do ok. 0,15 s
  i ta sama odchyłka Hz.
* Przerwy wyszły różne: znak–kreska 0,15–0,55 s, między kreskami 0,05–0,45 s
  (7 odbiorów), więc w `beacons.py` zostają założone. Do kalibracji trzeba
  więcej mocnych odbiorów (jak 4X6TU na 21150).
* Nagrania 12 m ze środkiem 24905 kHz obejmują 24930. 2026-12-23 o 10 UTC
  nie było tam żadnej latarni.

## Następne kroki

1. ~~Jednorazowe nagranie na starej antenie, 2026-12-24 o 9:15 czasu
   polskiego~~: zrobione, wyniki w „Stan”, pliki w `latarnie/2026-12-24_0815/`.
2. Poprawić przerwy w `beacons.py`, gdy będzie więcej mocnych odbiorów.
3. Nagranie na nowej antenie o tej samej godzinie: pierwsze zrobione 2026-12-25.
   Drugie 2026-12-26. Kolejne 27–29.12 o 9:15 (`latarnie.timer`), bo propagacja zmienia się
   z dnia na dzień.
   W `beacons.py` wymagać zgodności dwóch cykli (czas i Hz), a próg podnosić,
   gdy kontrola daje dużo fałszywych alarmów.
4. Usunąć `latarnie.timer` i zacząć krok 2 planu.

## Pułapki

* Przy wstrzykiwaniu sygnału do nagrania cs16 dodać dither ±0,5 LSB przed
  zaokrągleniem, inaczej słabe sygnały znikają.
* Status latarni (które są wyłączone): <https://www.ncdxf.org/beacon/IBPStatus.csv>.
