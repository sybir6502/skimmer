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

## Stan (2026-12-23)

* Sztuczne latarnie dodane do prawdziwego szumu z 12 m: od -16 dB (w 500 Hz)
  wykryte wszystkie, przy -18 dB 4 z 6, od -20 dB żadna.
* Fałszywe alarmy na tym szumie: 0 na 5744 próby (próg 32; przy progu 26 było 38).
* Obcy sygnał na częstotliwości jest odrzucany jako „QRM”, jeśli nie milknie
  w przerwach znaku albo nie słabnie po pierwszej kresce. Na zatłoczonych
  wycinkach 40 i 20 m fałszywie przeszło 16 z 426 okien, więc pojedyncze
  wykrycie to jeszcze nie dowód: sprawdź, czy zgadzają się kolumny Hz i late.
* **Nie potwierdzone na prawdziwej latarni.** Przerwy między znakiem a kreskami
  są założone z zapasem; pierwszy pewny odbiór pokaże, jakie są naprawdę.
* Nagrania 12 m ze środkiem 24905 kHz obejmują 24930. 2026-12-23 o 10 UTC
  nie było tam żadnej latarni.

## Następne kroki

1. Jednorazowe nagranie na starej antenie: 2026-12-24 o 9:15 czasu polskiego
   (`latarnie.timer`), analiza zaraz po nim. Przejrzeć `wynik.txt`.
2. Poprawić przerwy w `beacons.py` według prawdziwych odbiorów.
3. Powtórzyć nagranie na nowej antenie o tej samej godzinie, najlepiej przez
   kilka dni, bo propagacja zmienia się z dnia na dzień.
4. Usunąć `latarnie.timer` i zacząć krok 2 planu.

## Pułapki

* Przy wstrzykiwaniu sygnału do nagrania cs16 dodać dither ±0,5 LSB przed
  zaokrągleniem, inaczej słabe sygnały znikają.
* Status latarni (które są wyłączone): <https://www.ncdxf.org/beacon/IBPStatus.csv>.
