# skimmer — wielokanałowy dekoder CW dla SDR (Linux)

[English](README.md)

Dekoduje jednocześnie wszystkie sygnały telegraficzne w wybranym wycinku pasma
(25–200 kHz). Wyświetla waterfall ze znakami wywoławczymi oraz listę kanałów
z odbieranym tekstem. Wykryte stacje publikuje jako spoty we wbudowanym węźle
DX cluster.

> **Obsługiwany sprzęt:** na razie w pełni obsługiwany i przetestowany jest
> tylko **HackRF One**. Obsługa **SDRplay RSP1** (i jego chińskich klonów) jest
> eksperymentalna i **wymaga poprawy**: na testowanym dotąd klonie („MSI.SDR”,
> płytka „SDR Ver. 0.0.1.4”) nie udało się jeszcze odebrać sygnałów; zob.
> [SDRplay RSP1](#sdrplay-rsp1-i-klony). Obsługiwane są też odbiorniki
> **RTL-SDR** (testowane na zwykłym RTL2832U + R820T: odbiór UKF i cały tor
> dekodowania działają, KF wymaga próbkowania bezpośredniego lub konwertera);
> zob. [RTL-SDR](#rtl-sdr). Można też użyć **radia (transceivera)** przez jego
> audio USB, z odczytem częstotliwości i trybu przez CAT (testowane z Yaesu
> FTX-1); zob. [Audio z radia](#audio-z-radia). **Hermes Lite 2** działa przez
> Ethernet (testowane z gateware 73.2, tylko odbiór); zob.
> [Hermes Lite 2](#hermes-lite-2). Trwają prace nad obsługą kolejnych
> urządzeń SDR. Do tego czasu inne odbiorniki, które potrafią wysyłać próbki
> IQ na stdout, mogą działać przez `--source stdin` (zob.
> [Inne źródła](#inne-źródła)), ale nie były testowane.
>
> **Windows:** wersja dla Windows działa tylko ze źródłami IQ (plik, stdin,
> HackRF, RTL-SDR); zob. [Windows](#windows).

## Wymagania

* Rust (cargo)
* dla HackRF: `sudo apt install hackrf` (program `hackrf_transfer` i reguły udev)
* dla SDRplay RSP1 / klonów: `sudo apt install miri-sdr` (zob. niżej)
* dla RTL-SDR: `sudo apt install rtl-sdr` (zob. niżej)
* dla audio USB z radia: `arecord` (pakiet `alsa-utils`, zwykle zainstalowany)

## Budowanie

```sh
cargo build --release
```

### Windows

Program buduje się i działa także na Windows 10/11 (x86_64), tym samym
poleceniem; gotowy `skimmer.exe` można też pobrać ze strony
[Releases](https://github.com/sybir6502/skimmer/releases). Plik, który nie
wymaga zainstalowanego runtime'u Visual C++, buduje się tak:

```powershell
$env:RUSTFLAGS = "-C target-feature=+crt-static"
cargo build --release
```

Na Windows działają tylko źródła IQ:

* `--source file` i `--source stdin` (zob. [Inne źródła](#inne-źródła)),
* `--source hackrf` i `--source rtlsdr`, jeśli `hackrf_transfer.exe` lub
  `rtl_sdr.exe` jest w `PATH` (jeszcze nietestowane na Windows).

Audio z radia (`--source audio`), CAT i SDRplay RSP1 wymagają narzędzi
linuksowych (`arecord`, `stty`, `miri_sdr`) i nie są dostępne. Generator
sygnału testowego, `skimmer bench`, `skimmer dataset`, DX cluster i dekoder
neuronowy działają tak samo jak na Linuksie. Szybki test bez odbiornika:

```powershell
skimmer gen --seconds 60 -o test.iq
skimmer --source file --file test.iq --input-center 7200 --freq 7020 --realtime --loop
```

## Uruchomienie

GUI z HackRF na 40 m (domyślnie 7020 kHz ±25 kHz):

```sh
target/release/skimmer
target/release/skimmer --freq 14030 --span 100 --lna 24 --vga 30
```

HackRF jest strojony 250 kHz powyżej środka pasma (`--lo-offset`), żeby pik DC
nie wypadał w dekodowanym zakresie. Odbiór HF wymaga anteny podłączonej
bezpośrednio do HackRF (zakres od 1 MHz). Pomaga filtr pasmowy lub
przedwzmacniacz. Wzmocnienia LNA/VGA ustawia się suwakami w oknie.

### SDRplay RSP1 i klony

> **Do poprawy.** Testowany chiński klon („MSI.SDR”, 12 bit, 10 kHz–2 GHz,
> płytka „SDR Ver. 0.0.1.4”) uruchamia się i przesyła próbki, ale odbiera
> tylko szum własny i zakłócenia, zarówno na KF, jak i na UKF. Nie wiadomo
> jeszcze, czy winny jest ten egzemplarz, czy sposób ustawiania tunera przez
> libmirisdr. Mile widziane raporty od użytkowników oryginalnego RSP1 lub
> innych klonów.

RSP1 (oraz chińskie klony zbudowane na tych samych układach Mirics MSi2500 +
MSi001, identyfikator USB `1df7:2500`) jest obsługiwany przez program
`miri_sdr` z libmirisdr-4. Jądro Linuksa ma własny sterownik tych układów
(`msi2500`/`msi001`), ale stroi on tylko 49–960 MHz, więc nie nadaje się do
KF. Do tego zajmuje urządzenie, dlatego trzeba go wyłączyć.

Jednorazowa konfiguracja:

```sh
# 1. sterownik w przestrzeni użytkownika i narzędzie miri_sdr
#    (wpisz dokładnie tak; biblioteka libmirisdr4 zainstaluje się sama)
sudo apt install miri-sdr

# 2. wyłączenie sterownika jądra, który zajmuje urządzenie
printf 'blacklist msi2500\nblacklist msi001\n' | sudo tee /etc/modprobe.d/blacklist-msi2500.conf
sudo modprobe -r msi2500 msi001
```

Potem odłącz odbiornik i podłącz go ponownie. Te moduły jądra nie obsługują
żadnych innych urządzeń; żeby je przywrócić, usuń plik
`/etc/modprobe.d/blacklist-msi2500.conf`.

Uruchomienie:

```sh
target/release/skimmer --source rsp1 --freq 7020
target/release/skimmer --source rsp1 --freq 14030 --rsp-gain 80
```

`--rsp-gain` to całkowite wzmocnienie w dB, 1–102 (domyślnie 60; brak
automatycznej regulacji); w GUI wybierz źródło
„RSP1” i ustaw wzmocnienie suwakiem. Odbiornik jest strojony 250 kHz powyżej
środka pasma, tak jak HackRF (`--lo-offset`).

### RTL-SDR

Odbiorniki z układem RTL2832U są obsługiwane przez program `rtl_sdr`.
Sterownik DVB-T w jądrze zajmuje urządzenie, dlatego trzeba go raz wyłączyć:

```sh
sudo apt install rtl-sdr
printf 'blacklist dvb_usb_rtl28xxu\n' | sudo tee /etc/modprobe.d/blacklist-rtl.conf
sudo modprobe -r dvb_usb_rtl28xxu
```

Potem odłącz odbiornik i podłącz go ponownie. Tuner R820T/R828D zaczyna się
od ok. 24 MHz, więc sposób odbioru KF zależy od modelu:

* **RTL-SDR Blog V4** – KF działa bezpośrednio (wbudowany konwerter obsługiwany
  przez sterownik; wymaga wersji librtlsdr ze wsparciem V4).
* **RTL-SDR Blog V3** – KF przez próbkowanie bezpośrednie na wejściu Q:
  `--rtl-direct 2` (w GUI: „Próbkowanie bezpośrednie” = Q).
* **zwykły tuner DVB-T** – próbkowanie bezpośrednie zwykle nie jest
  doprowadzone do gniazda antenowego, więc potrzebny jest konwerter (np. Ham It
  Up, 125 MHz: `--upconverter 125000`) albo pasma od 10 m w górę.

```sh
target/release/skimmer --source rtlsdr --freq 28030
target/release/skimmer --source rtlsdr --freq 7020 --rtl-direct 2
target/release/skimmer --source rtlsdr --freq 14030 --upconverter 125000 --rtl-gain 30
```

`--rtl-gain` to wzmocnienie w dB (0–50, domyślnie 40, 0 = automatyczne).
Odbiornik daje próbki 8-bitowe, więc ma mniejszą dynamikę niż HackRF; jeśli
silne sygnały tworzą fałszywe kanały, zmniejsz wzmocnienie.

### Hermes Lite 2

Hermes Lite 2 jest obsługiwane bezpośrednio przez sieć (openHPSDR protokół 1,
port UDP 1024); żaden dodatkowy program nie jest potrzebny. Domyślnie radio
jest wyszukiwane rozgłoszeniem w sieciach lokalnych; jeśli jest w innej
podsieci, podaj jego adres w `--hl2-addr`.

```sh
target/release/skimmer --source hl2 --freq 7020
target/release/skimmer --source hl2 --freq 14030 --span 200 --hl2-gain 10
target/release/skimmer --source hl2 --hl2-addr 192.168.1.21 --freq 3530
```

* `--hl2-gain` to wzmocnienie LNA w dB (od -12 do 48, domyślnie 20). Zmniejsz
  je, jeśli silne sygnały dają fałszywe kanały.
* Częstotliwość próbkowania jest dobierana do szerokości (96 kHz dla 50 kHz,
  192 kHz dla 60–100 kHz, 384 kHz dla 200 kHz); `--rate` z wartością 48000,
  96000, 192000 lub 384000 ją wymusza.
* Wyjścia open collector są ustawiane według pasma dla **płytki filtrów N2ADR**
  (filtr dolnoprzepustowy i górnoprzepustowy 3 MHz, te same bity co w Quisku);
  `--hl2-no-filters` je wyłącza.
* `--bands 7028,14035,18085,21035` (w `skimmer decode`) dekoduje do czterech
  pasm naraz, każde na osobnym odbiorniku; spoty ze wszystkich pasm idą na
  ten sam port telnetu, a SETT podaje wszystkie segmenty. Filtr N2ADR jest
  dobierany do najwyższego pasma (odbiorniki go dzielą), a `--record` jest
  pomijane. Radio wysyła wtedy ok. 40 Mbit/s przy 192 kHz albo 10 Mbit/s z
  `--rate 48000 --span 40`: za dużo dla większości VPN-ów, więc skimmer
  powinien działać przy radiu, a zdalnie wystarczy port telnetu. GUI nadal
  pokazuje jedno pasmo.
* Poza tym używany jest tylko odbiornik 1. Skimmer nigdy nie kluczuje radia:
  MOX jest wyłączony, a poziom wysterowania TX wynosi 0.
* Z radia może naraz odbierać tylko jeden program; jeśli jest zajęte, najpierw
  zamknij inny program (SparkSDR, Quisk, …).

### Audio z radia

Zamiast IQ skimmer może dekodować audio z radia podłączonego przez USB.
Dekodowane jest tylko pasmo przepustowe odbiornika (ok. 2,4 kHz), ale
wszystkie sygnały CW w nim są śledzone jednocześnie.

```sh
target/release/skimmer --source audio
```

Domyślnie używana jest pierwsza karta dźwiękowa USB (`--audio-device auto`),
a port CAT, protokół i prędkość są wykrywane automatycznie (`--cat auto`,
`--cat-protocol auto`: porty szeregowe USB Yaesu, Icom oraz CP210x/FTDI/CH340;
prędkość jest próbowana najpierw z `--cat-baud`, potem 38400, 115200, 4800,
9600 i 19200). Sprawdzany jest tylko pierwszy interfejs podwójnego mostka
(port „Enhanced” CAT w Yaesu), nigdy port, który może sterować PTT, a linie
DTR/RTS są opuszczane zaraz po otwarciu portu. Skimmer dwa razy na sekundę
odczytuje z radia częstotliwość, tryb (USB/LSB/CW-U/CW-L/DATA) i wysokość tonu
CW, i nadąża za przestrajaniem, więc spoty mają zawsze prawdziwą częstotliwość.
CAT korzysta albo z poleceń Yaesu (`FA`, `MD0`, `KP`), takich samych w FTX-1,
FTDX10, FTDX101, FT-991A i FT-710 (testowane z FTX-1), albo z Icom CI-V
(częstotliwość, tryb i ton CW; IC-7300 pod adresem 94h, sprawdzane są też:
IC-705, IC-7610, IC-7100, IC-9700, IC-7200, IC-7600, IC-7410, IC-7850/7851,
IC-7000). CI-V było dotąd testowane tylko na symulatorze.

IC-7300: w *MENU > SET > Connectors* zostaw *CI-V USB Port* = „Unlink from
[REMOTE]”, *CI-V USB Baud Rate* = 115200 (lub Auto) i domyślny adres CI-V
94h; ustaw *USB AF/IF Output* = AF i umiarkowany *USB AF Output Level*.
Jeśli adres był zmieniany, podaj go wprost: `--cat-protocol 94`.

Bez CAT częstotliwość i tryb podaje się ręcznie:

```sh
target/release/skimmer --source audio --cat none --freq 7012.0 --audio-mode usb
target/release/skimmer --source audio --cat none --freq 14030.0 --audio-mode cwu --cw-pitch 600
```

Ustawienia radia: najszerszy filtr odbiorczy (ok. 3 kHz, USB/LSB/DATA albo CW),
AGC wyłączone lub szybkie, bez reduktora szumów i notcha, poziom audio USB bez
przesterowania. Skimmer dopasowuje poziom szumu do kształtu filtra audio radia.

Sprawdź też stronę komputera: niektóre kodeki audio USB wbudowane w radia
(np. C-Media w FTX-1) mają automatyczną regulację wzmocnienia na wejściu
nagrywania, która spłaszcza kluczowanie. Wyłącz ją i ustaw umiarkowany poziom
(numer karty pokazuje `arecord -l`):

```sh
amixer -c 1 cset name='Auto Gain Control' off
amixer -c 1 cset name='Mic Capture Volume' 18
```

### Plik konfiguracyjny

Ustawienia używane za każdym razem można zapisać w
`~/.config/skimmer/skimmer.conf` (lub w pliku wskazanym przez
`--config ŚCIEŻKA` / `$SKIMMER_CONFIG`), po jednym `klucz = wartość` w linii;
kluczami są długie nazwy opcji. Opcje podane w wierszu poleceń mają
pierwszeństwo przed plikiem, a `--no-config` go pomija. Opisany przykład jest
w [`skimmer.conf.example`](skimmer.conf.example):

```sh
mkdir -p ~/.config/skimmer
cp skimmer.conf.example ~/.config/skimmer/skimmer.conf
```

```ini
mycall = SQ5TK
op-name = Jan
qth = Warszawa
grid = KO02MF
lang = pl
source = audio
```

### Tryb terminalowy

Tryb terminalowy (bez okna): spoty na stdout, węzeł DX cluster na porcie 7300:

```sh
target/release/skimmer decode --freq 7020 --mycall SP5XYZ
```

### Panel w przeglądarce

`--http-port 8080` (albo `http-port = 8080` w pliku konfiguracyjnym)
udostępnia stronę tylko do odczytu pod `http://<host>:8080/`: ostatnie spoty,
aktywne kanały z tekstem i wodospad każdego dekodowanego pasma. Przydaje się
przy skimmerze pracującym bez ekranu przy radiu. Wodospad można wyłączyć na
stronie (wybór zapamiętuje przeglądarka), co pomaga przy wolnym łączu. Strona
nie ma hasła: nie wystawiaj portu do Internetu. `0` (domyślnie) wyłącza panel.

### Słowa dla innych programów

`--audio-port 7374` pozwala słuchać do 16 programom, każdemu innej stacji z dekodowanych
pasm: klient wysyła częstotliwość w Hz i dostaje próbki I/Q wokół niej (`src/listen.rs`).

`--words-port 7373` podaje po TCP każde słowo odczytane przez dekoder, z czasem,
częstotliwością, siłą sygnału i pewnością, po jednym obiekcie JSON w wierszu.
`skimmer words PLIK` zapisuje to samo z nagrania zrobionego z `--record`. Format
opisuje `src/words.rs`. Korzysta z tego ContestCompanion, osobny program, który
podpowiada operatorowi w zawodach, kogo zawołać. Tak jak strona WWW nie ma to
hasła: nie wystawiaj portu do Internetu.

```
{"t":1797689180.25,"ch":17,"hz":7014020,"snr":32,"wpm":30,"conf":0.97,"late":0.90,"word":"5NN"}
```

Z `--bands` opcja `--record iq.cs16` zapisuje osobny plik na pasmo (`iq_7028.cs16`, ...).

### Praca bez nadzoru

Skimmer przy radiu może działać jako usługa użytkownika systemd z
`skimmer decode` i ustawieniami w pliku konfiguracyjnym. Gdy odbiornik
przestaje przysyłać dane (radio wyłączone lub nieosiągalne, SDR odłączony),
program kończy się z błędem, a `Restart=always` uruchamia go ponownie, gdy
odbiornik wróci:

```ini
# ~/.config/systemd/user/skimmer.service
[Unit]
Description=CW skimmer
After=network-online.target

[Service]
ExecStart=%h/skimmer/target/release/skimmer decode
Restart=always
RestartSec=20
StandardOutput=append:%h/skimmer/spots.log
StandardError=append:%h/skimmer/skimmer.log

[Install]
WantedBy=default.target
```

```sh
systemctl --user enable --now skimmer
sudo loginctl enable-linger $USER   # start przy uruchomieniu, bez logowania
```

## Wbudowany DX cluster

Program uruchamia węzeł DX cluster (telnet, domyślnie port 7300; zmiana przez
`--telnet-port`, `0` wyłącza). `--mycall` ustawia nazwę węzła. Spoty skimmera
są publikowane jako `MYCALL-#` (konwencja Reverse Beacon Network).

Programy logujące (N1MM, Log4OM, CQRLOG…) i zwykły klient telnet łączą się
jak z każdym innym clustrem:

```sh
telnet localhost 7300
```

Linie spotów mają format portu telnet CW Skimmera (`DX de CALL-#: 7011.2
DL1ABC 30 dB 28 WPM CQ 0526Z`), a port odpowiada na `SKIMMER/SETT`, więc może
go czytać RBN Aggregator. Aggregator potrzebuje też z powitania 6-znakowego
lokatora stacji:

```sh
target/release/skimmer --mycall SP5XYZ --op-name Jan --qth Warszawa --grid KO02MF
```

Aggregator (6.7) rejestruje tylko skimmer, którego powitanie zaczyna się od
nazwy znanego mu programu (`Skimmer Server`, `CW Skimmer`, ...). Z opcją
`--rbn-compat` (albo `rbn_compat = true` w pliku konfiguracyjnym) druga linia
powitania ma postać `CW Skimmer v.<wersja> is operated by <imię>, <znak> in <qth>
(<lokator>)`, którą Aggregator akceptuje. Opcja jest domyślnie wyłączona:
program przedstawia się wtedy nazwą innego programu, a Aggregator przekazuje
tę nazwę do RBN. Numer wersji pozostaje własny. Zanim zaczniesz w ten sposób
wysyłać spoty do RBN, zapytaj zespół RBN, czy je przyjmie.

Komendy są wzorowane na DXSpider i można je skracać (`SH/D`, `ACC/SPOTS`):

| Komenda | Znaczenie |
|---|---|
| `DX <częst> <znak> [komentarz]` | dodaje spot (kHz, poniżej 1000 — MHz) |
| `SH/DX [n] [ON <pasmo>] [znak]` | ostatnie *n* spotów, opcjonalnie z pasma lub dla znaku (`G*`, `*ABC`) |
| `SH/USERS`, `SH/TIME`, `SH/FILTER` | użytkownicy, czas UTC, Twoje filtry |
| `ACCEPT/SPOTS ON 40m,20m` | spoty tylko z tych pasm |
| `REJECT/SPOTS ON 7000/7040` | bez spotów z pasma lub zakresu (kHz) |
| `CLEAR/SPOTS` | usuwa filtry pasm |
| `SET/NOSKIMMER`, `SET/NODX`, `SET/NOANNOUNCE` | wyłącza spoty skimmera, wszystkie spoty, ogłoszenia (`SET/…` włącza z powrotem) |
| `ANNOUNCE <tekst>`, `TALK <znak> <tekst>` | wiadomość do wszystkich lub do jednej osoby |
| `HELP`, `BYE` | lista komend, rozłączenie |

Duplikaty (ten sam znak, spotter i częstotliwość ±1 kHz w ciągu 10 minut) są
ignorowane. W GUI tabela pokazuje wszystkie spoty clustra (spoty użytkowników
na pomarańczowo), spoty użytkowników z dekodowanego pasma widać na
waterfallu, a przycisk pod zaznaczonym kanałem wysyła jego znak do clustra.

Węzeł nasłuchuje na wszystkich interfejsach sieciowych, więc mogą z niego
korzystać inne stacje w Twojej sieci (a po przekierowaniu portu także
z Internetu). Spoty są trzymane tylko w pamięci (ostatnie 5000). Łączenie
z innymi węzłami clustra nie jest jeszcze obsługiwane.

### Wysyłanie spotów do serwisu WWW (grid2grid.app)

Po ustawieniu `spot-url` spoty z VHF/UHF (od 50 MHz w górę) są też wysyłane do
serwisu WWW przez HTTP POST; spoty z HF trafiają tylko do DX clustra:

```
mycall = SP5XYZ
grid = KO02MF
spot-url = https://grid2grid-api.codesign.eu/v1/skimmer/spots
spot-auth = Nazwa-Naglowka: twoj-klucz
```

`spot-auth` to cały nagłówek HTTP, w którym serwis oczekuje klucza. Trzymaj go
w pliku konfiguracyjnym: w linii poleceń widzą go inni użytkownicy. Treść to
`{"spots":[{"callsign":"SP5ABC/P","frequency":144.0505,
"spotter":"SP5XYZ-#","spottedAt":"2026-12-22T18:12:00Z",
"spotterLocator":"KO02mf","cq":true,"snr":12,"wpm":20}]}` (częstotliwość w MHz).

Jeśli pod jednym znakiem działa kilka skimmerów, ponumeruj je:
`mycall = SP5XYZ-1`, `mycall = SP5XYZ-2`. Ich spoty idą wtedy jako
`SP5XYZ-1-#` i `SP5XYZ-2-#`; tak samo nazywa się węzeł DX cluster.

Spoty idą co 5 sekund, jeśli jakieś są. Gdy serwer nie odpowiada, czekają (do
1000) i są wysyłane później; problemy są wypisywane na stderr. Spoty z nagrań
(`--source file` i `stdin`) nigdy nie są wysyłane.

### Nagrywanie i porównanie z RBN

`--record PLIK` zapisuje dekodowane pasmo (cs16) podczas dekodowania, a obok
`PLIK.meta` (próbkowanie, środek, czas startu). Próbki są brane za
konwerterem w dół, tak jak trafiają do dekodera: przy `--span 60` ze
strumienia Hermes Lite 2 192 kHz to 64 kHz, ok. 0,9 GB na godzinę zamiast
2,8 GB, a odtworzone dekodują się tak samo. Bloki pominięte, gdy komputer nie
nadąża, nie trafiają też do nagrania. Przy odtwarzaniu przez
`--source file --file PLIK` plik meta ustawia format, próbkowanie i środek,
a czasy spotów odpowiadają nagraniu. Dzięki temu nagranie można ocenić od nowa
po każdej zmianie dekodera (ok. 17× szybciej niż w czasie rzeczywistym przy
192 kHz). Ctrl-C kończy `decode` na żywo porządnie (nagranie jest domykane).

```sh
target/release/skimmer decode --source hl2 --freq 7028 --span 60 --record 40m.cs16
target/release/skimmer decode --source file --file 40m.cs16 --freq 7028 --span 60 > spoty.txt
```

W `tools/` są skrypty do porównań z Reverse Beacon Network: `rbn_log.py`
zapisuje spoty RBN (RBN prosi o znak), `rbn_eval.py` ocenia nasze spoty
(poprawne, prawdziwa stacja gdzie indziej, błędny odczyt; jaki odsetek stacji
RBN słyszanych w pobliżu zgłosiliśmy), a `missed.py` pokazuje, dlaczego stacje
przepadły (wymaga `SKIMMER_CHANNEL_LOG=kanaly.txt` przy dekodowaniu).

### Baza znaków

Z plikiem Super Check Partial (`MASTER.SCP`, z supercheckpartial.com) znak,
którego nie ma w bazie, musi być odczytany więcej razy, zanim trafi do spotu;
to usuwa większość błędnych odczytów. Umieść plik w
`~/.config/skimmer/MASTER.SCP` albo podaj `--scp ŚCIEŻKA` (`--scp none` wyłącza).

### Dekoder bayesowski

`--decoder bayes` zastępuje próg i logikę czasową klasycznego dekodera
przeszukiwaniem hipotez (Viterbi z wiązką). Nie ma progu: dla każdej ramki
obwiedni dekoder liczy, jak prawdopodobne jest, że klucz jest wciśnięty
(nośna o zmierzonym poziomie, z możliwym zanikiem, w szumie) albo puszczony,
a każda hipoteza ramka po ramce decyduje, kiedy klucz zmienia stan. Każda ma
własną prędkość i odstęp między znakami; znaki klucza to kropki albo kreski,
przerwy — między elementami, znakami albo słowami; ocenia je długość
i częstość znaku. Tekst jest zatwierdzany, gdy zgadza się na niego prawie
całe prawdopodobieństwo, a ten udział to pewność znaku: znaki wywoławcze
z niepewną literą nie liczą się jako odczyt.

W porównaniu z RBN na nagraniach z zawodów znajduje o 4–6 % więcej stacji
niż klasyczny (30 min: 65% wobec 60% stacji słyszanych przez pobliskie
skimmery RBN); dodatkowe znaki to głównie stacje odpowiadające na CQ, których
RBN nie zgłasza. Potrzebuje ok. 3× więcej procesora niż klasyczny (60 kHz
ruchliwego pasma: 6 minut w 68 s na 2-rdzeniowym laptopie).
`SKIMMER_BAYES_FRAMES=0` włącza starszy wariant, który czyta znaki i przerwy
z progu klasycznego dekodera zamiast ramek.

### Inne źródła

```sh
# plik IQ (s8/u8/cs16/cf32), np. nagranie z hackrf_transfer -r plik.iq
skimmer --source file --file plik.iq --input-center 7200 --freq 7020 --realtime --loop

# dowolny program wypisujący IQ na stdout, np. rtl_sdr (u8) — nietestowane
rtl_sdr -f 7200000 -s 2048000 - | skimmer decode --source stdin --format u8 \
        --rate 2048000 --input-center 7200 --freq 7020
```

### Sygnał testowy

Wbudowany generator tworzy nagranie z ośmioma stacjami CW o różnej prędkości
(16–40 WPM) i SNR (8–25 dB), z kluczowaniem ręcznym i QSB:

```sh
skimmer gen --seconds 60 -o test.iq
skimmer --source file --file test.iq --input-center 7200 --freq 7020 --realtime --loop
```

### Pomiar jakości dekodowania

`skimmer bench` tworzy losowe stacje z losowymi znakami, tekstami,
prędkościami (14–40 WPM) i SNR (−3…25 dB w 50 Hz). Część z nich ma ręczne
kluczowanie, QSB albo wydłużone przerwy między znakami. Sygnał przechodzi przez
ten sam analizator i dekoder co przy odbiorze na żywo, a zdekodowany tekst jest
porównywany z tym, co zostało naprawdę nadane:

```sh
skimmer bench                       # 20 przebiegów × 12 stacji × 60 s
skimmer bench --audio               # audio z radia (3 kHz)
skimmer bench --json wyniki.json    # wyniki każdej stacji
```

Raport podaje, w podziale na SNR i rodzaj zakłóceń, odsetek stacji zgłoszonych
z poprawnym znakiem i odsetek błędnych znaków w zdekodowanym tekście (CER), a
także liczbę spotów ze znakami, których nie było na antenie (błędne spoty). Ten
sam `--seed` daje te same stacje, więc dwie wersje dekodera można porównać na
identycznych sygnałach.

### Dane treningowe dla dekodera neuronowego

`skimmer dataset` zapisuje przykłady do trenowania dekodera neuronowego. Każdy
przykład to jedna transmisja o znanej treści, czasem z innymi stacjami obok,
przepuszczona przez ten sam analizator FFT co odbiór na żywo:

```sh
skimmer dataset --out dane --count 10000   # ok. 640 MB
```

Katalog zawiera `features.f16` (float16, 6 wartości na ramkę analizy: zespolone
wartości trzech pasm FFT wokół stacji podzielone przez amplitudę szumu),
`keys.u8` (jeden bajt na ramkę, 1 = klucz wciśnięty), `index.jsonl` (jedna linia
na przykład: pierwsza ramka, liczba ramek, tekst, SNR, prędkość, warunki) oraz
`meta.json`. W Pythonie:

```python
import json, numpy as np
x = np.fromfile("dane/features.f16", dtype="<f2").reshape(-1, 6)
keys = np.fromfile("dane/keys.u8", dtype=np.uint8)
for e in map(json.loads, open("dane/index.jsonl")):
    frames = x[e["frame"]:e["frame"] + e["frames"]]
    text = e["text"]
```

`skimmer dataset-real` robi takie same dane z prawdziwego nagrania
(`--record`): każdy kanał jest cięty na nadania podpisane tekstem dekodera
bayesowskiego. Zostają tylko pewne: każdy znak odczytany z pewnością co
najmniej `--min-conf` (0,5), SNR co najmniej `--min-snr` (6 dB), każde słowo
częste, liczba albo znak z bazy znaków, i co najmniej jeden znak. Kluczowanie
jest nieznane (`keys.u8` = 255), więc `train_cw.py` uczy na nich tylko
wyjścia tekstowego; `--val-after CZAS_UNIX` zostawia prawdziwe nadania od tej
chwili do walidacji.

```sh
skimmer dataset-real --file 40m.cs16 --out dane_real --scp MASTER.SCP
```

Podpisy z dekodera bayesowskiego uczą sieć tego, co ten dekoder już dobrze
czyta: na nagraniu z zawodów błąd sieci na prawdziwych sygnałach spadł z 8%
do 2%, ale nie znalazła więcej stacji.

## Jak to działa

1. **DDC** — przesunięcie częstotliwości (NCO) i wielostopniowa decymacja
   filtrami FIR (okno Kaisera, 70 dB) z 2 MS/s do szerokości pasma.
2. **Analiza widma** — FFT z oknem Hanna, binem ~48 Hz i krokiem 1/8 okna
   (~2,6 ms). Szum jest szacowany jako 30. percentyl średniej mocy w okolicy
   ±2 kHz.
3. **Detekcja** — kanał powstaje, gdy bin często przekracza szum o 8 dB, jest
   lokalnym maksimum i nie jest listkiem bocznym silniejszego sygnału. Znika po
   30 s ciszy.
4. **Dekoder (osobny w każdym kanale)**
   * koherentny filtr dopasowany: zespolone wyjście binu, kompensacja
     resztkowej odchyłki częstotliwości, uśrednianie na ½ kropki (pasmo
     zwęża się dla wolniejszych stacji);
   * poziom sygnału jako 80. percentyl obwiedni z 2,5 s plus szybki detektor
     szczytowy; próg w połowie (dB) między szumem a sygnałem, z histerezą;
   * prędkość z klasteryzacji (2-means) długości elementów, z korektą
     przesunięcia progu (różnica średniej kropki i przerwy);
   * odrzucanie zakłóceń: krótkie impulsy, krótkie przerwy, nośne,
     pojedyncze „E/I/T” w przerwach;
   * z `--decoder bayes` obwiednię ramka po ramce czyta zamiast tego
     przeszukiwanie hipotez (zob. „Dekoder bayesowski”).
5. **Spoty** — znak jest zgłaszany po co najmniej 2 wystąpieniach w kontekście
   CQ/DE/TEST (albo 3 bez kontekstu). Warianty różniące się jednym znakiem od
   częstszego znaku są odrzucane. Ten sam znak jest zgłaszany ponownie po
   10 minutach. Spot dostaje znacznik `CQ` tylko dla stacji wołającej CQ
   („CQ TEST SP5A”, „SP5A TEST”), i to wyraźnie częściej, niż dostaje raport;
   stacja odpowiadająca („TEST LZ4A RV6HV”, „RV6HV 5NN 28”) dostaje `DE`.
   Decyzja czeka na słowo po znaku, a spot `DE` jest raz powtarzany jako
   `CQ`, jeśli stacja okaże się wołać CQ.

### Dekoder neuronowy (eksperymentalny)

`train/train_cw.py` trenuje na tych danych małą sieć splotową (wyjście CTC) i
zapisuje plik wag `.cwnn`. Trening wymaga PyTorch, najlepiej z kartą NVIDIA
(na procesorze nadaje się tylko do sprawdzenia skryptu):

```sh
pip install torch numpy
python train/train_cw.py --data dane --out model.cwnn --chunk-words 3 --join
python train/train_cw.py --data dane --out model.cwnn --chunk-words 3 --join --resume   # wznowienie
```

`--chunk-words 3` tnie każdy przykład na fragmenty po 1–3 słowa (miejsca cięcia
wynikają z kluczowania). Bez tego sieć w ogóle nie uczy się czytać kodu: na
całych przykładach CTC tylko zgaduje częste słowa. `--join` dodaje pary nadań
z długą przerwą między nimi, żeby przerwa była dekodowana jako spacja. Na kartach
GTX 10xx dodaj `--no-amp`, a przy 8 GB pamięci karty `--batch-frames 600000`.

Z opcją `--model` na każdym kanale działa sieć obok klasycznego dekodera;
kanał pokazuje tekst z sieci. Znaki odczytane przez dekoder klasyczny są
zgłaszane jak dotąd. Znak odczytany przez sieć jest zgłaszany tylko wtedy, gdy
dekoder klasyczny odczytał na tym kanale dokładnie to samo słowo: na nagraniu
z zawodów udział znalezionych stacji z RBN wzrósł z 62% do 68%, a precyzja
została prawie taka jak klasycznego (84% wobec 87%). Sieć liczy się na
wszystkich rdzeniach; na 2-rdzeniowym laptopie pasmo 60 kHz w zawodach zajmuje
ok. połowy czasu rzeczywistego. Silne sygnały są ściszane do 18 dB nad szumem,
zanim trafią do sieci (uczonej do 20 dB). Oba dekodery porównuje się na tych
samych stacjach przez `skimmer bench`:

```sh
skimmer --model model.cwnn
skimmer bench --model model.cwnn
```

Sieć dekoduje w krokach po ok. 4 s, więc tekst pojawia się kilka sekund później
niż z klasycznym dekoderem.

Gdy komputer ze skimmerem jest za wolny na sieć, przy pracy na żywo część kroków
sieci jest pomijana, żeby nie rosło opóźnienie; klasyczny dekoder nic nie traci.
Część pracy może przejąć szybszy komputer. Oba potrzebują tego samego pliku modelu:

```sh
skimmer nn-server --model model.cwnn                       # na szybszym komputerze
ssh -N -R 127.0.0.1:7390:127.0.0.1:7390 user@skimmer-host  # na szybszym komputerze
skimmer --model model.cwnn --nn-remote 127.0.0.1:7390      # na komputerze ze skimmerem
```

Gdy drugi komputer zniknie, skimmer liczy dalej sam i łączy się ponownie bez
pomocy. Połączenie nie ma hasła ani szyfrowania, więc używaj go tylko przez
tunel SSH, jak wyżej. Pełne pasmo w zawodach potrzebuje ok. 4 Mbit/s.

## Język

Domyślnie komunikaty, GUI i `--help` są po angielsku. Inny język wybiera się
parametrem (w dowolnym miejscu linii poleceń, wielkość liter bez znaczenia):

```sh
skimmer lang=PL
skimmer --lang pl decode
SKIMMER_LANG=pl skimmer --help
```

Dostępne: `en`, `pl`, `it` (włoski), `de` (niemiecki), `es` (hiszpański),
`uk` (ukraiński, także `ua`), `hr` (chorwacki). W GUI język można też zmienić
listą w prawym górnym rogu.

## Diagnostyka

* `SKIMMER_TRACE=7040.0 skimmer decode ...` — wypisuje czasy elementów kanału
  o danej częstotliwości (kHz).
* `SKIMMER_SCREENSHOT=plik.png:20 skimmer ...` — po 20 s zapisuje zrzut okna
  i kończy działanie.
* `SKIMMER_CHANNEL_LOG=plik` — zapisuje tekst każdego zamkniętego kanału.
* `SKIMMER_CONF_LOG=plik` — zapisuje każdy znak wywoławczy odczytany przez
  dekoder neuronowy z jego pewnością; `SKIMMER_CONF_MIN=0.5` to pewność
  (dekodera neuronowego albo bayesowskiego), poniżej której odczyt się nie
  liczy.

## Licencja

MIT, zob. [LICENSE](LICENSE).
