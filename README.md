# Automatyczna analiza strategii i błędów graczy w warcaby

Projekt systemu wizyjnego do automatycznego odtwarzania przebiegu partii warcabów z nagrania wideo, oceny strategicznej ruchów, klasyfikacji błędów oraz określania stylu gry.

## Struktura projektu

### Pliki kodu
- `utils.py` (odpowiednik pliku nagłówkowego `.h`) – zawiera stałe, parametry konfiguracyjne (progi HSV, wymiary planszy, mapowanie pól `a1`–`h8`, bazę otwarć), struktury danych (stan planszy, ruch) oraz wszystkie funkcje pomocnicze:
  - kalibracja kamery i transformacja homograficzna (widok z góry),
  - detekcja pionków i damek (YOLO lub klasyczna analiza koloru/kształtu),
  - wykrywanie zdarzeń (bicie, bicie wielokrotne, promocja na damkę),
  - silnik warcabowy (Minimax z odcięciami alfa-beta) do wyznaczania najlepszego ruchu,
  - klasyfikacja błędów (błąd taktyczny, przeoczenie bicia, utrata damki, zły debiut),
  - obliczanie metryk stylu gry (średnia długość ruchu, liczba bić, liczba dam, czas między ruchami, błędy strategiczne) oraz poziomu gracza (początkujący / średniozaawansowany / zaawansowany),
  - obliczanie skuteczności algorytmów (`precision`, `recall`, `F1-score`) i generowanie wykresów do raportu.
- `main.py` (odpowiednik `main.c`) – główny skrypt uruchomieniowy:
  - importuje `utils`,
  - wczytuje dane kalibracyjne oraz nagranie wideo,
  - przetwarza klatki w pętli i śledzi stabilne stany planszy (odfiltrowując zasłonięcia ręką),
  - zapisuje historię partii i wywołuje wygenerowanie końcowego raportu.

### Pliki danych i zasobów (do uzupełnienia)
- `calibration.npz` – zapisana macierz kamery i współczynniki dystorsji z jednorazowej kalibracji.
- `best.pt` – wagi wytrenowanego modelu YOLO do detekcji pionków i damek (opcjonalnie, jeśli wybierzesz detekcję ML zamiast klasycznej analizy obrazu).
- `partia.mp4` – wejściowe nagranie wideo z kamery rejestrujące rozgrywkę.

### Pliki wynikowe (generowane po uruchomieniu)
- `raport.pdf` – końcowy raport zawierający opis zastosowanych metod analizy obrazu, wyniki ewaluacji (`precision`, `recall`, `F1-score`), zapis partii w notacji algebraicznej, wykaz błędów, profil stylu gry oraz wykresy.

## Etapy działania systemu
1. **Kalibracja i lokalizacja planszy** – usunięcie dystorsji, wykrycie narożników, transformacja homograficzna do widoku z góry i podział na 64 pola (`a1`–`h8`).
2. **Detekcja pionków** – klasyfikacja zawartości każdego pola (puste, biały/czarny pionek, biała/czarna damka).
3. **Rekonstrukcja partii** – porównywanie stabilnych stanów planszy, zapis ruchów (np. `c3->d4`) oraz wykrywanie bić i promocji.
4. **Analiza strategiczna i klasyfikacja błędów** – porównanie ruchu gracza z ruchem silnika warcabowego i przypisanie kategorii błędów.
5. **Analiza stylu gry i raportowanie** – wyznaczenie profilu gracza, ocena jakości detekcji i zapis raportu końcowego.

## Uruchamianie detekcji

- Kamera na żywo — `python main.py --camera 0`. Zostaw pustą planszę w podglądzie, zdejmij ręce i naciśnij **E**. Ustaw pionki po pojawieniu się komunikatu „Wzorzec gotowy”. Kamera i plansza powinny pozostać w tym samym położeniu podczas gry.
- Nagranie z klatką pustej planszy — `python main.py --video partia.mp4 --empty-reference pusta.png`. Wzorzec musi mieć ten sam kadr, orientację i rozdzielczość co nagranie. Program używa układu pikseli zapisanego w filmie, bez obrotu z metadanych.
- Przykładowe nagranie bez pustej klatki — `python main.py`. Ten tryb używa dotychczasowej klasyfikacji pól.

Podczas ruchu lub dużego zasłonięcia program pokazuje ostatni zatwierdzony stan. Aktualizuje go po trzech zgodnych odczytach na spokojnym obrazie. Wciśnij **Esc**, aby zakończyć podgląd.

### Tryb debugowania nagrania

Uruchom `python main.py --debug` dla przykładowego nagrania albo `python main.py --video inne.mp4 --debug` dla innego pliku.

W oknie podglądu nagrania użyj **Spacji**, aby wstrzymać lub wznowić odtwarzanie. **N** przesuwa o jedną klatkę do przodu, a **P** o jedną do tyłu. Oba klawisze pozostawiają nagranie na pauzie. **J** cofa o 10 sekund, a **L** przewija o 10 sekund do przodu. Skok o 10 sekund zachowuje tryb pauzy. Cofnięcie o klatkę i skoki o 10 sekund rozpoczynają potwierdzanie stanu planszy od nowa.

Na widoku planszy widać numer klatki liczony od 1, czas nagrania, przyczynę wstrzymania aktualizacji i licznik zgodnych odczytów, np. `1/3`. Klawisz **D** przełącza między ostatnim zatwierdzonym stanem a surową detekcją bieżącej klatki. Na pauzie oba widoki pokazują tę samą klatkę. Surowe oznaczenia mogą zawierać błędy przy zasłonięciu i nie zmieniają zatwierdzonego stanu. Skróty dotyczą plików wideo.
