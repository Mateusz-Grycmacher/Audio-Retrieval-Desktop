"""All user-facing Polish texts of the GUI (HLD R10, LLD §9.2).

Error messages are keyed by ``ArdError.code``; placeholders use ``str.format`` names
equal to the error's params.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ard.core.db.failures import Failure
from ard.core.errors import ArdError

APP_TITLE = "Audio Retrieval Desktop"
PLACEHOLDER = "Wersja {version}.\n\nAplikacja jest w budowie."

ERROR_GENERIC = "Wystąpił błąd. Szczegóły są w dzienniku aplikacji."

ERROR_MESSAGES: dict[str, str] = {
    "config.save_failed": "Nie udało się zapisać ustawień w pliku {path}.",
    "path.invalid": "Nieprawidłowa ścieżka nagrania.",
    "path.outside_root": "Plik leży poza folderem źródłowym.",
    "platform.cuda_libs": "Nie udało się wczytać bibliotek CUDA. Aplikacja działa w trybie CPU.",
    "db.not_ard": "Ten plik nie jest bazą danych Audio Retrieval.",
    "db.schema_too_new": (
        "Baza danych pochodzi z nowszej wersji aplikacji (schemat {found}, obsługiwany "
        "{supported}). Zaktualizuj aplikację."
    ),
    "db.embedding_mismatch": (
        "Baza danych używa innego modelu wyszukiwania ({other}) niż aplikacja ({local})."
    ),
    "db.corrupt": "Plik bazy danych jest uszkodzony.",
    "db.locked": "Baza danych {path} jest używana przez inny program.",
    "db.disk_full": "Brak miejsca na dysku z bazą danych. Zwolnij miejsce i uruchom ponownie.",
    "db.busy": "Baza danych jest chwilowo zajęta przez inny program. Spróbuj ponownie.",
    "db.read_only": "Nie można zapisywać w bazie danych: plik jest tylko do odczytu.",
    "db.stale_plan": "Baza danych zmieniła się od przygotowania scalania. Przygotuj je ponownie.",
    "db.invalid_transition": (
        "Nagranie zmieniło stan w trakcie przetwarzania. Uruchom indeksowanie ponownie."
    ),
    "model.missing": "Brakuje modelu „{role}”. Zainstaluj pakiet modeli ponownie.",
    "model.pack_invalid": "Pakiet modeli jest niekompletny lub uszkodzony.",
    "model.init_failed": "Nie udało się uruchomić modelu.",
    "mode.wrong": "Ta operacja nie jest teraz dostępna.",
    "mode.preflight_failed": "Nie można rozpocząć indeksowania: {reasons}",
    "ingest.insufficient_memory": (
        "Za mało wolnej pamięci RAM na dźwięk tego nagrania: potrzeba ok. {needed_mb} MB, "
        "dostępne {available_mb} MB. Zamknij inne programy i spróbuj ponownie."
    ),
    "ingest.cancelled": "Indeksowanie przerwano.",
    "ingest.out_of_memory": (
        "Za mało pamięci RAM do przetworzenia tego nagrania. "
        "Zamknij inne programy i spróbuj ponownie."
    ),
    "ingest.audio_decode": "Nie udało się odczytać dźwięku z nagrania.",
    "ingest.asr": "Transkrypcja nagrania nie powiodła się.",
    "ingest.embedding": "Przygotowanie nagrania do wyszukiwania nie powiodło się.",
    "ingest.gpu_failure": "Błąd karty graficznej podczas indeksowania.",
    "ingest.worker_crashed": "Proces indeksowania nieoczekiwanie zakończył działanie.",
    "ingest.file_changed": (
        "Plik nagrania zmienił się od skanowania. Przeskanuj folder i spróbuj ponownie."
    ),
    "ingest.source_file": "Nie można otworzyć pliku nagrania. Sprawdź, czy plik jest na dysku.",
    "ingest.source_folder": (
        "Folder źródłowy jest niedostępny lub pusty. Sprawdź, czy dysk jest podłączony."
    ),
    "ingest.scan_cancelled": "Skanowanie folderu źródłowego przerwano.",
}


def _display(value: Any) -> Any:
    if isinstance(value, list | tuple):
        return "; ".join(str(v) for v in value)
    return value


def error_message(err: ArdError) -> str:
    """Polish message for an error; never raises."""
    return _message(getattr(err, "code", ""), err.params)


def failure_message(failure: Failure) -> str:
    """Polish message for a stored failure (ADR-0033); never raises."""
    return _message(failure.code or "", failure.params)


def _message(code: str, params: Mapping[str, Any]) -> str:
    template = ERROR_MESSAGES.get(code, ERROR_GENERIC)
    try:
        return template.format(**{k: _display(v) for k, v in params.items()})
    except (KeyError, IndexError, ValueError):
        return template
