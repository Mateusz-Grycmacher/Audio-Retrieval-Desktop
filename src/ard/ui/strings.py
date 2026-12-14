"""All user-facing Polish texts of the GUI (HLD R10, LLD §9.2).

Error messages are keyed by ``ArdError.code``; placeholders use ``str.format`` names
equal to the error's params.
"""

from __future__ import annotations

from typing import Any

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
    "ingest.asr_out_of_memory": (
        "Za mało pamięci RAM do transkrypcji tego nagrania. "
        "Zamknij inne programy i spróbuj ponownie."
    ),
    "ingest.audio_decode": "Nie udało się odczytać dźwięku z nagrania.",
    "ingest.asr": "Transkrypcja nagrania nie powiodła się.",
    "ingest.embedding": "Przygotowanie nagrania do wyszukiwania nie powiodło się.",
    "ingest.gpu_failure": "Błąd karty graficznej podczas indeksowania.",
    "ingest.scan_cancelled": "Skanowanie folderu źródłowego przerwano.",
}


def _display(value: Any) -> Any:
    if isinstance(value, list | tuple):
        return "; ".join(str(v) for v in value)
    return value


def error_message(err: ArdError) -> str:
    """Polish message for an error; never raises."""
    template = ERROR_MESSAGES.get(getattr(err, "code", ""), ERROR_GENERIC)
    try:
        return template.format(**{k: _display(v) for k, v in err.params.items()})
    except (KeyError, IndexError, ValueError):
        return template
