# Synthetic lecture set

Short invented Polish lectures for tests: recordings, exact transcripts, PDF scripts and labelled queries. Design: `docs/LLD.md` §13.

1. Put the files listed in `sources.toml` (voices and CC0 clips) into one folder outside the repository.
2. Build into a new folder (Linux, with the DejaVu fonts):

   ```
   uv run --group dataset python -m tools.dataset build --sources DIR --out DIR [LECTURE …]
   ```

   With `--base DIR` an earlier built set is copied unchanged and only the lectures it does not hold are built (v2: `--base` the unpacked v1).
   Session scripts shared by the lectures of a session are in `scripts/`; the camera views of the slides are drawn in `slides.py`.

3. The user listens to the recordings and reads the PDF files. Nothing is published before that.
4. After the user's consent:

   ```
   uv run python -m tools.dataset pack DIR --set-version N --out FOLDER
   uv run python -m tools.dataset publish FOLDER/ARD-testdata-vN.zip --set-version N --reviewed
   ```

   Commit the new `tests/dataset.toml`. A published version is never replaced.

Nothing from client recordings may be used in the texts (`.claude/skills/security/SKILL.md`).
