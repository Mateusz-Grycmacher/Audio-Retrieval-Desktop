# Synthetic lecture set

Short invented Polish lectures for tests: recordings, exact transcripts, PDF scripts and labelled queries. Design: `docs/LLD.md` §13.

1. Put the files listed in `sources.toml` (voices and CC0 clips) into one folder outside the repository.
2. Build into a new folder (Linux, with the DejaVu fonts):

   ```
   uv run --group dataset python -m tools.dataset build --sources DIR --out DIR [LECTURE …]
   ```

3. Listen to the recordings and read the PDF files before anything is published.

Nothing from client recordings may be used in the texts (`.claude/skills/security/SKILL.md`).
