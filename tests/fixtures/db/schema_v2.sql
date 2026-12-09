-- Schema 2 database with representative synthetic data (db-migration skill, LLD §4.3).
-- Never edit this file: it stands for schema-2 databases that exist in the wild.
-- Loaded by dbdata.build_schema_db on a plain connection with sqlite-vec loaded
-- (chunks_vec is a vec0 table). Synthetic names and text only. Recordings mix current,
-- legacy and missing chunking parameters and app versions (ADR-0025, ADR-0026).

CREATE TABLE meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE sessions (
  id    INTEGER PRIMARY KEY,
  name  TEXT NOT NULL UNIQUE
);

CREATE TABLE recordings (
  id            INTEGER PRIMARY KEY,
  session_id    INTEGER NOT NULL REFERENCES sessions(id),
  rel_path      TEXT NOT NULL UNIQUE,
  file_size     INTEGER NOT NULL,
  file_mtime    REAL NOT NULL,
  fingerprint   TEXT NOT NULL,
  duration_s    REAL,
  container     TEXT,
  video_codec   TEXT,
  audio_codec   TEXT,
  seek_warning  INTEGER NOT NULL DEFAULT 0,
  status        TEXT NOT NULL CHECK (status IN ('pending', 'transcribed', 'done', 'error')),
  error_msg     TEXT,
  asr_model     TEXT,
  glossary_hash TEXT,
  processed_at  TEXT,
  origin_host   TEXT,
  origin_db_id  TEXT,
  asr_app_version   TEXT,
  index_app_version TEXT,
  chunking_params   TEXT
);
CREATE INDEX ix_recordings_session ON recordings(session_id);

CREATE TABLE segments (
  id            INTEGER PRIMARY KEY,
  recording_id  INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
  idx           INTEGER NOT NULL,
  start_s       REAL NOT NULL,
  end_s         REAL NOT NULL,
  text          TEXT NOT NULL,
  words_json    TEXT
);
CREATE INDEX ix_segments_rec ON segments(recording_id, idx);

CREATE TABLE chunks (
  id            INTEGER PRIMARY KEY,
  recording_id  INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
  idx           INTEGER NOT NULL,
  start_s       REAL NOT NULL,
  end_s         REAL NOT NULL,
  seg_from      INTEGER NOT NULL,
  seg_to        INTEGER NOT NULL,
  text          TEXT NOT NULL,
  text_stem     TEXT NOT NULL
);
CREATE INDEX ix_chunks_rec ON chunks(recording_id);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
  text_stem, content='chunks', content_rowid='id',
  tokenize = 'unicode61 remove_diacritics 0'
);

CREATE VIRTUAL TABLE chunks_vec USING vec0(
  chunk_id   INTEGER PRIMARY KEY,
  session_id INTEGER,
  embedding  float[1024] distance_metric=cosine
);

-- meta --------------------------------------------------------------------------------

INSERT INTO meta (key, value) VALUES
  ('schema_version', '2'),
  ('db_id', '0123456789abcdef0123456789abcdef'),
  ('host_name', 'stacja-testowa'),
  ('created_at', '2026-01-10T08:00:00.000000Z'),
  ('updated_at', '2026-01-10T08:00:00.000000Z'),
  ('app_version', '0.1.0'),
  ('embedding_model', 'test-embedding'),
  ('embedding_model_revision', 'rev-1'),
  ('embedding_dim', '1024');

-- sessions and recordings: every status, plus a done recording with zero chunks ---------

INSERT INTO sessions (id, name) VALUES
  (1, 'Sesja zażółć'),
  (2, 'Druga sesja');

INSERT INTO recordings (id, session_id, rel_path, file_size, file_mtime, fingerprint,
  duration_s, container, video_codec, audio_codec, seek_warning, status, error_msg,
  asr_model, glossary_hash, processed_at, origin_host, origin_db_id,
  asr_app_version, index_app_version, chunking_params) VALUES
  (1, 1, 'Sesja zażółć/wykład 01 ąę.avi', 1001, 1700000001.5, 'fp-v1-pending',
   NULL, NULL, NULL, NULL, 0, 'pending', NULL,
   NULL, NULL, NULL, NULL, NULL,
   NULL, NULL, NULL),
  (2, 1, 'Sesja zażółć/podfolder/nagranie łódź.avi', 1002, 1700000002.25, 'fp-v1-transcribed',
   120.5, 'avi', 'mpeg4', 'mp3', 1, 'transcribed', NULL,
   'asr-test/cpu-int8', 'gh-1', NULL, NULL, NULL,
   '0.1.0', NULL, NULL),
  (3, 1, 'Sesja zażółć/nagranie gęślą jaźń.avi', 1003, 1700000003.0, 'fp-v1-done',
   95.0, 'avi', 'mpeg4', 'mp3', 0, 'done', NULL,
   'asr-test/cpu-int8', NULL, '2026-01-10T09:00:00.000000Z', 'stacja-testowa',
   '0123456789abcdef0123456789abcdef',
   '0.1.0', '0.1.0', '{"context_prefix": true, "max_s": 60.0, "max_words": 300, "overlap_s": 10.0, "pause_s": 1.5, "target_s": 45.0, "target_words": 180}'),
  (4, 2, 'Druga sesja/nagranie źdźbło.avi', 1004, 1700000004.75, 'fp-v1-error',
   30.0, 'avi', 'mpeg4', 'pcm_s16le', 0, 'error', 'audio decode failed at 12.5 s',
   'asr-test/cpu-int8', NULL, NULL, NULL, NULL,
   '0.1.0', NULL, NULL),
  (5, 2, 'Druga sesja/cisza.mkv', 1005, 1700000005.0, 'fp-v1-done-empty',
   10.0, 'matroska', NULL, 'opus', 0, 'done', NULL,
   'asr-test/cpu-int8', NULL, '2026-01-10T09:05:00.000000Z', 'stacja-testowa',
   '0123456789abcdef0123456789abcdef',
   NULL, NULL, NULL),
  (6, 2, 'Druga sesja/żółw.mp4', 1006, 1700000006.5, 'fp-v1-done-second',
   20.0, 'mp4', 'h264', 'aac', 0, 'done', NULL,
   'asr-test/cpu-int8', 'gh-2', '2026-01-10T09:10:00.000000Z', 'inna-stacja',
   'fedcba9876543210fedcba9876543210',
   '0.1.0', '0.2.0', '{"legacy_chunking_version": "1"}');

-- segments --------------------------------------------------------------------------------

INSERT INTO segments (id, recording_id, idx, start_s, end_s, text, words_json) VALUES
  (1, 2, 0, 0.0, 4.5, 'Zażółć gęślą jaźń.', '[["Zażółć", 0.0, 1.0, 0.9]]'),
  (2, 2, 1, 4.5, 9.0, 'Druga wypowiedź o łodzi.', NULL),
  (3, 3, 0, 0.0, 30.0, 'Pierwszy fragment o gęstości.', '[]'),
  (4, 3, 1, 30.0, 60.0, 'Drugi fragment o źródłach.', NULL),
  (5, 3, 2, 60.0, 95.0, 'Trzeci fragment o łączeniu.', NULL),
  (6, 4, 0, 0.0, 12.5, 'Urwane zdanie przed błędem.', NULL),
  (7, 6, 0, 0.0, 20.0, 'Krótka wypowiedź o żółwiu.', NULL);

-- chunks, FTS rows (external content, written explicitly) and vectors ----------------------

INSERT INTO chunks (id, recording_id, idx, start_s, end_s, seg_from, seg_to, text, text_stem)
VALUES
  (1, 3, 0, 0.0, 60.0, 0, 1,
   'Pierwszy fragment o gęstości. Drugi fragment o źródłach.', 'gęstość źródło'),
  (2, 3, 1, 30.0, 95.0, 1, 2,
   'Drugi fragment o źródłach. Trzeci fragment o łączeniu.', 'źródło łączenie'),
  (3, 6, 0, 0.0, 20.0, 0, 0, 'Krótka wypowiedź o żółwiu.', 'krótki wypowiedź żółw');

INSERT INTO chunks_fts (rowid, text_stem) SELECT id, text_stem FROM chunks ORDER BY id;

INSERT INTO chunks_vec (chunk_id, session_id, embedding)
SELECT c.id, r.session_id, vec_f32((
  WITH RECURSIVE i(n) AS (SELECT 0 UNION ALL SELECT n + 1 FROM i WHERE n < 1023)
  SELECT '[' || group_concat(((n * 7 + c.id) % 13 + 1) / 13.0, ',') || ']' FROM i
))
FROM chunks c JOIN recordings r ON r.id = c.recording_id
ORDER BY c.id;
