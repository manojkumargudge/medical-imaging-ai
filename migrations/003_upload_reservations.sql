-- Persist the allocation before calling Orthanc so a retry can reuse its study UIDs.
CREATE TABLE upload_reservations (
    sha256 TEXT PRIMARY KEY,
    upload_id BIGINT UNIQUE NOT NULL
);

CREATE INDEX uploads_sha256_id ON uploads (sha256, id DESC);
