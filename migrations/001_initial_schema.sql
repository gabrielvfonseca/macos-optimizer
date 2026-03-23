-- 001_initial_schema.sql

CREATE TABLE IF NOT EXISTS snapshots (
    ts          REAL    PRIMARY KEY,
    ram_used_gb REAL    NOT NULL,
    ram_pct     REAL    NOT NULL,
    swap_used_gb REAL   NOT NULL,
    swap_pct    REAL    NOT NULL,
    cpu_pct     REAL    NOT NULL,
    cpu_freq_mhz REAL,
    disk_read_mb REAL,
    disk_write_mb REAL,
    net_sent_mb REAL,
    net_recv_mb REAL,
    processes   TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS actions_log (
    ts          REAL    PRIMARY KEY,
    action      TEXT    NOT NULL,
    context     TEXT    NOT NULL,
    approved    INTEGER NOT NULL,
    outcome     TEXT
);

CREATE INDEX IF NOT EXISTS idx_snapshots_ts ON snapshots(ts);
