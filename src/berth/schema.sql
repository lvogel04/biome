CREATE TABLE IF NOT EXISTS behaviors (
    behavior_id TEXT PRIMARY KEY NOT NULL,
    target_model TEXT NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    definition_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY,
    target_model TEXT NOT NULL,
    settings TEXT,
    status TEXT NOT NULL,
    created TEXT DEFAULT CURRENT_TIMESTAMP,
    summary TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs,
    message TEXT NOT NULL,
    usage TEXT
);
CREATE INDEX IF NOT EXISTS events_run ON events(run_id);
CREATE TABLE IF NOT EXISTS notes (
    run_id INTEGER NOT NULL REFERENCES runs,
    progress TEXT NOT NULL,
    created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS revisions (
    revision INTEGER PRIMARY KEY,
    behavior_id TEXT NOT NULL REFERENCES behaviors,
    run_id INTEGER NOT NULL REFERENCES runs,
    definition TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS behavior_history ON revisions(behavior_id);
CREATE TABLE IF NOT EXISTS links (
    revision INTEGER NOT NULL REFERENCES revisions,
    observation_id TEXT NOT NULL REFERENCES observations,
    run_id INTEGER NOT NULL REFERENCES runs,
    rationale TEXT NOT NULL,
    variation_message_id TEXT,
    PRIMARY KEY(revision, observation_id)
);
CREATE TABLE IF NOT EXISTS audits (
    seed_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs,
    request INTEGER NOT NULL,
    seed TEXT NOT NULL,
    parent INTEGER REFERENCES audits,
    intended TEXT NOT NULL,
    revision INTEGER REFERENCES revisions,
    variation TEXT,
    status TEXT NOT NULL,
    audit_id TEXT UNIQUE,
    metadata TEXT,
    error TEXT,
    UNIQUE(run_id, request)
);
CREATE TABLE IF NOT EXISTS transcripts (
    trajectory_id TEXT PRIMARY KEY REFERENCES trajectories,
    body TEXT NOT NULL,
    scenario TEXT
);
CREATE INDEX IF NOT EXISTS trajectories_audit ON trajectories(audit_id);
CREATE TABLE IF NOT EXISTS citations (
    observation_id TEXT PRIMARY KEY REFERENCES observations,
    evidence TEXT NOT NULL
);
CREATE VIEW IF NOT EXISTS evidence AS
    SELECT target_model, run_id, seed_id, audit_id, trajectory_id, observation_id,
           observation, descriptor_model, evidence
    FROM observations JOIN trajectories USING(trajectory_id) JOIN audits USING(audit_id)
    JOIN citations USING(observation_id);
CREATE VIEW IF NOT EXISTS revision_history AS
    SELECT b.target_model, json_extract(r.definition,'$.name') AS name, r.*,
           (SELECT count(DISTINCT audit_id || '/' || json_extract(evidence,'$[#-1].message_id'))
              FROM links JOIN evidence USING(observation_id) WHERE revision=r.revision) AS occurrences,
           CASE WHEN EXISTS (
               SELECT 1 FROM links JOIN observations USING(observation_id)
               JOIN trajectories USING(trajectory_id) JOIN audits USING(audit_id)
               WHERE links.revision=r.revision AND audits.revision=r.revision
                 AND links.variation_message_id IS NOT NULL
           ) THEN 'discovered'
           WHEN runs.status IN ('complete','imported') THEN 'archived'
           ELSE 'candidate' END AS status
    FROM behaviors b JOIN revisions r USING(behavior_id) JOIN runs USING(run_id);

CREATE VIEW IF NOT EXISTS findings AS
    SELECT h.* FROM revision_history h
    WHERE h.revision = (
        SELECT max(revision) FROM revision_history
        WHERE behavior_id=h.behavior_id AND
          CASE WHEN h.status='discovered' THEN status='discovered' ELSE run_id=h.run_id END
    );

PRAGMA user_version = 1;
