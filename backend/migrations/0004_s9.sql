-- Session 9's class activities (Who's Pointing at This Row?, Be the Storage, Smell Heatmap,
-- Which Layer?). One row of shared state per activity: the round, the step the host is on,
-- the host's JSON data, and a version that goes up on every write so readers know when
-- to re-read the moves.
CREATE TABLE s9_state (
  activity TEXT PRIMARY KEY,
  round INTEGER NOT NULL,
  step INTEGER NOT NULL,
  data TEXT NOT NULL,
  version INTEGER NOT NULL
);
INSERT INTO s9_state (activity, round, step, data, version) VALUES
  ('rows', 1, 0, '{}', 0),
  ('storage', 1, 0, '{}', 0),
  ('smells', 1, 0, '{}', 0),
  ('layers', 1, 0, '{}', 0);

-- One row per player per kind of move in a round: joining, a vote, a tap, a tag on a line.
-- A second move of the same kind replaces the first. Rows older than six hours are
-- deleted when the host starts a new round.
CREATE TABLE s9_moves (
  activity TEXT NOT NULL,
  round INTEGER NOT NULL,
  player TEXT NOT NULL,
  kind TEXT NOT NULL,
  value TEXT NOT NULL,
  time INTEGER NOT NULL,
  PRIMARY KEY (activity, round, player, kind)
);
