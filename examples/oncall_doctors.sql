CREATE TABLE doctors (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    on_call INTEGER NOT NULL
);

-- @tx leave_shift_alice
BEGIN;
SELECT COUNT(*) FROM doctors WHERE on_call = 1;
UPDATE doctors SET on_call = 0 WHERE id = 1;
COMMIT;

-- @tx leave_shift_bob
BEGIN;
SELECT COUNT(*) FROM doctors WHERE on_call = 1;
UPDATE doctors SET on_call = 0 WHERE id = 2;
COMMIT;
