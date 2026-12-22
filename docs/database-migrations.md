# Database migrations

Stop the service and all database writers before upgrading. `scripts/migrate.sh upgrade` checks the configured database, backs up an existing database before changing its revision, and verifies the result. Normal service startup requires head. Use `scripts/start.sh --migrate` to opt into the same migration procedure.

New database: `scripts/migrate.sh upgrade`

Current revision: `scripts/migrate.sh current`. Application target: `scripts/migrate.sh head`.

History: `.venv/bin/python -m alembic history`

Create a migration: `.venv/bin/python -m alembic revision --autogenerate -m "migration description"`. Review every generated migration before applying it.

At production startup, FastAPI reads the database's current Alembic revision set and compares it with the revision heads in this checkout. A missing version table, an older revision, or an unknown/newer revision stops startup with an `upgrade head` hint. Startup only checks the version; it does not alter the schema. The install/start flow remains responsible for an explicit migration step after an operator has selected and backed up the intended database.

The app, repository and test engines use `configure_sqlite_engine()` for SQLite connections. It enables `PRAGMA foreign_keys=ON` and a 5 second `busy_timeout`; relationship writes are tested against actual foreign-key failures and rollback. Independent engines created by future modules must use this shared function. Alembic resolves expected heads dynamically using `ScriptDirectory.get_heads()`, so the application revision check does not hard-code a migration ID.

## Existing create_all database baseline

Keep a backup and compare the tables, columns, indexes and foreign keys against the schema at the specific revision being considered. A schema that matches an earlier revision needs an explicitly reviewed baseline at that revision before upgrading. Keep discrepant databases intact and review an upgrade or repair plan. See [deployment and restore steps](deployment-linux.md).
