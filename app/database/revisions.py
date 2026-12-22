from pathlib import Path

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy.ext.asyncio import AsyncEngine

ROOT = Path(__file__).resolve().parents[2]

def expected_heads() -> set[str]:
    config = Config(str(ROOT / 'alembic.ini'))
    config.set_main_option('script_location', str(ROOT / 'migrations'))
    return set(ScriptDirectory.from_config(config).get_heads())

async def assert_database_current(database_engine: AsyncEngine) -> None:
    async with database_engine.connect() as connection:
        current = await connection.run_sync(lambda sync: set(MigrationContext.configure(sync).get_current_heads()))
    expected = expected_heads()
    if current != expected:
        raise RuntimeError(f'Database revision mismatch: current={sorted(current)}, expected={sorted(expected)}; run python -m alembic upgrade head')
