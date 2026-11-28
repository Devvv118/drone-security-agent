import pytest

from drone_agent import synthetic
from drone_agent.db import SecurityDB
from drone_agent.pipeline import SecurityPipeline


@pytest.fixture(scope="session")
def scenario():
    """Default synthetic day: (telemetry, frames)."""
    return synthetic.generate_scenario()


@pytest.fixture
def loaded_db(scenario):
    """In-memory DB with the default day fully processed."""
    tel, frames = scenario
    db = SecurityDB(":memory:")
    SecurityPipeline(db).run(tel, frames)
    yield db
    db.close()
