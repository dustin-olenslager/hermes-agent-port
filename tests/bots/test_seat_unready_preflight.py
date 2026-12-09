"""A DM addressed to a seat that cannot answer is refused before admission.

The defect this locks down: a seat with no ``model`` block (or no key for its provider) accepted the
DM, ran the turn, and the failure copy — "Your request was not processed. Send it again" — was written
into the TARGET seat's store as an assistant row. The sender read an instruction where a failure
belonged, and that store then contained a row claiming the seat had answered.

The negative control is the point of this file: refusing while still writing anything into the target
store has fixed nothing, so the unready case asserts the target's ``state.db`` is byte-identical
afterwards and the payload is still on the sender's side.

Every arm drives the real entry points (``_run_delivery`` / ``_start_delivery``) with the admission
step stubbed out. Stubbing admission is what makes the test able to fail: if the preflight is removed,
the stub is reached and the assertion "admission never ran" fails loudly.
"""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from bots import dm_delivery as dm
from bots import seat_readiness as readiness


def _seat(root: Path, name: str, *, config: str | None, env: str = "", db_rows: int = 0) -> Path:
    """A seat home, with an optional ``config.yaml``, ``.env`` and a seeded ``state.db``."""
    home = root / "profiles" / name
    home.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (home / "config.yaml").write_text(config, encoding="utf-8")
    if env:
        (home / ".env").write_text(env, encoding="utf-8")
    if db_rows:
        _seed_state_db(home / "state.db", db_rows)
    return home


def _seed_state_db(path: Path, rows: int) -> None:
    con = sqlite3.connect(path)
    try:
        con.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, role TEXT, content TEXT)")
        con.executemany("INSERT INTO messages (role, content) VALUES ('assistant', ?)",
                        [(f"seeded reply {i}",) for i in range(rows)])
        con.commit()
    finally:
        con.close()


def _db_fingerprint(home: Path) -> tuple[int, str] | None:
    """(row count, sha256) of the seat store — the two things a stray write would change."""
    path = home / "state.db"
    if not path.exists():
        return None
    if path.stat().st_size == 0:
        return (0, "")
    con = sqlite3.connect(path)
    try:
        count = con.execute("SELECT count(*) FROM messages").fetchone()[0]
    finally:
        con.close()
    return (count, hashlib.sha256(path.read_bytes()).hexdigest())


READY_CONFIG = "model:\n  default: test-model\n  provider: ollama-cloud\n"
READY_ENV = "OLLAMA_API_KEY=test-key\n"
NO_PROVIDER_CONFIG = "model:\n  default: test-model\n"
NO_KEY_CONFIG = "model:\n  default: test-model\n  provider: ollama-cloud\n"
EMPTY_CONFIG = "model:\n  provider: ollama-cloud\n"


@pytest.fixture()
def dm_home(tmp_path, monkeypatch):
    """Route the DM payload cache into the test tree so a retained file is observable."""
    monkeypatch.setattr(dm, "_dm_dir", lambda: tmp_path / "dm-cache")
    (tmp_path / "dm-cache").mkdir(parents=True, exist_ok=True)
    return tmp_path


@pytest.fixture()
def admission_spy(monkeypatch):
    """Record whether admission ran; a preflight must make it unreachable for an unready seat."""
    calls = []

    def _spy(profile_home, dm_file, author=None):
        calls.append((profile_home, dm_file))

    monkeypatch.setattr(dm, "_admit_live_dm", _spy)
    return calls


class TestReadinessPredicate:
    def test_ready_seat_passes(self, tmp_path):
        home = _seat(tmp_path, "good", config=READY_CONFIG, env=READY_ENV)
        assert readiness.unready_reason(home) is None

    def test_missing_model_block_is_named(self, tmp_path):
        home = _seat(tmp_path, "bare", config="other: 1\n")
        assert "no model.default" in (readiness.unready_reason(home) or "")

    def test_missing_provider_is_named(self, tmp_path):
        home = _seat(tmp_path, "noprov", config=NO_PROVIDER_CONFIG, env=READY_ENV)
        assert "no model.provider" in (readiness.unready_reason(home) or "")

    def test_missing_key_names_the_variable_and_the_seat_env(self, tmp_path):
        home = _seat(tmp_path, "nokey", config=NO_KEY_CONFIG)
        reason = readiness.unready_reason(home) or ""
        assert "OLLAMA_API_KEY" in reason and str(home / ".env") in reason

    def test_missing_config_file_is_named(self, tmp_path):
        home = _seat(tmp_path, "nocfg", config=None)
        assert "no readable config.yaml" in (readiness.unready_reason(home) or "")

    def test_unknown_provider_is_a_finding(self, tmp_path):
        home = _seat(tmp_path, "odd", config="model:\n  default: m\n  provider: made-up-provider\n")
        assert "not a known provider" in (readiness.unready_reason(home) or "")

    def test_nested_alias_provider_does_not_override_model_provider(self, tmp_path):
        """The two-space trap: an alias block nested deeper must not answer for ``model.provider``."""
        config = READY_CONFIG + "  aliases:\n    standardcompute:\n      provider: custom\n"
        home = _seat(tmp_path, "aliasy", config=config, env=READY_ENV)
        assert readiness.unready_reason(home) is None
        assert readiness.model_block(config) == ("test-model", "ollama-cloud")

    def test_named_seat_inherits_the_root_env(self, tmp_path):
        _seat(tmp_path, "root-seat", config=None)
        (tmp_path / ".env").write_text(READY_ENV, encoding="utf-8")
        home = _seat(tmp_path, "inherits", config=NO_KEY_CONFIG)
        assert readiness.unready_reason(home) is None

    def test_root_profile_does_not_inherit_its_own_env_from_a_parent(self, tmp_path):
        (tmp_path / ".env").write_text(READY_ENV, encoding="utf-8")
        home = tmp_path / "root-profile"
        home.mkdir()
        (home / "config.yaml").write_text(NO_KEY_CONFIG, encoding="utf-8")
        assert "OLLAMA_API_KEY" in (readiness.unready_reason(home) or "")

    def test_sign_in_provider_is_not_refused_for_a_missing_env_var(self, tmp_path):
        """A provider authenticated by sign-in holds a grant, not an env var: pass it through."""
        home = _seat(tmp_path, "signedin", config="model:\n  default: m\n  provider: openai-codex\n")
        assert readiness.unready_reason(home) is None


class TestRefusalPayload:
    def test_shape_and_named_seat(self, tmp_path):
        home = _seat(tmp_path, "producer", config=EMPTY_CONFIG)
        payload = readiness.refusal(home, "config.yaml sets no model.default", evidence_file="/tmp/x")
        assert payload["status"] == "failed"
        assert payload["reason"] == "seat_unready"
        assert payload["seat"] == "producer"
        assert payload["error"].startswith("producer: ")
        assert payload["evidence_file"] == "/tmp/x"


class TestDeliveryIsRefusedBeforeAdmission:
    """The negative control, at the real entry point."""

    def test_unready_seat_refuses_and_the_target_store_gains_no_row(self, tmp_path, dm_home, admission_spy):
        home = _seat(tmp_path, "producer", config=EMPTY_CONFIG, db_rows=2)
        before = _db_fingerprint(home)
        dm_file = dm._write_dm_file("a request that must not be swallowed")

        rc = dm._run_delivery([], dm_file, stdin_file=False, profile_home=home)

        assert rc == 1
        assert admission_spy == [], "an unready seat's DM reached admission"
        assert _db_fingerprint(home) == before, "the target store changed on a refused delivery"

    def test_refusal_payload_is_the_one_a_sender_reads(self, tmp_path, dm_home, admission_spy, capsys):
        home = _seat(tmp_path, "producer", config=EMPTY_CONFIG)
        dm_file = dm._write_dm_file("payload")
        dm._run_delivery([], dm_file, stdin_file=False, profile_home=home)
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload["reason"] == "seat_unready"
        assert payload["seat"] == "producer"
        assert payload["evidence_file"] == dm_file
        assert "no model.default" in payload["error"]

    def test_payload_is_retained_for_a_retry(self, tmp_path, dm_home, admission_spy):
        """Transient-safe: a refused delivery keeps its bytes so it can be resent, never retyped."""
        home = _seat(tmp_path, "producer", config=NO_KEY_CONFIG)
        dm_file = dm._write_dm_file("retry me")
        dm._run_delivery([], dm_file, stdin_file=False, profile_home=home)
        assert Path(dm_file).exists(), "the payload was consumed by a refusal"
        assert Path(dm_file).read_text(encoding="utf-8-sig").strip() == "retry me"

    def test_ready_seat_still_reaches_admission(self, tmp_path, dm_home, admission_spy):
        """The other direction: a preflight that refuses good mail is worse than the bug."""
        home = _seat(tmp_path, "good", config=READY_CONFIG, env=READY_ENV)
        dm_file = dm._write_dm_file("hello")
        dm._run_delivery([], dm_file, stdin_file=False, profile_home=home)
        assert len(admission_spy) == 1, "a ready seat was refused"

    def test_a_pinned_intent_is_never_refused(self, tmp_path, dm_home, admission_spy):
        """An already-admitted delivery keeps its course; a config change must not strand queued mail."""
        home = _seat(tmp_path, "nokey", config=NO_KEY_CONFIG)
        dm_file = dm._write_dm_file("already queued")
        Path(dm._live_intent_file(dm_file)).write_text(json.dumps({"owner": {}}), encoding="utf-8")

        dm._run_delivery([], dm_file, stdin_file=False, profile_home=home)

        assert len(admission_spy) == 1, "a delivery pinned at the owner was refused on a config read"


class TestStartDeliveryRefusesWithoutSpawning:
    def test_unready_seat_returns_the_refusal_and_spawns_nothing(self, tmp_path, dm_home, admission_spy, monkeypatch):
        home = _seat(tmp_path, "producer", config=EMPTY_CONFIG, db_rows=1)
        before = _db_fingerprint(home)
        spawned = []
        monkeypatch.setattr(dm, "_spawn_delivery", lambda *a, **k: spawned.append(a) or "{}")

        result = json.loads(dm._start_delivery([], "content", "producer", stdin_file=False,
                                               task_id=None, agent=None, profile_home=home))

        assert result["reason"] == "seat_unready"
        assert result["seat"] == "producer"
        assert spawned == [], "a refused delivery was still spawned"
        assert admission_spy == []
        assert _db_fingerprint(home) == before
        assert Path(result["evidence_file"]).exists(), "the payload was dropped by the refusal"
