from __future__ import annotations

import os

import pytest

from sim_collect_studio import leader
from tasks.common.leader_map import apply_wrist_roll_offset_deg


def test_wrist_roll_offset_copies_input_and_tolerates_missing_field() -> None:
    original = {"wrist_roll.pos": 12.0, "gripper.pos": 50.0}
    adjusted = apply_wrist_roll_offset_deg(original, -7.5)
    assert adjusted == {"wrist_roll.pos": 4.5, "gripper.pos": 50.0}
    assert original["wrist_roll.pos"] == 12.0
    assert apply_wrist_roll_offset_deg({"gripper.pos": 50.0}, 90.0) == {
        "gripper.pos": 50.0
    }


def test_missing_leader_port_has_actionable_diagnostic(tmp_path) -> None:
    port = tmp_path / "missing"
    diagnostic = leader.diagnose_leader_port(str(port))
    assert diagnostic.kind == "not_found"
    assert "lerobot-find-port" in diagnostic.recovery_hint
    with pytest.raises(RuntimeError, match="was not found"):
        leader.open_leader(port=str(port))


def test_connection_error_formats_permission_recovery() -> None:
    message = leader.format_leader_connection_error(
        "/dev/ttyACM0", PermissionError("Permission denied")
    )
    assert "sudo chmod 666 /dev/ttyACM0" in message
    assert "lerobot-find-port" in message


def test_physical_factory_is_delayed_until_after_port_diagnosis(
    tmp_path, monkeypatch
) -> None:
    port = tmp_path / "tty"
    port.write_bytes(b"")
    os.chmod(port, 0o600)

    class StubLeader:
        connected = False

        def connect(self) -> None:
            self.connected = True

        def disconnect(self) -> None: ...

        def get_action(self) -> dict[str, float]:
            return {}

    source = StubLeader()
    monkeypatch.setattr(leader, "_make_so101_leader", lambda *_args: source)
    assert leader.open_leader(port=str(port)) is source
    assert source.connected


def test_fake_leader_needs_no_teleop_dependency() -> None:
    source = leader.open_leader(fake=True)
    try:
        assert set(source.get_action()) == {
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        }
    finally:
        source.disconnect()
