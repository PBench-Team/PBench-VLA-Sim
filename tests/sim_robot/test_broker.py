from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from so101_sim_robot.runtime.broker import InferenceBroker, InferenceBrokerClient


class TrackingSupervisor:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.maximum_active = 0
        self.sessions: list[str] = []

    def request(self, message_type: str, payload: dict | None = None) -> dict:
        payload = dict(payload or {})
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            self.sessions.append(payload["session_id"])
        time.sleep(0.03)
        with self.lock:
            self.active -= 1
        return {"message_type": message_type, "timing": {"model_inference_ms": 1.0}}


def test_broker_routes_sessions_and_serializes_requests() -> None:
    supervisor = TrackingSupervisor()
    broker = InferenceBroker(supervisor)
    path = broker.path
    broker.start()
    try:
        def request(session_id: str) -> dict:
            with InferenceBrokerClient(
                broker.path,
                broker.token,
                session_id,
                timeout=5,
            ) as client:
                return client.request("infer", {"images": {"wrist": b"image"}})

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(request, ("control-a", "control-b")))
        assert supervisor.maximum_active == 1
        assert set(supervisor.sessions) == {"control-a", "control-b"}
        assert all(result["timing"]["broker_queue_ms"] >= 0 for result in results)
        assert all(result["timing"]["broker_worker_round_trip_ms"] > 0 for result in results)
        assert broker.errors == []
    finally:
        broker.close()
    assert not path.exists()
