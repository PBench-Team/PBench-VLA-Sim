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
        self.batches: list[list[dict]] = []
        self.events: list[str] = []
        self.fail_batch = False
        self.batch_delay = 0.03

    def request(self, message_type: str, payload: dict | None = None) -> dict:
        payload = dict(payload or {})
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            self.sessions.append(payload["session_id"])
            self.events.append(message_type)
        time.sleep(self.batch_delay)
        with self.lock:
            self.active -= 1
        return {"message_type": message_type, "timing": {"model_inference_ms": 1.0}}

    def request_batch(self, payloads: list[dict]) -> list[dict]:
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            self.batches.append([dict(payload) for payload in payloads])
            self.events.append("infer_batch")
        time.sleep(self.batch_delay)
        with self.lock:
            self.active -= 1
        if self.fail_batch:
            raise RuntimeError("batch failed")
        return [
            {
                "session_id": payload["session_id"],
                "inference_seed": payload.get("inference_seed"),
                "image": (payload.get("images") or {}).get("wrist", b"").decode(),
                "timing": {"model_inference_ms": 2.0},
            }
            for payload in payloads
        ]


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


def test_broker_batches_concurrent_requests_and_preserves_fields() -> None:
    supervisor = TrackingSupervisor()
    broker = InferenceBroker(
        supervisor,
        inference_batch_size=4,
        inference_batch_wait_ms=50,
    )
    broker.start()
    clients = [
        InferenceBrokerClient(broker.path, broker.token, f"control-{index}", timeout=5)
        for index in range(4)
    ]
    barrier = threading.Barrier(5)
    try:
        def request(index: int) -> dict:
            barrier.wait()
            return clients[index].request(
                "infer",
                {
                    "images": {"wrist": f"image-{index}".encode()},
                    "inference_seed": 100 + index,
                },
            )

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(request, index) for index in range(4)]
            barrier.wait()
            results = [future.result() for future in futures]

        assert len(supervisor.batches) == 1
        batch = supervisor.batches[0]
        assert {item["session_id"] for item in batch} == {
            f"control-{index}" for index in range(4)
        }
        assert {item["inference_seed"] for item in batch} == set(range(100, 104))
        for result in results:
            index = int(result["session_id"].split("-")[-1])
            assert result["inference_seed"] == 100 + index
            assert result["image"] == f"image-{index}"
            assert result["timing"]["inference_batch_size_actual"] == 4
            assert result["timing"]["inference_batch_size_fixed"] == 4
    finally:
        for client in clients:
            client.close()
        broker.close()


def test_broker_dispatches_partial_batch_after_window() -> None:
    supervisor = TrackingSupervisor()
    broker = InferenceBroker(
        supervisor,
        inference_batch_size=4,
        inference_batch_wait_ms=20,
    )
    broker.start()
    try:
        with InferenceBrokerClient(
            broker.path, broker.token, "control-a", timeout=5
        ) as client:
            started = time.perf_counter()
            result = client.request("infer", {"inference_seed": 1})
            elapsed_ms = (time.perf_counter() - started) * 1000
        assert len(supervisor.batches) == 1
        assert len(supervisor.batches[0]) == 1
        assert elapsed_ms >= 15
        assert result["timing"]["broker_batch_wait_ms"] >= 15
        assert result["timing"]["inference_batch_size_actual"] == 1
        assert result["timing"]["inference_batch_size_fixed"] == 4
    finally:
        broker.close()


def test_broker_propagates_batch_failure_to_every_request() -> None:
    supervisor = TrackingSupervisor()
    supervisor.fail_batch = True
    broker = InferenceBroker(
        supervisor,
        inference_batch_size=2,
        inference_batch_wait_ms=50,
    )
    broker.start()
    clients = [
        InferenceBrokerClient(broker.path, broker.token, f"control-{index}", timeout=5)
        for index in range(2)
    ]
    barrier = threading.Barrier(3)
    try:
        def request(client: InferenceBrokerClient) -> None:
            barrier.wait()
            client.request("infer")

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(request, client) for client in clients]
            barrier.wait()
            for future in futures:
                try:
                    future.result()
                except RuntimeError as error:
                    assert "batch failed" in str(error)
                else:
                    raise AssertionError("batch error was not propagated")
        assert len(supervisor.batches) == 1
    finally:
        for client in clients:
            client.close()
        broker.close()


def test_broker_reset_precedes_same_client_infer() -> None:
    supervisor = TrackingSupervisor()
    broker = InferenceBroker(
        supervisor,
        inference_batch_size=2,
        inference_batch_wait_ms=0,
    )
    broker.start()
    try:
        with InferenceBrokerClient(
            broker.path, broker.token, "control-a", timeout=5
        ) as client:
            client.request("reset", {"episode_id": "episode-a"})
            client.request("infer", {"inference_seed": 1})
        assert supervisor.events == ["reset", "infer_batch"]
    finally:
        broker.close()


def test_broker_does_not_add_window_after_request_already_queued() -> None:
    supervisor = TrackingSupervisor()
    supervisor.batch_delay = 0.08
    broker = InferenceBroker(
        supervisor,
        inference_batch_size=2,
        inference_batch_wait_ms=30,
    )
    broker.start()
    clients = [
        InferenceBrokerClient(broker.path, broker.token, f"control-{index}", timeout=5)
        for index in range(3)
    ]
    barrier = threading.Barrier(3)
    try:
        def first_request(index: int) -> dict:
            barrier.wait()
            return clients[index].request("infer", {"inference_seed": index})

        with ThreadPoolExecutor(max_workers=3) as executor:
            first = [executor.submit(first_request, index) for index in range(2)]
            barrier.wait()
            deadline = time.monotonic() + 1
            while len(supervisor.batches) < 1 and time.monotonic() < deadline:
                time.sleep(0.001)
            third = executor.submit(
                clients[2].request,
                "infer",
                {"inference_seed": 2},
            )
            for future in first:
                future.result()
            result = third.result()

        assert [len(batch) for batch in supervisor.batches] == [2, 1]
        assert result["timing"]["broker_queue_ms"] >= 50
        assert result["timing"]["broker_batch_wait_ms"] < 10
    finally:
        for client in clients:
            client.close()
        broker.close()


def test_broker_close_wakes_partial_batch() -> None:
    supervisor = TrackingSupervisor()
    broker = InferenceBroker(
        supervisor,
        inference_batch_size=4,
        inference_batch_wait_ms=5000,
    )
    broker.start()
    client = InferenceBrokerClient(
        broker.path,
        broker.token,
        "control-a",
        timeout=5,
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(client.request, "infer", {"inference_seed": 1})
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            with broker._batch_condition:
                if broker._pending:
                    break
            time.sleep(0.001)
        broker.close()
        try:
            future.result()
        except RuntimeError as error:
            assert "closing" in str(error)
        else:
            raise AssertionError("broker close did not wake the pending request")
    client.close()
