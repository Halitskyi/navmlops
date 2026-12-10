import os
import time
import tracemalloc
import numpy as np

from navmlops.drift_monitor.feature_extractor import FeatureExtractor
from navmlops.drift_monitor.metrics import DriftMetrics
from navmlops.buffer.ring_buffer import UncertaintyRingBuffer
from navmlops.orchestrator.pipeline import MLOpsPipeline
from navmlops.orchestrator.data_service import DataService
from navmlops.orchestrator.registry_policy import AutomationPolicyService
from navmlops.orchestrator.central_controller import CentralOrchestrator, DriftSimulator


def test_tc01_feature_extractor():
    extractor = FeatureExtractor()
    frame = np.random.randint(0, 256, size=(64, 64, 3), dtype=np.uint8)
    feats = extractor.extract(frame)
    assert feats.shape == (5,)
    assert not np.isnan(feats).any() and not np.isinf(feats).any()


def test_tc02_drift_metrics():
    rng = np.random.default_rng(42)
    ref = rng.normal(0.5, 0.1, size=500)
    same = rng.normal(0.5, 0.1, size=500)
    shifted = rng.normal(0.85, 0.1, size=500)

    dm = DriftMetrics()
    assert dm.calculate_psi(ref, same) < 0.20
    assert dm.calculate_psi(ref, shifted) > 0.20
    assert DriftMetrics.calculate_ks(ref, shifted) > 0.15


def test_tc03_ring_buffer_fifo(tmp_path):
    buf = UncertaintyRingBuffer(capacity=50)
    for i in range(65):
        buf.append(
            image=np.full((64, 64, 3), i, dtype=np.uint8),
            predicted_class=i % 10,
            confidence=0.4,
            uncertainty=0.85,
            features=np.zeros(5, dtype=np.float32),
        )
    assert len(buf) == 50
    saved_path = buf.save_to_disk(str(tmp_path))
    assert os.path.exists(saved_path)
    data = np.load(saved_path)
    assert len(data["images"]) == 50
    assert int(data["images"][0, 0, 0, 0]) == 15


def test_tc04_pipeline_state_machine(tmp_path):
    rng = np.random.default_rng(42)
    x_tr = rng.integers(50, 150, size=(60, 64, 64, 3), dtype=np.uint8)
    y_tr = rng.integers(0, 10, size=(60,), dtype=np.int64)

    orch = CentralOrchestrator(automation_level="A2", artifacts_dir=str(tmp_path))
    active = orch.run_initial_pipeline(x_tr[:40], y_tr[:40], x_tr[40:50], y_tr[40:50], x_tr[50:], y_tr[50:])

    pipeline = MLOpsPipeline(
        model_path=active["model_path"],
        reference_features_path=active["ref_features_path"],
        uncertainty_threshold=0.10,
        window_size=20,
        buffer_capacity=10,
    )
    pipeline.save_dir = str(tmp_path)

    states_seen = []
    for i in range(45):
        drifted = DriftSimulator.apply_drift(x_tr[i % 40], drift_type="brightness", severity=0.95, seed=i)
        res = pipeline.process_frame(drifted)
        states_seen.append(res["pipeline_state"])

    assert "STANDBY" in states_seen


def test_tc05_data_service_deduplication():
    ds = DataService()
    base = np.random.randint(0, 255, size=(10, 64, 64, 3), dtype=np.uint8)
    imgs = np.concatenate([base, base[:5]], axis=0)
    labels = np.arange(15) % 5
    clean_x, clean_y, idx = ds.deduplicate_phash(imgs, labels, tau_d=2)
    assert len(clean_x) == 10
    assert len(np.unique(idx)) == 10


def test_tc06_guard_conditions():
    policy = AutomationPolicyService(level="A2", delta_q=0.01)
    budget = {"max_size_mb": 2.0, "max_latency_ms": 15.0, "max_ram_mb": 512.0}
    cur = {"accuracy": 0.90, "size_mb": 0.4, "latency_ms": 3.0, "peak_ram_mb": 180.0}
    bad_acc = {"accuracy": 0.85, "size_mb": 0.4, "latency_ms": 3.0, "peak_ram_mb": 180.0}

    decision, reasons = policy.decide_deployment(bad_acc, cur, budget)
    assert decision == "REJECTED_BY_GUARD"
    assert len(reasons) >= 1


def test_tc07_full_cycle_and_performance_benchmark(tmp_path):
    """Інтеграційний тест повного циклу + замір продуктивності для підрозділу 3.6."""
    rng = np.random.default_rng(7)
    x = rng.integers(40, 180, size=(80, 64, 64, 3), dtype=np.uint8)
    y = rng.integers(0, 10, size=(80,), dtype=np.int64)

    orch = CentralOrchestrator(automation_level="A2", artifacts_dir=str(tmp_path))
    v1 = orch.run_initial_pipeline(x[:50], y[:50], x[50:65], y[50:65], x[65:], y[65:])

    extractor = FeatureExtractor()
    pipeline = MLOpsPipeline(
        model_path=v1["model_path"],
        reference_features_path=v1["ref_features_path"],
        window_size=50,
    )
    pipeline.save_dir = str(tmp_path)

    tracemalloc.start()
    feat_times, step_times = [], []
    for i in range(200):
        frame = x[i % len(x)]
        t0 = time.perf_counter()
        extractor.extract(frame)
        feat_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        pipeline.process_frame(frame)
        step_times.append((time.perf_counter() - t1) * 1000.0)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    npz_path = str(tmp_path / "drift_batch.npz")
    np.savez_compressed(
        npz_path,
        images=x[:15],
        predicted_class=y[:15],
        confidence=np.full(15, 0.45),
        uncertainty=np.full(15, 0.85),
        features=np.zeros((15, 5), dtype=np.float32),
        timestamps=np.arange(15, dtype=np.float64),
    )
    res = orch.handle_drift_event(npz_path, x[:50], y[:50], x[65:], y[65:])
    assert res["decision"] in ("DEPLOYED", "REJECTED_BY_GUARD")

    print("\n=== РЕАЛЬНІ ЗАМІРИ ДЛЯ ПІДРОЗДІЛУ 3.6 ===")
    print(f"Час вилучення ознак (медіана): {np.median(feat_times):.2f} мс")
    print(f"Час інференсу ONNX 1-thread:   {v1['metrics']['latency_ms']:.2f} мс")
    print(f"Сумарний цикл обробки кадру:   {np.median(step_times):.2f} мс")
    print(f"Розмір моделі INT8 ONNX:       {v1['metrics']['size_mb']:.3f} МБ")
    print(f"Пікова пам'ять процесу (RAM):  {v1['metrics']['peak_ram_mb']:.1f} МБ")