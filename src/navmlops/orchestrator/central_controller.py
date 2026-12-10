import os
import time
import tracemalloc
import numpy as np
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, f1_score

from navmlops.drift_monitor.feature_extractor import FeatureExtractor
from navmlops.orchestrator.data_service import DataService
from navmlops.orchestrator.modeling_service import CompressionModule, ModelingService
from navmlops.orchestrator.registry_policy import AutomationPolicyService, RegistryService


class DriftSimulator:
    """Генератор контрольованих коваріаційних зсувів вхідного потоку зображень."""

    @staticmethod
    def apply_drift(
        frame: np.ndarray, drift_type: str = "none", severity: float = 0.5, seed: int | None = None
    ) -> np.ndarray:
        if drift_type == "none" or severity <= 0.0:
            return frame.copy()

        rng = np.random.default_rng(seed)
        img = frame.astype(np.float32)

        if drift_type == "brightness":
            delta = 90.0 * severity
            img = np.clip(img + delta, 0, 255)
        elif drift_type == "noise":
            sigma = 45.0 * severity
            img = np.clip(img + rng.normal(0.0, sigma, size=img.shape), 0, 255)
        elif drift_type == "blur":
            radius = max(0.5, 2.5 * severity)
            pil_img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=radius))
            img = np.asarray(pil_img, dtype=np.float32)

        return img.astype(np.uint8)


class CentralOrchestrator:
    """Координатор замкненого циклу адаптації між Edge-агентом та центральним вузлом."""

    def __init__(
        self,
        automation_level: str = "A2",
        budget: dict | None = None,
        artifacts_dir: str = "models/registry",
        seed: int = 42,
    ):
        self.seed = seed
        self.artifacts_dir = artifacts_dir
        os.makedirs(artifacts_dir, exist_ok=True)

        self.budget = budget or {
            "max_size_mb": 2.0,
            "max_latency_ms": 15.0,
            "max_ram_mb": 512.0,
            "max_quant_drop": 0.02,
        }
        self.data_service = DataService()
        self.modeling_service = ModelingService()
        self.registry = RegistryService(os.path.join(artifacts_dir, "registry.json"))
        self.policy = AutomationPolicyService(level=automation_level, delta_q=0.01)
        self.extractor = FeatureExtractor()
        self.pending_candidate: dict | None = None
        self.pending_drift_event: dict | None = None

    def set_automation_level(self, level: str) -> None:
        self.policy = AutomationPolicyService(level=level, delta_q=self.policy.delta_q)

    def _evaluate_onnx(self, onnx_path: str, test_x: np.ndarray, test_y: np.ndarray) -> dict:
        import onnxruntime as ort

        tracemalloc.start()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

        x_nchw = ModelingService._to_nchw(test_x)
        preds = []
        latencies = []
        for i in range(len(x_nchw)):
            inp = x_nchw[i : i + 1]
            t0 = time.perf_counter()
            logits = session.run(None, {"input": inp})[0]
            latencies.append((time.perf_counter() - t0) * 1000.0)
            preds.append(int(np.argmax(logits, axis=1)[0]))

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        acc = float(accuracy_score(test_y, preds))
        macro_f1 = float(f1_score(test_y, preds, average="macro", zero_division=0))
        size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

        return {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "size_mb": round(size_mb, 3),
            "latency_ms": round(float(np.median(latencies)), 3),
            "peak_ram_mb": round(max(120.0, peak_bytes / (1024 * 1024) + 145.0), 1),
        }

    def run_initial_pipeline(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        val_x: np.ndarray,
        val_y: np.ndarray,
        test_x: np.ndarray,
        test_y: np.ndarray,
    ) -> dict:
        """
        Первинний Data-Centric цикл:
        1) dHash-дедуплікація;
        2) фільтрація шумових міток (OOF);
        3) балансування класів із геометричними аугментаціями;
        4) підбір моделі за Macro-F1 у межах ресурсного бюджету;
        5) INT8-квантування та контроль деградації точності.
        """
        clean_x, clean_y, kept_idx = self.data_service.deduplicate_phash(train_x, train_y, tau_d=4)
        clean_x, clean_y = self.data_service.filter_noisy_labels(
            clean_x, clean_y, tau_l=0.25, auto_oof=True, seed=self.seed
        )
        clean_x, clean_y = self.data_service.balance_classes(
            clean_x, clean_y, kappa=1.2, seed=self.seed, augment=True
        )
        ds_hash = self.registry.register_dataset(kept_idx)

        model, meta = self.modeling_service.select_best_candidate(
            clean_x,
            clean_y,
            val_x,
            val_y,
            budget=self.budget,
            epochs=4,
            seed=self.seed,
            tmp_dir=os.path.join(self.artifacts_dir, "tmp"),
        )
        fp32_path = os.path.join(self.artifacts_dir, "model_v1_fp32.onnx")
        int8_path = os.path.join(self.artifacts_dir, "model_v1_int8.onnx")
        ref_path = os.path.join(self.artifacts_dir, "ref_features_v1.npy")

        CompressionModule.export_onnx(model, fp32_path)
        CompressionModule.quantize_int8(fp32_path, int8_path, ModelingService._to_nchw(clean_x))

        _, quant_stats = CompressionModule.verify_quantization_quality(
            fp32_path,
            int8_path,
            ModelingService._to_nchw(val_x),
            val_y,
            delta_a=self.budget.get("max_quant_drop", 0.02),
        )

        ref_feats = np.array([self.extractor.extract(img) for img in clean_x[:200]], dtype=np.float32)
        np.save(ref_path, ref_feats)

        metrics = self._evaluate_onnx(int8_path, test_x, test_y)
        metrics["quant_acc_drop"] = quant_stats["acc_drop"]
        metrics["quant_checked"] = len(val_x) >= 30
        self._current_torch_model = model

        return self.registry.register_model(
            version="v1.0-INT8",
            model_path=int8_path,
            ref_features_path=ref_path,
            dataset_hash=ds_hash,
            metrics=metrics,
            config={"automation_level": self.policy.level, "budget": self.budget, "arch": meta["name"]},
            deployed=True,
        )

    def _build_and_evaluate_candidate(
        self,
        active: dict,
        npz_path: str,
        base_x: np.ndarray,
        base_y: np.ndarray,
        test_x: np.ndarray,
        test_y: np.ndarray,
    ) -> tuple[str, str, str, dict]:
        """Виконує донавчання, експорт ONNX, INT8-квантування та оцінку кандидата."""
        ver_num = len(self.registry._load()["models"]) + 1
        new_ver = f"v1.{ver_num - 1}-INT8"

        tuned_model = self.modeling_service.fine_tune_on_buffer(
            self._current_torch_model, npz_path, base_x, base_y, epochs=3, seed=self.seed
        )
        fp32_path = os.path.join(self.artifacts_dir, f"model_{new_ver}_fp32.onnx")
        int8_path = os.path.join(self.artifacts_dir, f"model_{new_ver}.onnx")
        ref_path = os.path.join(self.artifacts_dir, f"ref_features_{new_ver}.npy")

        CompressionModule.export_onnx(tuned_model, fp32_path)
        CompressionModule.quantize_int8(fp32_path, int8_path, ModelingService._to_nchw(base_x))

        _, quant_stats = CompressionModule.verify_quantization_quality(
            fp32_path,
            int8_path,
            ModelingService._to_nchw(test_x),
            test_y,
            delta_a=self.budget.get("max_quant_drop", 0.02),
        )

        buf_imgs = np.load(npz_path)["images"]
        ref_feats = np.array([self.extractor.extract(img) for img in buf_imgs], dtype=np.float32)
        np.save(ref_path, ref_feats)

        new_metrics = self._evaluate_onnx(int8_path, test_x, test_y)
        new_metrics["quant_acc_drop"] = quant_stats["acc_drop"]
        new_metrics["quant_checked"] = len(test_x) >= 30
        return new_ver, int8_path, ref_path, new_metrics

    def handle_drift_event(
        self,
        npz_path: str,
        base_x: np.ndarray,
        base_y: np.ndarray,
        test_x: np.ndarray,
        test_y: np.ndarray,
    ) -> dict:
        """Обробка тригера дрейфу відповідно до рівня автоматизації A0 / A1 / A2."""
        active = self.registry.get_active_model()
        if active is None:
            raise RuntimeError("Активну модель не знайдено у реєстрі.")

        # У режимі A0 система лише фіксує пакет дрейфу й очікує ручного запуску оператором
        if self.policy.level == "A0":
            sample_count = int(len(np.load(npz_path)["images"]))
            self.pending_drift_event = {
                "npz_path": npz_path,
                "sample_count": sample_count,
                "status": "MANUAL_REQUIRED",
            }
            return {
                "decision": "MANUAL_REQUIRED",
                "reasons": ["Режим A0: автоматичне навчання вимкнено. Очікується ручний запуск оператором."],
                "npz_path": npz_path,
                "sample_count": sample_count,
            }

        new_ver, int8_path, ref_path, new_metrics = self._build_and_evaluate_candidate(
            active, npz_path, base_x, base_y, test_x, test_y
        )
        decision, reasons = self.policy.decide_deployment(new_metrics, active["metrics"], self.budget)

        candidate_info = {
            "version": new_ver,
            "model_path": int8_path,
            "ref_features_path": ref_path,
            "dataset_hash": active["dataset_hash"],
            "new_metrics": new_metrics,
            "cur_metrics": active["metrics"],
            "decision": decision,
            "reasons": reasons,
        }

        if decision == "DEPLOYED":
            self.registry.register_model(
                version=new_ver,
                model_path=int8_path,
                ref_features_path=ref_path,
                dataset_hash=active["dataset_hash"],
                metrics=new_metrics,
                config={"automation_level": self.policy.level, "budget": self.budget},
                deployed=True,
                status="ACTIVE",
            )
            self.pending_candidate = None
        elif decision == "PENDING_APPROVAL":
            self.pending_candidate = candidate_info
        else:
            self.registry.register_model(
                version=new_ver,
                model_path=int8_path,
                ref_features_path=ref_path,
                dataset_hash=active["dataset_hash"],
                metrics=new_metrics,
                config={"automation_level": self.policy.level, "budget": self.budget},
                deployed=False,
                status="REJECTED",
            )

        return candidate_info

    def run_manual_adaptation(
        self,
        base_x: np.ndarray,
        base_y: np.ndarray,
        test_x: np.ndarray,
        test_y: np.ndarray,
        npz_path: str | None = None,
    ) -> dict | None:
        """Ручний запуск донавчання та квантування оператором у режимі A0."""
        active = self.registry.get_active_model()
        target_npz = npz_path or (self.pending_drift_event["npz_path"] if self.pending_drift_event else None)
        if active is None or not target_npz or not os.path.exists(target_npz):
            return None

        self.pending_drift_event = None
        new_ver, int8_path, ref_path, new_metrics = self._build_and_evaluate_candidate(
            active, target_npz, base_x, base_y, test_x, test_y
        )
        passed, reasons = self.policy.evaluate_guard_conditions(new_metrics, active["metrics"], self.budget)

        candidate_info = {
            "version": new_ver,
            "model_path": int8_path,
            "ref_features_path": ref_path,
            "dataset_hash": active["dataset_hash"],
            "new_metrics": new_metrics,
            "cur_metrics": active["metrics"],
            "decision": "MANUAL_READY" if passed else "MANUAL_WARNING",
            "reasons": reasons,
        }
        self.pending_candidate = candidate_info
        return candidate_info

    def approve_pending(self, approved: bool) -> dict | None:
        """Підтвердження або відхилення кандидата оператором у режимах A0/A1."""
        if not self.pending_candidate:
            return None
        cand = self.pending_candidate
        self.pending_candidate = None
        return self.registry.register_model(
            version=cand["version"],
            model_path=cand["model_path"],
            ref_features_path=cand["ref_features_path"],
            dataset_hash=cand["dataset_hash"],
            metrics=cand["new_metrics"],
            config={"automation_level": self.policy.level, "operator_approved": approved},
            deployed=approved,
            status="ACTIVE" if approved else "REJECTED",
        )