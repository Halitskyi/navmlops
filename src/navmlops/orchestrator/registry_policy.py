import hashlib
import json
import os
from datetime import datetime, timezone
import numpy as np


class RegistryService:
    """Централізований реєстр версій вибірок, моделей і метрик експериментів."""

    def __init__(self, registry_path: str = "artifacts/registry.json"):
        self.registry_path = registry_path
        os.makedirs(os.path.dirname(registry_path) or ".", exist_ok=True)
        if not os.path.exists(registry_path):
            self._save({"active_version": None, "models": []})

    def _load(self) -> dict:
        with open(self.registry_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict) -> None:
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def register_dataset(indices: np.ndarray) -> str:
        """Обчислення SHA-256 хешу індексів навчальної вибірки для відтворюваності."""
        return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()[:16]

    def register_model(
        self,
        version: str,
        model_path: str,
        ref_features_path: str,
        dataset_hash: str,
        metrics: dict,
        config: dict,
        deployed: bool = False,
        status: str | None = None,
    ) -> dict:
        data = self._load()
        resolved_status = status if status is not None else ("ACTIVE" if deployed else "REJECTED")
        is_active = resolved_status == "ACTIVE"

        entry = {
            "version": version,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_path": model_path,
            "ref_features_path": ref_features_path,
            "dataset_hash": dataset_hash,
            "metrics": metrics,
            "config": config,
            "status": resolved_status,
        }
        if is_active:
            for m in data["models"]:
                if m["status"] == "ACTIVE":
                    m["status"] = "ARCHIVED"
            data["active_version"] = version

        data["models"].append(entry)
        self._save(data)
        return entry

    def activate_model(self, version: str) -> dict | None:
        """Ручна активація зареєстрованої моделі-кандидата (режим A0/A1)."""
        data = self._load()
        target = None
        for m in data["models"]:
            if m["version"] == version:
                target = m
                break
        if target is None:
            return None

        for m in data["models"]:
            if m["status"] == "ACTIVE":
                m["status"] = "ARCHIVED"

        target["status"] = "ACTIVE"
        data["active_version"] = target["version"]
        self._save(data)
        return target

    def get_active_model(self) -> dict | None:
        data = self._load()
        active_ver = data.get("active_version")
        for m in reversed(data["models"]):
            if m["version"] == active_ver:
                return m
        return None

    def rollback_to_previous(self) -> dict | None:
        """Відкат активної моделі до попередньої стабільної версії."""
        data = self._load()
        archived = [m for m in data["models"] if m["status"] == "ARCHIVED"]
        if not archived:
            return None

        target = archived[-1]
        for m in data["models"]:
            if m["status"] == "ACTIVE":
                m["status"] = "ROLLED_BACK"
        target["status"] = "ACTIVE"
        data["active_version"] = target["version"]
        self._save(data)
        return target


class AutomationPolicyService:
    """Керування рівнями автоматизації (A0, A1, A2) та перевірка захисних умов."""

    def __init__(self, level: str = "A2", delta_q: float = 0.01):
        if level not in ("A0", "A1", "A2"):
            raise ValueError("Рівень автоматизації має бути A0, A1 або A2.")
        self.level = level
        self.delta_q = delta_q

    def evaluate_guard_conditions(
        self, new_metrics: dict, cur_metrics: dict, budget: dict
    ) -> tuple[bool, list[str]]:
        """Перевірка захисних умов за якістю, втратою при квантуванні та ресурсним бюджетом."""
        reasons = []
        q_new = new_metrics.get("accuracy", 0.0)
        q_cur = cur_metrics.get("accuracy", 0.0)

        if q_new < (q_cur - self.delta_q):
            reasons.append(f"Деградація Accuracy: {q_new:.4f} < {q_cur - self.delta_q:.4f}")

        if "macro_f1" in new_metrics and "macro_f1" in cur_metrics:
            f1_new = new_metrics["macro_f1"]
            f1_cur = cur_metrics["macro_f1"]
            if f1_new < (f1_cur - self.delta_q):
                reasons.append(f"Деградація Macro-F1: {f1_new:.4f} < {f1_cur - self.delta_q:.4f}")

        if new_metrics.get("quant_checked", False):
            max_drop = budget.get("max_quant_drop", 0.02)
            if new_metrics.get("quant_acc_drop", 0.0) > max_drop:
                reasons.append(
                    f"Втрата точності при INT8-квантуванні: {new_metrics['quant_acc_drop']:.4f} > {max_drop:.4f}"
                )

        if new_metrics.get("size_mb", 0.0) > budget.get("max_size_mb", 2.0):
            reasons.append(f"Перевищено розмір моделі: {new_metrics['size_mb']} МБ")
        if new_metrics.get("latency_ms", 0.0) > budget.get("max_latency_ms", 15.0):
            reasons.append(f"Перевищено час інференсу: {new_metrics['latency_ms']} мс")
        if new_metrics.get("peak_ram_mb", 0.0) > budget.get("max_ram_mb", 512.0):
            reasons.append(f"Перевищено ліміт RAM: {new_metrics['peak_ram_mb']} МБ")

        return len(reasons) == 0, reasons

    def decide_deployment(
        self,
        new_metrics: dict,
        cur_metrics: dict,
        budget: dict,
        operator_approved: bool | None = None,
    ) -> tuple[str, list[str]]:
        """
        Прийняття рішення щодо розгортання:
        - A0: автоматичне оновлення вимкнено (очікується ручне втручання оператора).
        - A1: перевірка захисних умов + підтвердження оператора.
        - A2: повністю автоматичне розгортання за умови виконання захисних умов.
        """
        if self.level == "A0":
            return "MANUAL_REQUIRED", ["Режим A0: автоматичне оновлення вимкнено."]

        passed, reasons = self.evaluate_guard_conditions(new_metrics, cur_metrics, budget)
        if not passed:
            return "REJECTED_BY_GUARD", reasons

        if self.level == "A1":
            if operator_approved is True:
                return "DEPLOYED", []
            if operator_approved is False:
                return "REJECTED_BY_OPERATOR", ["Відхилено оператором у режимі A1."]
            return "PENDING_APPROVAL", []

        return "DEPLOYED", []