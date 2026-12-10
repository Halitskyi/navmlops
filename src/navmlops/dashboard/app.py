import json
import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

import numpy as np
import pandas as pd
import streamlit as st

from navmlops.orchestrator.central_controller import CentralOrchestrator, DriftSimulator
from navmlops.orchestrator.pipeline import MLOpsPipeline, PipelineState
from navmlops.utils.benchmark_models import load_eurosat_arrays, run_benchmark

st.set_page_config(page_title="NavMLOps Edge & Orchestrator Monitor", layout="wide")
st.title("NavMLOps: Моніторинг та керування життєвим циклом навігаційної моделі")


def _init_dataset(use_eurosat: bool) -> tuple[np.ndarray, np.ndarray, str]:
    """Завантажує реальну підвибірку EuroSAT або генерує автономний синтетичний потік."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    if use_eurosat:
        try:
            tr_x, tr_y, te_x, te_y, _ = load_eurosat_arrays(
                data_dir=str(raw_dir), max_samples=500, seed=42
            )
            x_all = np.concatenate([tr_x, te_x], axis=0)
            y_all = np.concatenate([tr_y, te_y], axis=0)
            return x_all, y_all, f"EuroSAT (реальні супутникові знімки, N={len(x_all)})"
        except Exception as exc:
            st.warning(f"Не вдалося завантажити EuroSAT ({exc}). Використано синтетичний генератор.")

    rng = np.random.default_rng(42)
    base_x = rng.integers(60, 160, size=(160, 64, 64, 3), dtype=np.uint8)
    base_y = rng.integers(0, 10, size=(160,), dtype=np.int64)
    return base_x, base_y, f"Синтетичний потік стенду (N={len(base_x)})"


def _bootstrap_orchestrator(use_eurosat: bool, automation_level: str = "A1") -> None:
    artifacts_dir = str(PROJECT_ROOT / "models" / "registry")
    orch = CentralOrchestrator(automation_level=automation_level, artifacts_dir=artifacts_dir)
    base_x, base_y, label = _init_dataset(use_eurosat)

    n = len(base_x)
    n_tr = int(0.65 * n)
    n_val = int(0.82 * n)
    orch.run_initial_pipeline(
        base_x[:n_tr],
        base_y[:n_tr],
        base_x[n_tr:n_val],
        base_y[n_tr:n_val],
        base_x[n_val:],
        base_y[n_val:],
    )
    st.session_state.orchestrator = orch
    st.session_state.base_data = (base_x, base_y)
    st.session_state.dataset_label = label
    st.session_state.agent_state = PipelineState.NORMAL.value


eurosat_exists = (PROJECT_ROOT / "data" / "raw" / "eurosat").exists()

if "orchestrator" not in st.session_state:
    _bootstrap_orchestrator(use_eurosat=eurosat_exists, automation_level="A1")

orch: CentralOrchestrator = st.session_state.orchestrator

tab_benchmark, tab_monitor = st.tabs(
    [
        "1. Навчання, тестування та аналіз моделей (EuroSAT)",
        "2. Моніторинг Edge-агента та оркестрація MLOps",
    ]
)

# ==============================================================================
# ВКЛАДКА 1: НАВЧАННЯ, ТЕСТУВАННЯ ТА ПОРІВНЯЛЬНИЙ АНАЛІЗ (CompactNavCNN vs Baselines)
# ==============================================================================
with tab_benchmark:
    st.subheader("Навчання, тестування та порівняння CompactNavCNN із готовими рішеннями")
    st.markdown(
        "Система виконує повний цикл **Data-Centric підготовки**, навчання, **INT8-квантування** та "
        "тестування на супутникових знімках **EuroSAT (64×64 RGB, 10 класів)** для запропонованої моделі "
        "**`CompactNavCNN`** та **3 базових аналогів із мережі (`ShuffleNetV2_x0_5`, `MobileNetV3-Small`, `ResNet-18`)** "
        "з перевіркою обмежень периферійної платформи: **розмір ≤ 2,0 МБ**, **затримка (1 потік CPU) ≤ 15,0 мс**."
    )

    bench_json_path = PROJECT_ROOT / "models" / "benchmark_results.json"

    c_b1, c_b2, c_b3 = st.columns([1, 1.2, 1.8])
    bench_epochs = c_b1.number_input("Епохи навчання", min_value=2, max_value=15, value=3, step=1)
    bench_samples = c_b2.selectbox(
        "Розмір підвибірки EuroSAT",
        options=[2000, 6000, 12000, 27000],
        index=0,
        help="2000 — швидкий запуск (~30 с) для демонстрації в реальному часі; 27000 — повний датасет EuroSAT",
    )
    start_bench = c_b3.button(
        "Запустити навчання, тестування та аналіз (4 моделі)",
        type="primary",
        use_container_width=True,
    )

    if start_bench:
        prog_bar = st.progress(0.0)
        status_box = st.empty()

        def _on_progress(step: int, total: int, msg: str) -> None:
            prog_bar.progress(min(1.0, step / max(1, total)))
            status_box.info(msg)

        run_benchmark(
            epochs=int(bench_epochs),
            max_samples=0 if bench_samples == 27000 else int(bench_samples),
            pretrained=True,
            output_json=str(bench_json_path),
            progress_callback=_on_progress,
        )
        st.success("Навчання, тестування та порівняльний аналіз 4 моделей успішно завершено!")
        st.rerun()

    if bench_json_path.exists():
        with open(bench_json_path, "r", encoding="utf-8") as f:
            bench_data = json.load(f)

        rows = bench_data.get("results", [])
        if rows:
            st.markdown("### Зведена таблиця результатів тестування (INT8 ONNX, 1 потік CPU)")
            df_bench = pd.DataFrame([
                {
                    "Модель": r["name"],
                    "Роль": r["family"],
                    "Параметри (тис.)": r["params_k"],
                    "FP32 Accuracy": f"{r['fp32_accuracy']:.2%}",
                    "INT8 Accuracy": f"{r['int8_accuracy']:.2%}",
                    "INT8 Macro-F1": r["int8_macro_f1"],
                    "Розмір INT8 (МБ)": r["int8_size_mb"],
                    "Затримка CPU (мс)": r["latency_ms"],
                    "Відповідність бюджету": r["budget_status"],
                }
                for r in rows
            ])
            st.dataframe(df_bench, use_container_width=True, hide_index=True)

            st.markdown("### Аналітичні висновки порівняння з базовими аналогами")
            notes = bench_data.get("analytical_notes", [])
            if notes:
                for note in notes:
                    st.info(note)

            st.markdown("### Візуальне порівняння за критеріями «Якість / Пам'ять / Швидкодія»")
            chart_df = pd.DataFrame({
                "Модель": [r["name"].replace(" (torchvision)", "").replace(" (наша)", "*") for r in rows],
                "INT8 Macro-F1": [r["int8_macro_f1"] for r in rows],
                "Розмір INT8 (МБ)": [r["int8_size_mb"] for r in rows],
                "Затримка CPU (мс)": [r["latency_ms"] for r in rows],
            }).set_index("Модель")

            ch1, ch2, ch3 = st.columns(3)
            with ch1:
                st.caption("Якість класифікації (INT8 Macro-F1, більше — краще)")
                st.bar_chart(chart_df[["INT8 Macro-F1"]], height=250)
            with ch2:
                st.caption("Розмір файлу INT8 ONNX (МБ, ліміт ≤ 2,0 МБ)")
                st.bar_chart(chart_df[["Розмір INT8 (МБ)"]], height=250)
            with ch3:
                st.caption("Час інференсу на 1 потоці CPU (мс, ліміт ≤ 15,0 мс)")
                st.bar_chart(chart_df[["Затримка CPU (мс)"]], height=250)
    else:
        st.info(
            "Натисніть кнопку вище, щоб у реальному часі виконати Data-Centric підготовку EuroSAT, "
            "навчання CompactNavCNN і 3 готових базових аналогів, квантування у INT8 та аналіз результатів."
        )

# ==============================================================================
# ВКЛАДКА 2: МОНІТОРИНГ ТА КЕРУВАННЯ ЖИТТЄВИМ ЦИКЛОМ CompactNavCNN
# ==============================================================================
with tab_monitor:
    col_config, col_telemetry = st.columns([1.15, 3.15], gap="large")

    with col_config:
        st.subheader("Конфігурація конвеєра")

        data_source = st.radio(
            "Джерело відеопотоку",
            options=["EuroSAT (реальні знімки)", "Синтетичний стенд"],
            index=0 if eurosat_exists else 1,
        )
        want_eurosat = data_source.startswith("EuroSAT")
        if st.button("Переініціалізувати стенд на обраних даних", use_container_width=True):
            _bootstrap_orchestrator(use_eurosat=want_eurosat, automation_level=orch.policy.level)
            st.rerun()

        st.caption(f"Активний набір: {st.session_state.dataset_label}")

        st.markdown("---")
        auto_level = st.radio(
            "Рівень автоматизації",
            options=["A0", "A1", "A2"],
            index=["A0", "A1", "A2"].index(orch.policy.level),
            help="A0 — ручний запуск, A1 — напівавтоматичний із підтвердженням, A2 — повністю автоматичний",
        )
        orch.set_automation_level(auto_level)

        st.markdown("---")
        st.caption("Параметри детектора дрейфу")
        window_size = st.slider("Розмір ковзного вікна (N)", 30, 200, 50, step=10)
        psi_thresh = st.slider("Поріг PSI", 0.05, 0.50, 0.20, step=0.05)
        ks_thresh = st.slider("Поріг D_KS", 0.05, 0.50, 0.15, step=0.05)
        ent_thresh = st.slider("Поріг ентропії Шеннона", 0.10, 0.95, 0.40, step=0.05)

        st.markdown("---")
        active_model = orch.registry.get_active_model()
        st.caption("Активна цільова модель (CompactNavCNN)")
        if active_model:
            st.info(
                f"**Версія:** `{active_model['version']}`\n\n"
                f"**Розмір INT8:** {active_model['metrics']['size_mb']} МБ\n\n"
                f"**Accuracy:** {active_model['metrics']['accuracy']:.2%} | "
                f"**Macro-F1:** {active_model['metrics'].get('macro_f1', 0.0):.4f}"
            )

        st.markdown("---")
        drift_mode = st.selectbox("Сценарій потоку", ["none", "brightness", "noise", "blur"])
        run_sim = st.button("Запустити потік (80 кадрів)", type="primary", use_container_width=True)

    with col_telemetry:
        st.subheader("Телеметрія периферійного агента (реальний час)")
        kpi_placeholder = st.empty()
        chart1_placeholder = st.empty()
        chart2_placeholder = st.empty()

        base_x, base_y = st.session_state.base_data
        n_total = len(base_x)
        n_tr = int(0.65 * n_total)
        n_val = int(0.82 * n_total)

        if run_sim and active_model:
            pipeline = MLOpsPipeline(
                model_path=active_model["model_path"],
                reference_features_path=active_model["ref_features_path"],
                uncertainty_threshold=ent_thresh,
                window_size=window_size,
                buffer_capacity=30,
            )
            pipeline.save_dir = orch.artifacts_dir
            pipeline.drift_detector.psi_threshold = psi_thresh
            pipeline.drift_detector.ks_threshold = ks_thresh

            history = []

            for step in range(80):
                raw_frame = base_x[step % n_total]
                active_drift = drift_mode if step >= 30 else "none"
                frame = DriftSimulator.apply_drift(
                    raw_frame, drift_type=active_drift, severity=0.75, seed=step
                )

                res = pipeline.process_frame(frame)
                state_str = res["pipeline_state"]
                st.session_state.agent_state = state_str
                max_psi = float(res["max_psi"])
                max_ks = float(res["max_ks"])
                buf_len = int(res["buffered_samples"])
                entropy = float(res["uncertainty"])
                latency_ms = float(res["total_latency_ms"])

                history.append({
                    "Кадр": step,
                    "PSI": max_psi,
                    "Поріг PSI": psi_thresh,
                    "D_KS": max_ks,
                    "Ентропія U(p)": entropy,
                    "Затримка (мс)": latency_ms,
                })

                with kpi_placeholder.container():
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Стан автомата", state_str)
                    k2.metric("max(PSI)", f"{max_psi:.3f}", f"поріг {psi_thresh}")
                    k3.metric("max(D_KS)", f"{max_ks:.3f}", f"поріг {ks_thresh}")
                    k4.metric("Буфер (FIFO)", f"{buf_len} / 30", f"{int(buf_len / 30 * 100)}%")

                if step % 5 == 0 or step == 79:
                    df = pd.DataFrame(history).set_index("Кадр")
                    chart1_placeholder.line_chart(df[["PSI", "Поріг PSI", "D_KS"]], height=200)
                    chart2_placeholder.line_chart(df[["Ентропія U(p)", "Затримка (мс)"]], height=200)
                    time.sleep(0.02)

                if state_str == PipelineState.STANDBY.value and orch.pending_candidate is None:
                    npz_path = res.get("saved_batch_path", "")
                    if npz_path and os.path.exists(npz_path):
                        orch.handle_drift_event(
                            npz_path,
                            base_x[:n_tr],
                            base_y[:n_tr],
                            base_x[n_val:],
                            base_y[n_val:],
                        )
                    break

        if st.session_state.agent_state == PipelineState.STANDBY.value:
            col_st, col_rst = st.columns([3, 1])
            col_st.error(
                "Агент перебуває у стані **STANDBY**: зафіксовано дрейф даних, пакет передано центральному вузлу."
            )
            if col_rst.button("Повернути у стан NORMAL", use_container_width=True):
                st.session_state.agent_state = PipelineState.NORMAL.value
                st.rerun()

    st.markdown("---")
    st.subheader("Верифікація оновлення та керування версіями CompactNavCNN")

    if orch.pending_drift_event and orch.pending_candidate is None:
        ev = orch.pending_drift_event
        st.warning(
            f"**Режим A0 (Ручне керування):** виявлено коваріаційний зсув та збережено пакет "
            f"`{os.path.basename(ev['npz_path'])}` ({ev['sample_count']} кадрів). "
            f"Автоматичне перенавчання вимкнено політикою `A0`."
        )
        if st.button("Запустити донавчання та INT8-квантування вручну", type="primary"):
            base_x, base_y = st.session_state.base_data
            n_total = len(base_x)
            n_tr = int(0.65 * n_total)
            n_val = int(0.82 * n_total)
            orch.run_manual_adaptation(
                base_x[:n_tr], base_y[:n_tr], base_x[n_val:], base_y[n_val:]
            )
            st.rerun()

    if orch.pending_candidate:
        cand = orch.pending_candidate
        st.warning(
            f"**Кандидат `{cand['version']}` готовий до розгортання!** "
            f"Модель пройшла донавчання та INT8-квантування. Очікується рішення оператора (режим `{orch.policy.level}`)."
        )
        if cand.get("reasons"):
            st.error("Зауваження захисних умов: " + "; ".join(cand["reasons"]))

        comp_df = pd.DataFrame([
            {
                "Критерій": "Accuracy",
                "Поточна модель": f"{cand['cur_metrics']['accuracy']:.2%}",
                "Кандидат": f"{cand['new_metrics']['accuracy']:.2%}",
                "Бюджет / Поріг": f">= {cand['cur_metrics']['accuracy'] - 0.01:.2%}",
            },
            {
                "Критерій": "Macro-F1",
                "Поточна модель": f"{cand['cur_metrics'].get('macro_f1', 0.0):.4f}",
                "Кандидат": f"{cand['new_metrics'].get('macro_f1', 0.0):.4f}",
                "Бюджет / Поріг": "Без деградації",
            },
            {
                "Критерій": "Втрата INT8 (ΔAcc)",
                "Поточна модель": f"{cand['cur_metrics'].get('quant_acc_drop', 0.0):.2%}",
                "Кандидат": f"{cand['new_metrics'].get('quant_acc_drop', 0.0):.2%}",
                "Бюджет / Поріг": "<= 2.00%",
            },
            {
                "Критерій": "Розмір ONNX (МБ)",
                "Поточна модель": cand["cur_metrics"]["size_mb"],
                "Кандидат": cand["new_metrics"]["size_mb"],
                "Бюджет / Поріг": "<= 2.00 МБ",
            },
            {
                "Критерій": "Час інференсу (мс)",
                "Поточна модель": cand["cur_metrics"]["latency_ms"],
                "Кандидат": cand["new_metrics"]["latency_ms"],
                "Бюджет / Поріг": "<= 15.0 мс",
            },
        ])
        st.table(comp_df)

        b1, b2, b3 = st.columns(3)
        if b1.button("Підтвердити розгортання", type="primary", use_container_width=True):
            orch.approve_pending(True)
            st.session_state.agent_state = PipelineState.NORMAL.value
            st.rerun()
        if b2.button("Відхилити кандидата", use_container_width=True):
            orch.approve_pending(False)
            st.session_state.agent_state = PipelineState.NORMAL.value
            st.rerun()
        if b3.button("Відкат до попередньої версії", use_container_width=True):
            orch.registry.rollback_to_previous()
            st.session_state.agent_state = PipelineState.NORMAL.value
            st.rerun()
    else:
        reg_models = orch.registry._load().get("models", [])
        if reg_models:
            hist_rows = [
                {
                    "Версія": m["version"],
                    "Архітектура": m.get("config", {}).get("arch", "CompactNavCNN"),
                    "Статус": m["status"],
                    "Хеш вибірки": m["dataset_hash"],
                    "Accuracy": f"{m['metrics']['accuracy']:.2%}",
                    "Macro-F1": f"{m['metrics'].get('macro_f1', 0.0):.4f}",
                    "Розмір (МБ)": m["metrics"]["size_mb"],
                    "Час (мс)": m["metrics"]["latency_ms"],
                }
                for m in reg_models
            ]
            st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)
            if st.button("Відкат до попередньої версії"):
                orch.registry.rollback_to_previous()
                st.session_state.agent_state = PipelineState.NORMAL.value
                st.rerun()