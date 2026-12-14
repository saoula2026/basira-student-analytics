PY ?= .venv/bin/python
UV ?= uv
VENV ?= .venv
OPENCODE ?= $(shell command -v opencode 2>/dev/null)
PHASE2_RUN ?= experiments/runs/phase2_baselines_v1-seed42
RQ1_RUN ?= experiments/runs/rq1_outliers_v1-seed42
RQ2_RUN ?= experiments/runs/rq2_cross_dataset_v1-seed42
RQ3_RUN ?= experiments/runs/rq3_cost_frontier_v1-seed42
RQ4_RUN ?= experiments/runs/rq4_shap_v1-seed42
FAIRNESS_RUN ?= experiments/runs/phase4_fairness_v1-seed42
UNCERTAINTY_RUN ?= experiments/runs/p2_uncertainty_v1-seed42
VALIDITY_RUN ?= experiments/runs/p2_validity_v1-seed42
ENCODING_RUN ?= experiments/runs/p3_encoding_v1-seed42

.PHONY: setup test lint format format-check typecheck verify verify-fast \
        check-structure check-docs check-secrets check-repro check-config \
        hooks train api dashboard dashboard-build swap-up swap-down bench-local clean \
        audit-data qa-render notebook notebooks phase2 rq1 rq2 rq3 rq4 phase3 fairness validity uncertainty encoding

setup:
	@command -v $(UV) >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	$(UV) python install 3.12
	$(UV) venv --python 3.12 --allow-existing $(VENV)
	$(UV) pip install -e ".[dev]"

test:
	$(PY) -m pytest tests/unit tests/integration tests/leakage tests/api

lint:
	$(PY) -m ruff check src tests scripts

format:
	$(PY) -m ruff format src tests scripts

format-check:
	$(PY) -m ruff format --check src tests scripts

typecheck:
	$(PY) -m mypy src

check-structure:
	$(PY) scripts/check_structure.py

check-docs:
	$(PY) scripts/check_docs.py

check-secrets:
	$(PY) scripts/check_no_secrets.py

check-repro:
	$(PY) scripts/check_repro.py

check-config:
	$(PY) scripts/check_opencode_config.py

hooks:
	$(PY) -m pre_commit install

verify: lint format-check typecheck check-structure check-docs check-secrets check-repro check-config test
	@echo "VERIFY: all checks passed"

verify-fast: lint check-secrets test
	@echo "VERIFY-FAST: all checks passed"

audit-data:
	$(PY) scripts/audit_dataset.py --raw data/raw/uci_697/data.csv --out reports/data_audit_uci697.json

qa-render:
	$(PY) scripts/render_qa_reports.py

notebook:
	@command -v $(PY) >/dev/null 2>&1 || (echo "Virtualenv missing. Run: make setup"; exit 1)
	@test -f data/raw/uci_697/data.csv || (echo "Raw UCI #697 CSV missing at data/raw/uci_697/data.csv (see README.md)"; exit 1)
	JUPYTER_PATH="$(PWD)/.venv/share/jupyter" $(PY) -m jupyter nbconvert \
		--to notebook --execute notebooks/01_eda.ipynb \
		--output 01_eda.ipynb --output-dir notebooks \
		--ExecutePreprocessor.timeout=300
	@echo "NOTEBOOK: execution complete (outputs committed in notebooks/01_eda.ipynb)"

notebooks:
	@command -v $(PY) >/dev/null 2>&1 || (echo "Virtualenv missing. Run: make setup"; exit 1)
	@test -f data/raw/uci_697/data.csv || (echo "Raw UCI #697 CSV missing at data/raw/uci_697/data.csv (see README.md)"; exit 1)
	@for nb in notebooks/0*.ipynb; do \
		echo "== executing $$nb"; \
		JUPYTER_PATH="$(PWD)/.venv/share/jupyter" $(PY) -m jupyter nbconvert \
			--to notebook --execute "$$nb" \
			--output "$$(basename "$$nb")" --output-dir notebooks \
			--ExecutePreprocessor.timeout=300 || exit 1; \
	done
	@echo "NOTEBOOKS: execution complete (outputs committed in notebooks/)"

phase2:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_phase2.py --config experiments/configs/phase2_baselines.yaml
	cp $(PHASE2_RUN)/summary.csv reports/tables/phase2_model_summary.csv
	cp $(PHASE2_RUN)/cv_stability.csv reports/tables/phase2_cv_stability.csv
	cp $(PHASE2_RUN)/costs.csv reports/tables/phase2_costs.csv
	cp $(PHASE2_RUN)/calibration.csv reports/tables/phase2_calibration.csv
	cp $(PHASE2_RUN)/thresholds.csv reports/tables/phase2_thresholds.csv
	cp $(PHASE2_RUN)/figures/phase2_*.png reports/figures/

rq1:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_rq1_outliers.py --config experiments/configs/phase3_rq1.yaml
	cp $(RQ1_RUN)/results.csv reports/tables/rq1_outliers.csv
	cp $(RQ1_RUN)/figures/rq1_outlier_effect.png reports/figures/

rq2:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_rq2_cross_dataset.py --config experiments/configs/phase3_rq2.yaml
	cp $(RQ2_RUN)/transfer.csv reports/tables/rq2_transfer.csv
	cp $(RQ2_RUN)/shift.csv reports/tables/rq2_shift.csv
	cp $(RQ2_RUN)/figures/rq2_*.png reports/figures/

rq3:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_rq3_cost.py --config experiments/configs/phase3_rq3.yaml
	cp $(RQ3_RUN)/frontier.csv reports/tables/rq3_cost_frontier.csv
	@if [ -f $(RQ3_RUN)/tuning_cv.csv ]; then cp $(RQ3_RUN)/tuning_cv.csv reports/tables/rq3_tuning_cv.csv; fi
	cp $(RQ3_RUN)/figures/rq3_cost_frontier.png reports/figures/

rq4:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_rq4_shap.py --config experiments/configs/phase3_rq4.yaml
	cp $(RQ4_RUN)/importance.csv reports/tables/rq4_shap_importance.csv
	cp $(RQ4_RUN)/stability.csv reports/tables/rq4_shap_stability.csv
	cp $(RQ4_RUN)/local_cases.csv reports/tables/rq4_local_cases.csv
	cp $(RQ4_RUN)/bootstrap_ci.csv reports/tables/p2_shap_bootstrap_ci.csv
	cp $(RQ4_RUN)/bootstrap_stability.csv reports/tables/p2_shap_bootstrap_stability.csv
	cp $(RQ4_RUN)/cv_stability.csv reports/tables/p2_shap_cv_stability.csv
	cp $(RQ4_RUN)/cv_importance.csv reports/tables/p2_shap_cv_importance.csv
	cp $(RQ4_RUN)/figures/rq4_shap_global.png reports/figures/
	cp $(RQ4_RUN)/figures/rq4_shap_local.png reports/figures/

phase3: rq1 rq2 rq3 rq4
	@echo "PHASE3: RQ1-RQ4 experiments complete"

fairness:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_phase4_fairness.py --config experiments/configs/phase4_fairness.yaml
	cp $(FAIRNESS_RUN)/fairness.csv reports/tables/phase4_fairness.csv
	cp $(FAIRNESS_RUN)/p2_fairness_metrics_ci.csv reports/tables/p2_fairness_metrics_ci.csv
	cp $(FAIRNESS_RUN)/p2_fairness_gap_tests.csv reports/tables/p2_fairness_gap_tests.csv
	cp $(FAIRNESS_RUN)/p2_fairness_thresholds.csv reports/tables/p2_fairness_thresholds.csv
	cp $(FAIRNESS_RUN)/p2_fairness_calibration.csv reports/tables/p2_fairness_calibration.csv
	cp $(FAIRNESS_RUN)/p2_fairness_calibration_bins.csv reports/tables/p2_fairness_calibration_bins.csv
	cp $(FAIRNESS_RUN)/p2_low_prevalence_subgroups.csv reports/tables/p2_low_prevalence_subgroups.csv
	cp $(FAIRNESS_RUN)/figures/phase4_fairness.png reports/figures/
	cp $(FAIRNESS_RUN)/figures/p2_fairness_gap_ci.png reports/figures/
	cp $(FAIRNESS_RUN)/figures/p2_fairness_thresholds.png reports/figures/
	cp $(FAIRNESS_RUN)/figures/p2_fairness_calibration.png reports/figures/

uncertainty:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_p2_uncertainty.py --config experiments/configs/p2_uncertainty.yaml
	cp $(UNCERTAINTY_RUN)/test_metrics_ci.csv reports/tables/p2_test_metrics_ci.csv
	cp $(UNCERTAINTY_RUN)/paired_differences.csv reports/tables/p2_paired_differences.csv
	cp $(UNCERTAINTY_RUN)/cost_ci.csv reports/tables/p2_cost_ci.csv
	cp $(UNCERTAINTY_RUN)/figures/p2_paired_differences.png reports/figures/
	cp $(UNCERTAINTY_RUN)/figures/p2_cost_ci.png reports/figures/
	cp $(UNCERTAINTY_RUN)/figures/p2_calibration_curves.png reports/figures/
	cp $(UNCERTAINTY_RUN)/figures/p2_threshold_curves.png reports/figures/

validity:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_p2_validity.py --config experiments/configs/p2_validity.yaml
	@for f in $(VALIDITY_RUN)/tables/*.csv; do \
		cp "$$f" "reports/tables/p2_$$(basename "$$f")"; \
	done
	@for f in $(VALIDITY_RUN)/figures/p2_*.png; do \
		cp "$$f" reports/figures/; \
	done
	@echo "VALIDITY: P2.1 audit + sensitivity tables/figures copied to reports/"

encoding:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_p3_encoding.py --config experiments/configs/p3_encoding.yaml
	cp $(ENCODING_RUN)/cv.csv reports/tables/p3_encoding_cv.csv
	cp $(ENCODING_RUN)/summary.csv reports/tables/p3_encoding_summary.csv
	cp $(ENCODING_RUN)/deltas.csv reports/tables/p3_encoding_deltas.csv

V2_OOF_RUN ?= experiments/runs/v2_oof_persistence_v1-seed42

v2-oof:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_v2_oof_persistence.py --config experiments/configs/v2_oof_persistence.yaml
	cp $(V2_OOF_RUN)/oof_predictions.csv reports/tables/v2_oof_predictions.csv
	@echo "V2-OOF: persisted OOF predictions copied to reports/tables/v2_oof_predictions.csv"

V2_DIAG_RUN ?= experiments/runs/v2_fairness_diagnostics_v1-seed42

v2-diagnosis:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_v2_fairness_diagnostics.py --config experiments/configs/v2_fairness_diagnostics.yaml
	cp $(V2_DIAG_RUN)/score_distributions.csv reports/tables/v2_fairness_score_distributions.csv
	cp $(V2_DIAG_RUN)/ranking_calibration.csv reports/tables/v2_fairness_ranking_calibration.csv
	cp $(V2_DIAG_RUN)/ablations.csv reports/tables/v2_fairness_ablations.csv
	cp $(V2_DIAG_RUN)/conditional_shap.csv reports/tables/v2_fairness_conditional_shap.csv
	cp $(V2_DIAG_RUN)/outlier_profiles.csv reports/tables/v2_fairness_outlier_profiles.csv
	cp $(V2_DIAG_RUN)/outlier_recall_by_flag.csv reports/tables/v2_fairness_outlier_recall_by_flag.csv
	cp $(V2_DIAG_RUN)/figures/v2_fairness_*.png reports/figures/
	@echo "V2-DIAGNOSIS: tables/figures copied; report at reports/v2_fairness_diagnosis.md"

V2_MODELS_RUN ?= experiments/runs/v2_model_comparison_v1-seed42

v2-models:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_v2_model_comparison.py --config experiments/configs/v2_model_comparison.yaml
	cp $(V2_MODELS_RUN)/metrics.csv reports/tables/v2_model_metrics.csv
	cp $(V2_MODELS_RUN)/costs.csv reports/tables/v2_model_costs.csv
	cp $(V2_MODELS_RUN)/paired.csv reports/tables/v2_model_paired.csv
	cp $(V2_MODELS_RUN)/gap_ci.csv reports/tables/v2_model_gap_ci.csv
	cp $(V2_MODELS_RUN)/oof_by_strategy.csv reports/tables/v2_oof_by_strategy.csv
	@echo "V2-MODELS: tables copied; report at reports/v2_model_comparison.md"

V2_TRANSFER_RUN ?= experiments/runs/v2_transfer_v1-seed42

v2-transfer:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_v2_transfer.py --config experiments/configs/v2_transfer.yaml
	cp $(V2_TRANSFER_RUN)/dictionary.csv reports/tables/v2_transfer_dictionary.csv
	cp $(V2_TRANSFER_RUN)/mapping_confidence.csv reports/tables/v2_transfer_mapping_confidence.csv
	cp $(V2_TRANSFER_RUN)/transfer.csv reports/tables/v2_transfer_results.csv
	cp $(V2_TRANSFER_RUN)/transfer_calibration.csv reports/tables/v2_transfer_calibration.csv
	cp $(V2_TRANSFER_RUN)/transfer_subgroups.csv reports/tables/v2_transfer_subgroups.csv
	cp $(V2_TRANSFER_RUN)/shift.csv reports/tables/v2_transfer_shift.csv
	@echo "V2-TRANSFER: tables copied; report at reports/v2_transfer.md"

V2_ROBUST_RUN ?= experiments/runs/v2_robustness_v1-seed42

v2-robustness:
	@mkdir -p reports/tables reports/figures
	$(PY) scripts/run_v2_robustness.py --config experiments/configs/v2_robustness.yaml
	cp $(V2_ROBUST_RUN)/model_robustness.csv reports/tables/v2_robustness_model.csv
	cp $(V2_ROBUST_RUN)/product_robustness.csv reports/tables/v2_robustness_product.csv
	@echo "V2-ROBUSTNESS: tables copied; report at reports/v2_robustness.md"

train:
	@echo "No standalone train target; use: make phase2 (locked-split baselines)"
	@exit 0

api:
	@$(PY) -c "import fastapi" 2>/dev/null || (echo "FastAPI extra missing. Run: uv pip install -e '.[dev,ml,api]'"; exit 1)
	$(PY) -m uvicorn basira.api.app:app --host 127.0.0.1 --port 8000

dashboard:
	@command -v npm >/dev/null 2>&1 || (echo "npm not found. Install Node.js 18+ first."; exit 1)
	npm --prefix dashboard install
	npm --prefix dashboard run dev

dashboard-build:
	@command -v npm >/dev/null 2>&1 || (echo "npm not found. Install Node.js 18+ first."; exit 1)
	npm --prefix dashboard install
	npm --prefix dashboard run build

swap-up:
	llama-swap --config config/llama-swap/config.yaml

swap-down:
	@pkill -f "llama-swap --config config/llama-swap/config.yaml" || true

bench-local:
	@echo "Local benchmark lands with optional llama.cpp setup (scripts/bench_local.py)"
	@exit 0

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
