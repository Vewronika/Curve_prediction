# Testing and report guide

## What is already covered

- **Unit tests:** validate individual functions for CSV validation, price-window handling, feature/label generation, ML fitting and saving, experiment configuration, and input validation.
- **Integration tests:** `test_single_run_integration.py` sends a CSV price panel through the real adapter and both physics algorithms. `test_streamlit_flow.py` exercises the Predictor Engine page with Streamlit `AppTest`; model functions are mocked there.
- **New integration checks:** `test_model_comparison_integration.py` exercises a saved logistic artifact beside the original algorithm. `test_econometric_integration.py` sends deterministic synthetic prices through GARCH, DCC, and tail-risk calculations.
- **Performance benchmark:** `benchmark_performance.py` reports dataset-generation, ML holdout-evaluation, and econometric-analysis wall times for fixed synthetic workloads. It intentionally reports timings instead of enforcing a hardware-dependent pass/fail threshold.

## Install test and coverage tools

From PowerShell in the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Run tests

Run the entire suite with verbose test names:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Run only integration checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*integration.py" -v
```

`OK` at the end means all tests passed; `FAILED` or `errors` means use the first failure traceback to locate the issue. Streamlit `missing ScriptRunContext` messages from `AppTest` are expected in this headless test mode.

## Get code coverage

Create terminal, HTML, and XML reports:

```powershell
.\.venv\Scripts\python.exe -m coverage run --rcfile=.coveragerc -m unittest discover -s tests -p "test_*.py"
.\.venv\Scripts\python.exe -m coverage report --rcfile=.coveragerc -m
.\.venv\Scripts\python.exe -m coverage html --rcfile=.coveragerc
.\.venv\Scripts\python.exe -m coverage xml --rcfile=.coveragerc
```

The report includes the application, data, algorithm, econometric, ML, shared UI, and page modules. Open `coverage_html/index.html` in a browser to see line-by-line coverage. Attach `coverage.xml` if your course platform asks for a machine-readable report. Coverage shows which code ran during tests; it does not prove that outputs are mathematically correct or that all edge cases are tested.

## Run the performance benchmark

```powershell
.\.venv\Scripts\python.exe tests\benchmark_performance.py
```

Record the Python, library, OS, and timing output. For an honest comparison, run it on the same machine and environment before and after code changes. These synthetic timings are a baseline, not production service-level guarantees.

## Manual working demonstration

Start the Streamlit app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Demonstrate one successful Predictor Engine run, one Model Comparison run, Model Lab’s saved-model/training controls, and Econometric Risk on daily data. For the econometric page, use a longer price history; its GARCH/DCC fitting needs at least 252 complete observations.

## Laboratory 4 progress-report outline

1. **Increment in code:** list the modules and features added since the previous lab.
2. **Integration:** describe the end-to-end flows and show the successful UI demonstration.
3. **Tests:** report passed/failed/skipped counts and distinguish unit, integration, and performance benchmark results.
4. **Coverage:** give the total line/branch percentage, identify low-coverage modules, and state what the number does and does not establish.
5. **Problems:** record dependency constraints, data availability/survivorship limits, model calibration, and any failing or skipped tests.
6. **Completion estimate:** state remaining work and give a realistic date after reviewing the issues and supervisor feedback.
