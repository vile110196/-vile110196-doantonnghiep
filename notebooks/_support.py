"""Shared paths and command launcher for the thesis notebooks."""
import json
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
LEGACY = ROOT.parent / 'doantotnghiep' / 'tamb'
PORTABLE = ROOT / 'demo_offline'
DATA = Path(os.environ.get('DATN_DATA_ROOT', ROOT / 'data')).resolve()
RUN_ROOT = Path(os.environ.get('DATN_RUN_ROOT', ROOT / 'outputs/notebook_run')).resolve()


def existing(*paths):
    """Use the first available path and show useful defaults for missing files."""
    return next((path for path in paths if path.exists()), paths[0])


TAOBAO_RAW = existing(DATA / 'taobao.csv', LEGACY / '.local/doantonnghiep-clean/data/taobao.csv')
RETAIL_RAW = existing(DATA / 'retailrocket-events.csv', LEGACY / 'data/retailrocket-events.csv')
EVIDENCE = Path(os.environ.get('DATN_EVIDENCE_ROOT', existing(ROOT / 'evidence', LEGACY / 'evidence'))).resolve()
TAOBAO = existing(RUN_ROOT / 'prepared/taobao', DATA / 'taobao_spark', LEGACY / 'data/repro_e2e/taobao_spark')
RETAIL = existing(RUN_ROOT / 'prepared/retailrocket/full', DATA / 'retailrocket/full',
                  LEGACY / 'data/repro_e2e/retailrocket/full')
TAOBAO_SAMPLE = existing(DATA / 'taobao_5k', PORTABLE / 'data/taobao_5k', LEGACY / 'data/repro_e2e/taobao_5k')
DEMO_OUTPUTS = existing(ROOT / 'outputs/quick', PORTABLE / 'outputs', LEGACY / 'outputs/repro_e2e')

# Viewing results uses the notebook kernel. Full pipeline commands can use the
# existing training environment when the notebook kernel has fewer packages.
PIPELINE_IMPORTS = {
    'datn.prepare': ('duckdb', 'pyarrow', 'pyspark', 'jdk4py'),
    'datn.verify_full': ('duckdb',),
    'datn.retailrocket_long': ('duckdb',),
    'tools.datn_snapshots': ('duckdb',),
    'tools.datn_lien_ket_cuoi_ky': ('duckdb', 'pandas', 'pyarrow'),
    'tools.datn_benchmark_spark': ('duckdb', 'pyarrow', 'pyspark', 'jdk4py', 'psutil'),
    'datn.full_intent': ('duckdb', 'numpy', 'torch', 'pyarrow', 'filelock', 'psutil'),
    'datn.retail_matrix': ('duckdb', 'numpy', 'torch', 'pyarrow', 'filelock', 'psutil'),
    'datn.run': ('duckdb', 'numpy', 'torch', 'pyarrow', 'filelock', 'psutil'),
    'datn.suite': ('duckdb', 'numpy', 'torch', 'pyarrow', 'filelock', 'psutil'),
    'datn.demo': ('duckdb', 'numpy', 'torch', 'pyarrow', 'filelock', 'psutil'),
    'datn.api': ('duckdb', 'numpy', 'torch', 'pyarrow', 'filelock', 'psutil', 'fastapi', 'uvicorn'),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def full_run():
    runs = [RUN_ROOT, *sorted((ROOT / 'outputs').glob('full_rerun_*'), reverse=True)]
    return next((path for path in runs if (path / 'taobao/report.json').is_file()
                 and (path / 'retailrocket/M4/M4_73/report.json').is_file()
                 and (path / 'retailrocket/popularity/popularity_13/report.json').is_file()), None)


def spark_benchmark():
    candidates = [EVIDENCE / 'spark_benchmark', *sorted((ROOT / 'outputs').glob('spark_benchmark_*'), reverse=True)]
    return next((path for path in candidates if (path / 'BAO_CAO_BENCHMARK.md').is_file()), None)


def pipeline_python(module):
    packages = PIPELINE_IMPORTS.get(module, ())
    if not packages:
        return sys.executable
    override = os.environ.get('DATN_PIPELINE_PYTHON')
    if override:
        return str(Path(override).expanduser().resolve())
    if all(find_spec(package) is not None for package in packages):
        return sys.executable
    portable_python = PORTABLE / 'runtime/python.exe'
    if module in ('datn.demo', 'datn.api') and portable_python.is_file():
        return str(portable_python)
    scripts = Path('Scripts/python.exe') if os.name == 'nt' else Path('bin/python')
    existing_environment = LEGACY.parent / '.venv' / scripts
    return str(existing_environment) if existing_environment.is_file() else sys.executable


def run_module(module, *args, execute=False):
    python = pipeline_python(module)
    command = [python, '-u', '-m', module, *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    if execute:
        packages = PIPELINE_IMPORTS.get(module, ())
        if python == sys.executable:
            missing = [package for package in packages if find_spec(package) is None]
            if missing:
                raise RuntimeError(f"Thiếu {', '.join(missing)}. Cài requirements-datn.txt cho kernel "
                                   'hoặc đặt DATN_PIPELINE_PYTHON tới môi trường huấn luyện.')
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace',
                                   env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
