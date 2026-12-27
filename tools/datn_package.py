"""Package the current thesis source, results and updated offline demo into a new ZIP."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
THESIS = 'TAMB-DGNN/'
DEMO = THESIS + 'demo_offline/'
PREVIOUS_DEMO = 'TAMB-DGNN-Demo-Offline/'
PREVIOUS_THESIS = 'tamb/'


def checked_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unexpected archive path: {name}')


def source_files(root):
    for name in ('README.md', 'requirements-datn.txt', 'requirements-baselines.txt', 'demo_datn.py',
                 'pytest.ini', '.gitignore', 'gpu_bootstrap.py', 'run_experiment.py', 'run-eda-local.py',
                 'start-local.ps1', 'setup-windows.ps1'):
        yield root / name
    for folder, patterns in {
        'datn': ('*.py',), 'tools': ('*.py', 'visualization/*.py'), 'tests': ('*.py',),
        'notebooks': ('*.py', '*.ipynb', 'README.md', 'minh_chung/**/*'),
        'dashboard': ('*.html', '*.js', '*.css', '*.json', 'e2e/**/*.js'),
        'handoff': ('*.md', '*.pptx', '*.docx'),
        'assignment': ('*.py', '*.ps1'),
        'experiments': ('*.py', '*.cu'),
        'demo': ('*.py', 'static/*.html'),
        'references': ('**/*.py',),
    }.items():
        for pattern in patterns:
            yield from sorted(path for path in (root / folder).glob(pattern) if path.is_file())


def add_reports(archive, run, bench):
    run_base = THESIS + 'outputs/' + run.name + '/'
    for relative in ('taobao/report.json', 'taobao/validation.json', 'taobao.log', 'retailrocket.log'):
        archive.write(run / relative, run_base + relative)
    for model in ('M4', 'popularity'):
        directory = run / 'retailrocket' / model
        for path in [directory / 'protocol.json', directory / 'summary.json', *sorted(directory.glob('*/report.json'))]:
            archive.write(path, run_base + path.relative_to(run).as_posix())
    for path in sorted((run / 'report').rglob('*')):
        if path.is_file():
            archive.write(path, run_base + path.relative_to(run).as_posix())
    for name in ('config.json', 'runs.csv', 'summary.json', 'BAO_CAO_BENCHMARK.md'):
        archive.write(bench / name, THESIS + 'evidence/spark_benchmark/' + name)


def add_study_evidence(archive, evidence):
    reports = {
        'full5k': ('protocol.json', 'training.csv', 'validation.csv', 'test.csv',
                   'daily.csv', 'paired_vs_M0.csv', 'diagnosis.json', 'validation_profile.csv'),
        'retailrocket_137d': ('manifest_full.json', 'matrix/BAO_CAO_MA_TRAN.md', 'matrix/scoreboard.csv',
                            'matrix/by_seed.csv', 'matrix/by_week.csv', 'matrix/by_user_group.csv',
                            'matrix/paired_test.csv', 'matrix/resources.csv', 'matrix/summary.json'),
    }
    for folder, names in reports.items():
        for name in names:
            relative = f'{folder}/{name}'
            archive.write(evidence / relative, THESIS + 'evidence/' + relative)


def add_demo(archive, previous, root):
    new_hashes = {}
    for entry in previous.infolist():
        name = entry.filename
        if not name.startswith(PREVIOUS_DEMO) or entry.is_dir():
            continue
        checked_path(name)
        relative = name.removeprefix(PREVIOUS_DEMO)
        name = DEMO + relative
        if relative.startswith('cdtn/') or relative == 'manifest.sha256.json':
            continue
        if relative in ('dashboard/app.js', 'dashboard/index.html', 'dashboard/style.css'):
            contents = (root / relative).read_bytes()
        elif relative == 'start_demo.py':
            old = previous.read(entry)
            if b'from cdtn.api import app' not in old:
                raise ValueError('Unsupported launcher in the original demo')
            contents = old.replace(b'from cdtn.api import app', b'from datn.api import app')
        elif relative.startswith('evidence/'):
            contents = previous.read(entry)
        else:
            digest = hashlib.sha256()
            with previous.open(entry) as source, archive.open(name, 'w') as target:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    target.write(block)
                    digest.update(block)
            new_hashes[relative] = digest.hexdigest()
            continue
        archive.writestr(name, contents)
        new_hashes[relative] = hashlib.sha256(contents).hexdigest()
        if relative.startswith('evidence/'):
            archive.writestr(THESIS + relative, contents)
    for path in sorted((root / 'datn').glob('*.py')):
        name = f'datn/{path.name}'
        contents = path.read_bytes()
        archive.writestr(DEMO + name, contents)
        new_hashes[name] = hashlib.sha256(contents).hexdigest()
    if 'start_demo.py' not in new_hashes or 'outputs/phase2/M4_13/best.pt' not in new_hashes:
        raise ValueError('The original archive lacks the demo launcher or checkpoint')
    archive.writestr(DEMO + 'manifest.sha256.json', json.dumps(new_hashes, indent=2, sort_keys=True))


def package(previous, run, bench, archive_path, study_evidence=None):
    if archive_path.exists():
        raise FileExistsError(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_suffix('.part')
    if temporary.exists():
        raise FileExistsError(temporary)
    old_docs = ('Bao_cao_do_an_UIT_Tai_lap_toan_tuyen.docx', 'Slide_bao_ve_TAMB_DGNN.pptx',
                'KICH_BAN_BAO_VE.md', 'HO_SO_NOP_CUOI.md')
    with ZipFile(previous) as source, ZipFile(temporary, 'x', ZIP_DEFLATED, compresslevel=2) as target:
        for path in source_files(ROOT):
            target.write(path, THESIS + path.relative_to(ROOT).as_posix())
        for name in old_docs:
            target.writestr(THESIS + 'docs/tham_chieu/' + name, source.read(PREVIOUS_THESIS + 'docs/' + name))
        target.write(ROOT / 'handoff/BAT_DAU.md', THESIS + 'BAT_DAU.md')
        add_reports(target, run, bench)
        if study_evidence is not None:
            add_study_evidence(target, study_evidence)
        add_demo(target, source, ROOT)
    with ZipFile(temporary) as target:
        entries = target.namelist()
        if len(entries) != len(set(entries)) or target.testzip() is not None:
            raise ValueError('Archive integrity check failed')
    temporary.rename(archive_path)
    with archive_path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    archive_path.with_suffix('.zip.sha256').write_text(f'{digest}  {archive_path.name}\n', encoding='ascii')
    print(archive_path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous', type=Path, help='Previous ZIP with the existing offline demo runtime')
    parser.add_argument('run', type=Path, help='Full Taobao and RetailRocket run directory')
    parser.add_argument('benchmark', type=Path, help='Completed Spark benchmark directory')
    parser.add_argument('output', type=Path, help='New ZIP path')
    parser.add_argument('--study-evidence', type=Path, help='Existing Taobao 5k and RetailRocket 137-day study reports')
    args = parser.parse_args()
    package(args.previous, args.run, args.benchmark, args.output, args.study_evidence)
