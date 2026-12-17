"""A verification command must never silently replace existing evidence."""
from pathlib import Path
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_verifier_refuses_nonempty_output_before_writing(tmp_path):
    namespace = runpy.run_path(str(ROOT / 'report/scripts/verify_results.py'))
    original = tmp_path / 'results.json'
    original.write_text('historical evidence', encoding='utf-8')
    with pytest.raises(FileExistsError):
        namespace['prepare_output'](tmp_path)
    assert original.read_text(encoding='utf-8') == 'historical evidence'


def test_verifier_creates_new_output_directory(tmp_path):
    namespace = runpy.run_path(str(ROOT / 'report/scripts/verify_results.py'))
    output = namespace['prepare_output'](tmp_path / 'fresh')
    assert output.is_dir()
    assert list(output.iterdir()) == []
