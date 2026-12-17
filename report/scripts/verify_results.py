"""Collect report evidence using the project's existing NumPy implementation.

Run from the repository root: python report/scripts/verify_results.py
Does not train, update the checkpoint, or overwrite existing report figures.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import contextlib
import hashlib
import io
import json
import platform
import runpy
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lenet5.data import DataLoader, ImagePreprocessor
from lenet5.metrics import evaluate_model
from lenet5.model import ModernLeNet5
from train_mnist import download_and_parse_mnist


def prepare_output(path):
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Use a new or empty evidence directory: {output}')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'report' / 'verification-current')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'best_modern_lenet5.npz')
    parser.add_argument('--preprocessing', type=Path,
                        help='Training run preprocessing.json; omit for the historical full MNIST split.')
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.resolve(strict=True)
    output = prepare_output(args.output_dir)
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    start = time.perf_counter()
    X_full, y_full, X_test, y_test = download_and_parse_mnist(str(ROOT / 'data'))
    train_counts = np.bincount(y_full, minlength=10).tolist()
    X_train, y_train, X_val, y_val = ImagePreprocessor.train_val_split(
        X_full, y_full, val_ratio=0.1, seed=42
    )
    del X_full
    preprocessor = ImagePreprocessor().fit(X_train)
    if args.preprocessing is not None:
        saved = json.loads(args.preprocessing.read_text(encoding='utf-8'))
        if saved.get('pixel_scale', 255.0) != 255.0:
            raise ValueError('This verifier expects preprocessing fitted on MNIST pixels divided by 255')
        preprocessor.mean = np.asarray(saved['mean'], dtype=np.float64)
        preprocessor.std = np.asarray(saved['std'], dtype=np.float64)
        preprocessor.eps = float(saved['eps'])
        if (preprocessor.mean.shape != (1, 1, 1, 1) or preprocessor.std.shape != (1, 1, 1, 1)
                or not np.all(np.isfinite(preprocessor.mean))
                or not np.all(np.isfinite(preprocessor.std)) or np.any(preprocessor.std < 0)
                or not np.isfinite(preprocessor.eps) or preprocessor.eps <= 0):
            raise ValueError('Invalid MNIST preprocessing metadata')
    split_counts = {
        'train': np.bincount(y_train, minlength=10).tolist(),
        'validation': np.bincount(y_val, minlength=10).tolist(),
        'test': np.bincount(y_test, minlength=10).tolist(),
    }
    del X_train
    model = ModernLeNet5()
    model.load_weights(str(checkpoint))
    summary = model.summary((1, 1, 28, 28))
    (output / 'model_summary.txt').write_text(summary, encoding='utf-8')
    results = {}
    for name, X, y in [('validation', X_val, y_val), ('test', X_test, y_test)]:
        normalized = preprocessor.transform(X)
        loss, metrics, cm = evaluate_model(
            model, DataLoader(normalized, y, batch_size=256, shuffle=False)
        )
        results[name] = {
            'loss': loss,
            'metrics': {k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in metrics.items()},
            'confusion_matrix': cm.tolist(),
            'correct': int(np.trace(cm)),
            'incorrect': int(cm.sum() - np.trace(cm)),
        }
        print(f'{name}: loss={loss:.10f}, accuracy={metrics["accuracy"]:.8f}, '
              f'macro_f1={metrics["macro_f1"]:.8f}, '
              f'top3={metrics["top3_accuracy"]:.8f}', flush=True)
        del normalized
    namespace = runpy.run_path(str(ROOT / 'tests' / 'test_gradcheck.py'))
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        namespace['run_numerical_verification']()
        gradient_results = namespace['run_gradient_check']()
    gradient_log = capture.getvalue()
    (output / 'gradient_check.txt').write_text(gradient_log, encoding='utf-8')
    failed = not all(group['passed'] for group in gradient_results)
    payload = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(),
        'numpy': np.__version__,
        'checkpoint': checkpoint.name,
        'checkpoint_sha256': checksum,
        'normalization_mean': preprocessor.mean.ravel().tolist(),
        'normalization_std': preprocessor.std.ravel().tolist(),
        'normalization_eps': preprocessor.eps,
        'original_train_class_counts': train_counts,
        'split_class_counts': split_counts,
        'parameter_count': sum(p.size for layer in model.layers for p in layer.params.values()),
        'gradient_check_pass_groups': sum(group['passed'] for group in gradient_results),
        'gradient_results': gradient_results,
        'preprocessing_source': str(args.preprocessing) if args.preprocessing else 'fit on historical MNIST train split, seed 42',
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__).resolve(), ROOT / 'tests/test_gradcheck.py',
                                    ROOT / 'train_mnist.py', *sorted((ROOT / 'lenet5').glob('*.py'))]},
        'data_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted((ROOT / 'data').glob('*.gz'))},
        'gradient_check_failed': failed,
        'evaluations': results,
        'verification_elapsed_seconds': time.perf_counter() - start,
        'notes': [
            'Evaluation of existing checkpoint; no retraining performed.',
            'Training curve image exists but raw epoch history is not stored in repository.',
            'Gradient checking covers the small numerical network, not every possible layer configuration.',
            'Verification elapsed time is not training time or an inference benchmark.',
        ],
    }
    (output / 'results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Parameters: {payload["parameter_count"]}; gradient groups passed: '
          f'{payload["gradient_check_pass_groups"]}; any failed: {failed}', flush=True)
    print(f'Evidence saved in {output}', flush=True)
    if failed or payload['gradient_check_pass_groups'] != 11:
        raise SystemExit('Gradient verification did not pass all 11 groups.')


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()
