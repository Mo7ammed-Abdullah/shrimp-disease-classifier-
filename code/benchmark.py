"""Benchmark the final models in one session, under the same conditions.

    python benchmark.py                      # default model list (below)
    python benchmark.py --runs mobilenet_v3_small_slim__strong feathernetx
    python benchmark.py --skip-accuracy      # latency and size only (fold 1)

For each model it measures, on this computer:
  - size on disk: FP32 checkpoint, INT8 (PyTorch), ONNX FP32, ONNX INT8
  - CPU latency at batch 1, with all CPU threads and with 1 thread, for
    PyTorch FP32, PyTorch INT8, ONNX Runtime FP32 and ONNX Runtime INT8
  - GPU latency at batch 1 (PyTorch FP32), if a GPU is present
  - test accuracy of the INT8 models, per fold, on the cleaned test set

INT8 is post-training static quantization (weights and activations): PyTorch
FX graph mode and ONNX Runtime (QDQ, per-channel weights). Calibration uses
256 images from the fold's training split.

Mixed precision, chosen on validation data: MobileNetV3 fine-tuned here has a
few extreme activations in its first blocks, and plain INT8 collapses it to
near chance. So, per fold and per route, the first k blocks (from the input
on) stay in FP32, with k the smallest value whose INT8 accuracy on that fold's
VALIDATION split is within 1 point of FP32 (k = 0 means plain INT8). Test
images are never used for this choice. The same rule is applied to every model.

Timing is interleaved: every variant is timed in short blocks, round-robin,
and the reported value is the median over all blocks. Close other programs and
keep the laptop on mains power. Results go to outputs/benchmark/<timestamp>/.
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import logging
import platform
import random
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from dataset import CLASSES, ROOT, ShrimpDataset, build_cache, load_table
from models import build_model
from rescore import scores

# Quantized PyTorch ops and the ONNX quantizer print many internal warnings
# (deprecation notices, per-op notes); they would bury the results.
for category in (UserWarning, DeprecationWarning, FutureWarning):
    warnings.filterwarnings('ignore', category=category)
logging.getLogger().setLevel(logging.ERROR)

OUTPUTS = ROOT / 'outputs'
DEFAULT_RUNS = ['mobilenet_v3_small_slim__strong', 'mobilenet_v3_small', 'feathernetx']   # teacher checkpoints were deleted
NO_QUANT = {'convnext_tiny', 'mobilevit_xxs__strong'}   # FP32 timings only, no INT8
CALIB_IMAGES = 256
MAX_FP32_BLOCKS = 4                     # never keep more than this many leading blocks in FP32
VAL_TOLERANCE = 0.01                    # INT8 val accuracy may be at most 1 point below FP32
BLOCKS, RUNS_PER_BLOCK, WARMUP = 7, 30, 10


# ---------------------------------------------------------------- runs and data
def find_run(view, name):
    base = OUTPUTS / view / name
    done = sorted(d for d in base.glob('*') if (d / 'summary.json').is_file()) if base.is_dir() else []
    if not done:
        raise FileNotFoundError(f'No finished run in {base}')
    return done[-1]


def load_fold_model(run, cfg, fold):
    model = build_model(cfg['model'], len(CLASSES), pretrained=False)
    state = torch.load(run / f'fold{fold}' / 'best_model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def stacked(rows, view, size, cache_side, batch=32):
    dataset = ShrimpDataset(rows, view, size, None, cache_side)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0)
    images, labels = zip(*[(x, y) for x, y in loader])
    return list(images), torch.cat(labels).numpy()


def fold_data(rows, fold, view, size, cache_side):
    key = f'fold{fold}'
    train = [r for r in rows if r[key] == 'train']
    calib_rows = random.Random(fold).sample(train, min(CALIB_IMAGES, len(train)))
    calib, _ = stacked(calib_rows, view, size, cache_side)
    val_x, val_y = stacked([r for r in rows if r[key] == 'val'], view, size, cache_side)
    test_x, test_y = stacked([r for r in rows if r[key] == 'test'], view, size, cache_side)
    return calib, (val_x, val_y), (test_x, test_y)


def nbytes(obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getbuffer().nbytes


def quant_blocks(model_name, model):
    """Ordered blocks from the input on: (PyTorch module name, ONNX node-name prefix)."""
    if model_name.startswith('mobilenet_v3'):
        return [(f'net.features.{i}', f'/net/features/features.{i}/') for i in range(len(model.net.features))]
    if model_name == 'feathernetx':
        return [(n, '/' + n.replace('.', '/') + '/') for n in ('net.stem', 'net.stage1', 'net.stage2',
                                                               'net.stage3', 'net.stage4')]
    if model_name.startswith('shufflenet'):
        return [(n, '/' + n.replace('.', '/') + '/') for n in ('net.conv1', 'net.stage2', 'net.stage3',
                                                               'net.stage4')]
    return []


# ---------------------------------------------------------------- PyTorch INT8
ENGINE_ORDER = ('x86', 'fbgemm', 'onednn', 'qnnpack')
TORCH_ENGINE = None     # set in main()


def _quantize_fx(model, calib, engine, fp32_modules=()):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = engine
    mapping = get_default_qconfig_mapping(engine)
    for name in fp32_modules:
        mapping = mapping.set_module_name(name, None)
    prepared = prepare_fx(copy.deepcopy(model).cpu().eval(), mapping, (calib[0][:1],))
    with torch.inference_mode():
        for batch in calib:
            prepared(batch)
    return convert_fx(prepared)


def pick_torch_engine(candidates=ENGINE_ORDER):
    """First PyTorch INT8 engine that really works here. Some builds (e.g. some
    Windows wheels) list an engine as supported but cannot run it, so each
    candidate is tried on a tiny conv model. None if no engine works."""
    from torch import nn
    probe = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2))
    sample = [torch.rand(2, 3, 16, 16)]
    for engine in candidates:
        if engine not in torch.backends.quantized.supported_engines:
            continue
        try:
            with torch.inference_mode():
                _quantize_fx(probe, sample, engine)(sample[0])
            return engine
        except Exception:
            continue
    return None


def quantize_torch(model, calib, fp32_modules=()):
    """INT8 PyTorch model, or None (with a note) if it cannot be built here."""
    try:
        model_q = _quantize_fx(model, calib, TORCH_ENGINE, fp32_modules)
        with torch.inference_mode():
            model_q(calib[0][:1])
        return model_q
    except Exception as error:
        print(f'   PyTorch INT8 not available for this model ({type(error).__name__}: {str(error)[:120]})')
        return None


# ---------------------------------------------------------------- ONNX
def export_onnx(model, size, path):
    example = torch.zeros(1, 3, size, size)
    kwargs = dict(input_names=['input'], output_names=['logits'],
                  dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17)
    try:
        torch.onnx.export(copy.deepcopy(model).cpu().eval(), (example,), str(path), dynamo=False, **kwargs)
    except TypeError:   # older PyTorch without the dynamo argument
        torch.onnx.export(copy.deepcopy(model).cpu().eval(), (example,), str(path), **kwargs)


def prepare_onnx(fp32_path):
    """ONNX Runtime's pre-processing (shape inference, graph optimisation). The
    optimisation splits some ops (e.g. HardSwish -> HardSigmoid + Mul) into new
    nodes without names; they are named after the node that feeds them, so that
    block-wise exclusion by name prefix still covers them."""
    import onnx
    from onnxruntime.quantization.shape_inference import quant_pre_process
    prepared = fp32_path.with_name(fp32_path.stem + '_prep.onnx')
    quant_pre_process(str(fp32_path), str(prepared))
    graph_model = onnx.load(str(prepared))
    producer = {out: node.name for node in graph_model.graph.node for out in node.output}
    for i, node in enumerate(graph_model.graph.node):
        if not node.name:
            sources = [producer.get(t) or t for t in node.input]
            source = next((s for s in sources if s.startswith('/')), f'/node{i}')
            node.name = source.rsplit('/', 1)[0] + f'/{node.op_type}_{i}'
    onnx.save(graph_model, str(prepared))
    return prepared


def quantize_onnx(prepared_path, int8_path, calib, fp32_prefixes=()):
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.items = iter([{'input': b[i:i + 1].numpy()} for b in calib for i in range(len(b))])

        def get_next(self):
            return next(self.items, None)

    exclude = []
    if fp32_prefixes:
        names = [n.name for n in onnx.load(str(prepared_path)).graph.node]
        # the input normalisation (/Sub, /Div) stays FP32 together with the first blocks
        exclude = [n for n in names if n in ('/Sub', '/Div') or n.startswith(tuple(fp32_prefixes))]
    quantize_static(str(prepared_path), str(int8_path), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_exclude=exclude)


def ort_session(path, threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


# ---------------------------------------------------------------- prediction
def predict_torch(model, images):
    out = []
    with torch.inference_mode():
        for batch in images:
            out.append(model(batch).float().softmax(1).cpu().numpy())
    return np.concatenate(out)


def predict_ort(session, images):
    out = []
    for batch in images:
        logits = session.run(None, {'input': batch.numpy()})[0]
        out.append(torch.from_numpy(logits).softmax(1).numpy())
    return np.concatenate(out)


def accuracy(prob, y):
    return float((prob.argmax(1) == y).mean())


# ---------------------------------------------------------------- INT8 with validation-chosen FP32 blocks
def int8_torch(model, blocks, calib, val, fp32_val_acc):
    """(INT8 model, k, val accuracy). Smallest k meeting the tolerance, else the best k."""
    best = None
    for k in range(0, min(MAX_FP32_BLOCKS, len(blocks)) + 1):
        model_q = quantize_torch(model, calib, [b[0] for b in blocks[:k]])
        if model_q is None:
            return None, None, None
        acc = accuracy(predict_torch(model_q, val[0]), val[1])
        if best is None or acc > best[2]:
            best = (model_q, k, acc)
        if acc >= fp32_val_acc - VAL_TOLERANCE:
            return model_q, k, acc
    return best


def int8_onnx(prepared, out_path, blocks, calib, val, fp32_val_acc, threads):
    """(path, k, val accuracy), same rule as int8_torch."""
    trials = []
    for k in range(0, min(MAX_FP32_BLOCKS, len(blocks)) + 1):
        trial = out_path.with_name(f'{out_path.stem}_k{k}.onnx')
        quantize_onnx(prepared, trial, calib, [b[1] for b in blocks[:k]])
        acc = accuracy(predict_ort(ort_session(trial, threads), val[0]), val[1])
        trials.append((trial, k, acc))
        if acc >= fp32_val_acc - VAL_TOLERANCE:
            break
    good = [t for t in trials if t[2] >= fp32_val_acc - VAL_TOLERANCE]
    chosen = good[0] if good else max(trials, key=lambda t: t[2])
    chosen[0].replace(out_path)
    for trial, _, _ in trials:
        trial.unlink(missing_ok=True)
    return out_path, chosen[1], chosen[2]


# ---------------------------------------------------------------- timing
def timed_block(call, sync=False):
    times = []
    for _ in range(RUNS_PER_BLOCK):
        if sync:
            torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        if sync:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return times


def time_variants(variants):
    """variants: {key: (call, sync)}. Interleaved blocks; returns median and p90 per key."""
    for call, _ in variants.values():
        for _ in range(WARMUP):
            call()
    samples = {key: [] for key in variants}
    for _ in range(BLOCKS):
        for key, (call, sync) in variants.items():
            samples[key] += timed_block(call, sync)
    return {key: (float(np.median(v)), float(np.percentile(v, 90))) for key, v in samples.items()}


# ---------------------------------------------------------------- main
def main():
    global TORCH_ENGINE
    p = argparse.ArgumentParser(description='Benchmark final models (latency, size, INT8 accuracy).')
    p.add_argument('--runs', nargs='+', default=DEFAULT_RUNS, help='run folder names under outputs/<view>/')
    p.add_argument('--view', default=C.DATASET_VIEW, choices=['original', 'segmented'])
    p.add_argument('--skip-accuracy', action='store_true', help='latency and size only (fold 1)')
    p.add_argument('--no-onnx', action='store_true', help='skip ONNX Runtime')
    p.add_argument('--split', default='grouped', choices=['grouped', 'cv5', 'cv5s', 'final', 'combined', 'folds5'],
                   help="whose runs to time: 'cv5' reads outputs_cv5/")
    p.add_argument('--fp32-only', action='store_true', help='FP32 latency and size only (no INT8 study)')
    a = p.parse_args()
    global OUTPUTS
    if a.split != 'grouped':
        OUTPUTS = ROOT / f'outputs_{a.split}'

    TORCH_ENGINE = pick_torch_engine()
    if TORCH_ENGINE is None:
        print('PyTorch INT8: no working quantization engine in this PyTorch build; '
              'PyTorch INT8 rows are skipped (ONNX Runtime INT8 still runs).')
    use_onnx = not a.no_onnx
    if use_onnx:
        try:
            import onnxruntime as ort
            ort.set_default_logger_severity(3)
        except ImportError:
            print('onnxruntime not installed: skipping ONNX (pip install onnx onnxruntime onnxscript)')
            use_onnx = False
    gpu = torch.cuda.is_available()
    all_threads = torch.get_num_threads()
    out_dir = OUTPUTS / 'benchmark' / datetime.now().strftime('%Y%m%d_%H%M%S')
    (out_dir / 'models').mkdir(parents=True)
    env = {'cpu': platform.processor() or platform.machine(), 'cpu_threads_all': all_threads,
           'torch_int8_engine': TORCH_ENGINE,
           'gpu': torch.cuda.get_device_name(0) if gpu else None, 'torch': torch.__version__,
           'onnxruntime': __import__('onnxruntime').__version__ if use_onnx else None,
           'view': a.view, 'blocks': BLOCKS, 'runs_per_block': RUNS_PER_BLOCK, 'calib_images': CALIB_IMAGES,
           'fp32_block_rule': f'smallest k <= {MAX_FP32_BLOCKS} with INT8 val accuracy >= FP32 val - '
                              f'{VAL_TOLERANCE}, chosen per fold and route on the validation split'}
    (out_dir / 'environment.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    print(f'CPU: {env["cpu"]} ({all_threads} threads) | GPU: {env["gpu"]} | torch {torch.__version__}'
          + (f' | onnxruntime {env["onnxruntime"]}' if use_onnx else '')
          + f' | PyTorch INT8 engine: {TORCH_ENGINE}')
    print(f'Results: {out_dir}\n')

    rows = load_table(exclude=C.USE_EXCLUSIONS, split=a.split)
    cache_side = None
    if C.CACHE_IMAGES and not a.fp32_only:
        build_cache(rows, a.view, C.CACHE_MAX_SIDE)
        cache_side = C.CACHE_MAX_SIDE

    size_rows, latency_rows, accuracy_rows = [], [], []
    for name in a.runs:
        run = find_run(a.view, name)
        cfg = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
        size = cfg['image_size']
        quant = name not in NO_QUANT and not a.fp32_only
        print(f'== {name} ({cfg["model"]}, {size} px) from {run.relative_to(ROOT)}')
        folds = (1,) if a.skip_accuracy else (1, 2, 3)
        timing = {}
        for fold in (folds if quant else (1,)):
            model = load_fold_model(run, cfg, fold)
            if not quant:
                timing = {'model': model}
                break
            calib, val, test = fold_data(rows, fold, a.view, size, cache_side)
            blocks = quant_blocks(cfg['model'], model)
            fp32_val = accuracy(predict_torch(model, val[0]), val[1])
            preds, chosen = {'FP32 (PyTorch)': predict_torch(model, test[0])}, {'FP32 (PyTorch)': ('', fp32_val)}
            q_model = None
            if TORCH_ENGINE:
                q_model, k, v_acc = int8_torch(model, blocks, calib, val, fp32_val)
                if q_model is not None:
                    preds['INT8 (PyTorch)'] = predict_torch(q_model, test[0])
                    chosen['INT8 (PyTorch)'] = (k, v_acc)
            onnx32 = onnx8 = None
            if use_onnx:
                onnx32 = out_dir / 'models' / f'{name}_fold{fold}_fp32.onnx'
                export_onnx(model, size, onnx32)
                prepared = prepare_onnx(onnx32)
                onnx8, k, v_acc = int8_onnx(prepared, out_dir / 'models' / f'{name}_fold{fold}_int8.onnx',
                                            blocks, calib, val, fp32_val, all_threads)
                prepared.unlink(missing_ok=True)
                preds['INT8 (ONNX Runtime)'] = predict_ort(ort_session(onnx8, all_threads), test[0])
                chosen['INT8 (ONNX Runtime)'] = (k, v_acc)
            for variant, prob in preds.items():
                s = scores(test[1], prob)
                k, v_acc = chosen[variant]
                accuracy_rows.append({'run': name, 'fold': fold, 'variant': variant, 'images': len(test[1]),
                                      'accuracy': round(s['accuracy'], 4), 'macro_f1': round(s['macro_f1'], 4),
                                      'val_accuracy': round(v_acc, 4), 'fp32_leading_blocks': k,
                                      'fp32_block_names': ' '.join(b[0] for b in blocks[:k]) if k else ''})
            print(f'   fold {fold}: ' + ', '.join(
                f'{r["variant"]} {r["accuracy"]:.4f}' + (f' (k={r["fp32_leading_blocks"]})'
                                                        if r['variant'] != 'FP32 (PyTorch)' else '')
                for r in accuracy_rows[-len(preds):]))
            if fold == 1:
                timing = {'model': model, 'q_model': q_model, 'onnx32': onnx32, 'onnx8': onnx8}
            else:   # only fold 1's files are kept
                for path in (onnx32, onnx8):
                    if path is not None:
                        path.unlink(missing_ok=True)

        # ---- sizes (fold 1)
        model = timing['model']
        artifacts = {'fp32_checkpoint': nbytes(model.state_dict())}
        if timing.get('q_model') is not None:
            artifacts['int8_pytorch'] = nbytes(timing['q_model'].state_dict())
        if use_onnx and not quant:
            timing['onnx32'] = out_dir / 'models' / f'{name}_fold1_fp32.onnx'
            export_onnx(model, size, timing['onnx32'])
        if timing.get('onnx32') is not None:
            artifacts['onnx_fp32'] = timing['onnx32'].stat().st_size
        if timing.get('onnx8') is not None:
            artifacts['onnx_int8'] = timing['onnx8'].stat().st_size
        for kind, value in artifacts.items():
            size_rows.append({'run': name, 'artifact': kind, 'size_MB': round(value / 1e6, 3)})
            print(f'   size {kind:16s} {value / 1e6:6.2f} MB')

        # ---- latency (batch 1, fold-1 models)
        x = torch.rand(1, 3, size, size)
        feed = {'input': x.numpy()}
        for label, threads in (('all threads', all_threads), ('1 thread', 1)):
            torch.set_num_threads(threads)
            cpu_model = copy.deepcopy(model).cpu()
            variants = {'PyTorch FP32': (lambda m=cpu_model: m(x), False)}
            if timing.get('q_model') is not None:
                variants['PyTorch INT8'] = (lambda m=timing['q_model']: m(x), False)
            if timing.get('onnx32') is not None:
                s32 = ort_session(timing['onnx32'], threads)
                variants['ONNX Runtime FP32'] = (lambda s=s32: s.run(None, feed), False)
            if timing.get('onnx8') is not None:
                s8 = ort_session(timing['onnx8'], threads)
                variants['ONNX Runtime INT8'] = (lambda s=s8: s.run(None, feed), False)
            with torch.inference_mode():
                result = time_variants(variants)
            for key, (median, p90) in result.items():
                latency_rows.append({'run': name, 'device': f'CPU ({label})', 'variant': key,
                                     'median_ms': round(median, 2), 'p90_ms': round(p90, 2)})
                print(f'   CPU {label:11s} {key:18s} {median:7.2f} ms (p90 {p90:.2f})')
        torch.set_num_threads(all_threads)
        if gpu:
            gpu_model = copy.deepcopy(model).cuda()
            xg = x.cuda()
            with torch.inference_mode():
                result = time_variants({'PyTorch FP32': (lambda: gpu_model(xg), True)})
            median, p90 = result['PyTorch FP32']
            latency_rows.append({'run': name, 'device': 'GPU', 'variant': 'PyTorch FP32',
                                 'median_ms': round(median, 2), 'p90_ms': round(p90, 2)})
            print(f'   GPU             PyTorch FP32       {median:7.2f} ms (p90 {p90:.2f})')
            del gpu_model
            torch.cuda.empty_cache()
        print()

    # ---- write results
    def write(path, data):
        if data:
            with path.open('w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    write(out_dir / 'sizes.csv', size_rows)
    write(out_dir / 'latency.csv', latency_rows)
    write(out_dir / 'int8_accuracy_per_fold.csv', accuracy_rows)

    summary = []
    for name in a.runs:
        stats = json.loads((find_run(a.view, name) / 'model_stats.json').read_text(encoding='utf-8'))
        row = {'run': name, 'params_M': round(stats['parameters'] / 1e6, 4),
               'gflops_fvcore': round(stats['gflops_fvcore'], 4) if stats.get('gflops_fvcore') else ''}
        for r in size_rows:
            if r['run'] == name:
                row[f'size_MB_{r["artifact"]}'] = r['size_MB']
        for r in latency_rows:
            if r['run'] == name:
                row[f'{r["device"]} {r["variant"]} ms'] = r['median_ms']
        for variant in ('FP32 (PyTorch)', 'INT8 (PyTorch)', 'INT8 (ONNX Runtime)'):
            mine = [r for r in accuracy_rows if r['run'] == name and r['variant'] == variant]
            if mine:
                accs = [r['accuracy'] for r in mine]
                row[f'acc {variant} mean'] = round(float(np.mean(accs)), 4)
                row[f'acc {variant} std'] = round(float(np.std(accs, ddof=1)), 4) if len(accs) > 1 else 0.0
                if variant != 'FP32 (PyTorch)':
                    row[f'{variant} FP32 leading blocks per fold'] = ' '.join(
                        str(r['fp32_leading_blocks']) for r in mine)
        summary.append(row)
    fields = []
    for row in summary:
        fields += [k for k in row if k not in fields]
    with (out_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields, restval='')
        writer.writeheader()
        writer.writerows(summary)
    print(f'Done. Summary: {out_dir / "summary.csv"}')


if __name__ == '__main__':
    main()
