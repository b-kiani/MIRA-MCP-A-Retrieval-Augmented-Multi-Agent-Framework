import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import rankdata


MODELS = ('resnet18', 'densenet121')
TASKS = ('pneumoniamnist', 'kvasir_landmarks', 'kvasir_pathological', 'kvasir_quality', 'kvasir_therapeutic')
TEMPERATURE_BOUNDS = (0.05, 20.0)
ECE_BINS = 15
COVERAGE_TARGET = 0.80
RISK_TARGET = 0.05
WORK = Path(__file__).resolve().parents[1]


def file_sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_predictions(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        table = csv.DictReader(handle)
        names = tuple(column[6:] for column in table.fieldnames if column.startswith('logit_'))
        if len(names) < 2 or len(set(names)) != len(names):
            raise ValueError(f'{path}: invalid class columns')
        class_indices = {name: index for index, name in enumerate(names)}
        ids, labels, predicted, logits, probabilities = [], [], [], [], []
        for row in table:
            ids.append(row['image_id'])
            labels.append(class_indices[row['y_true']])
            predicted.append(class_indices[row['y_pred']])
            logits.append([float(row[f'logit_{name}']) for name in names])
            probabilities.append([float(row[f'prob_{name}']) for name in names])

    ids = np.asarray(ids, dtype=str)
    labels = np.asarray(labels, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if len(ids) == 0 or np.any(ids == '') or len(set(ids)) != len(ids):
        raise ValueError(f'{path}: missing or duplicate prediction IDs')
    if set(labels) != set(range(len(names))) or not np.isfinite(logits).all():
        raise ValueError(f'{path}: class missing or non-finite logits')
    if not np.array_equal(np.argmax(logits, axis=1), predicted):
        raise ValueError(f'{path}: stored predictions disagree with logits')
    if not np.allclose(np.exp(log_probabilities(logits, 1)), probabilities, atol=2e-7, rtol=2e-6):
        raise ValueError(f'{path}: stored probabilities disagree with logits')
    order = np.argsort(ids)
    return names, ids[order], labels[order], logits[order], probabilities[order]


def read_paired_split(directory, task, split):
    paths = {model: directory / f'{task}__{model}__{split}.csv' for model in MODELS}
    reference = read_predictions(paths[MODELS[0]])
    comparison = read_predictions(paths[MODELS[1]])
    if reference[0] != comparison[0] or not all(
        np.array_equal(first, second) for first, second in zip(reference[1:3], comparison[1:3])
    ):
        raise ValueError(f'{task}/{split}: paired models have different IDs, labels, or classes')
    names, ids, labels, _, _ = reference
    paired = tuple(zip(MODELS, (reference, comparison)))
    logits = {model: result[3] for model, result in paired}
    probabilities = {model: result[4] for model, result in paired}
    provenance = {model: {'file': path.name, 'sha256': file_sha256(path)} for model, path in paths.items()}
    return names, ids, labels, logits, probabilities, provenance


def unique_pneumonia_rows(array_dir, split, ids, labels):
    images = np.load(array_dir / f'{split}_images.npy', mmap_mode='r', allow_pickle=False)
    if images.shape != (len(ids), 224, 224) or images.dtype != np.uint8:
        raise ValueError(f'PneumoniaMNIST {split}: unexpected pixel array dimensions')
    if not np.array_equal(ids, [f'{split}_{index:05d}' for index in range(len(images))]):
        raise ValueError(f'PneumoniaMNIST {split}: prediction IDs do not match source indices')
    first_rows = {}
    for index, pixels in enumerate(images):
        digest = hashlib.sha256(pixels).digest()
        first = first_rows.setdefault(digest, index)
        if labels[first] != labels[index]:
            raise ValueError(f'PneumoniaMNIST {split}: duplicate image has contradictory labels')
    return np.asarray(list(first_rows.values())), set(first_rows)


def log_probabilities(logits, temperature):
    scaled = logits / temperature
    return scaled - logsumexp(scaled, axis=1, keepdims=True)


def negative_log_likelihood(log_prob, labels):
    return float(-np.mean(log_prob[np.arange(len(labels)), labels]))


def fit_temperature(logits, labels):
    def objective(log_temperature):
        return negative_log_likelihood(log_probabilities(logits, np.exp(log_temperature)), labels)

    bounds = np.log(TEMPERATURE_BOUNDS)
    optimum = minimize_scalar(objective, bounds=bounds, method='bounded', options={'xatol': 1e-10})
    if not optimum.success or not np.isfinite(optimum.fun):
        raise RuntimeError(f'Temperature fit failed: {optimum.message}')
    candidates = (0.0, float(optimum.x), *bounds)
    best = min(candidates, key=objective)
    return float(np.exp(best)), bool(np.any(np.isclose(best, bounds, atol=1e-6)))


def confidence_curve(confidence, mistakes):
    order = np.argsort(-confidence, kind='stable')
    scores = confidence[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    counts = ends + 1
    return scores[ends], counts, np.cumsum(mistakes[order])[ends]


def confidence_and_mistakes(prob, labels):
    return np.max(prob, axis=1), np.argmax(prob, axis=1) != labels


def classification_metrics(log_prob, labels):
    prob = np.exp(log_prob)
    confidence, mistakes = confidence_and_mistakes(prob, labels)
    by_bin = np.minimum(np.floor(confidence * ECE_BINS).astype(int), ECE_BINS - 1)
    bin_gap_sums = np.bincount(by_bin, weights=(~mistakes).astype(float) - confidence, minlength=ECE_BINS)
    one_hot = np.eye(prob.shape[1])[labels]
    _, accepted, errors = confidence_curve(confidence, mistakes)
    coverage = accepted / len(labels)
    return {
        'nll': negative_log_likelihood(log_prob, labels),
        'brier': float(np.mean(np.sum((prob - one_hot) ** 2, axis=1))),
        'ece': float(np.sum(np.abs(bin_gap_sums)) / len(labels)),
        'accuracy': float(np.mean(~mistakes)),
        'aurc': float(np.dot(np.diff(np.r_[0.0, coverage]), errors / accepted)),
    }


def measure_policy(confidence, mistakes, threshold):
    selected = confidence >= threshold if threshold is not None else np.zeros(len(confidence), dtype=bool)
    accepted = int(np.sum(selected))
    errors = int(np.sum(mistakes[selected]))
    return {
        'accepted': accepted,
        'total': len(confidence),
        'coverage': accepted / len(confidence),
        'errors': errors,
        'risk': errors / accepted if accepted else None,
    }


def fit_policies(validation_prob, validation_labels):
    confidence, mistakes = confidence_and_mistakes(validation_prob, validation_labels)
    thresholds, accepted, errors = confidence_curve(confidence, mistakes)
    min_count = min(len(confidence), max(25, int(np.ceil(0.10 * len(confidence)))))
    at_coverage = int(np.searchsorted(accepted, int(np.ceil(COVERAGE_TARGET * len(confidence)))))
    risk_feasible = np.flatnonzero((errors / accepted <= RISK_TARGET) & (accepted >= min_count))
    policies = {
        'target_coverage': {
            'target': COVERAGE_TARGET,
            'min_validation_accepted': None,
            'threshold': float(thresholds[at_coverage]),
            'status': 'fitted',
        },
        'target_risk': {
            'target': RISK_TARGET,
            'min_validation_accepted': min_count,
            'threshold': float(thresholds[risk_feasible[-1]]) if len(risk_feasible) else None,
            'status': 'fitted' if len(risk_feasible) else 'unattainable_on_validation',
        },
    }
    for policy in policies.values():
        policy['val'] = measure_policy(confidence, mistakes, policy['threshold'])
    return policies


def auc_by_rows(prob, labels, positive_classes, rows):
    sample_labels = labels[rows]
    aucs = []
    for index in positive_classes:
        positive = sample_labels == index
        n_pos = np.sum(positive, axis=-1)
        n_neg = rows.shape[-1] - n_pos
        if np.any((n_pos == 0) | (n_neg == 0)):
            raise ValueError('AUC requires positives and negatives in each sample')
        ranks = rankdata(prob[rows, index], method='average', axis=-1)
        rank_sum = np.sum(np.where(positive, ranks, 0.0), axis=-1)
        aucs.append((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return np.mean(aucs, axis=0)


def paired_auc(raw, calibrated, labels, names, replicates, seed):
    positive_classes = (1,) if len(names) == 2 else range(len(names))
    rows = np.arange(len(labels))
    point = np.asarray([auc_by_rows(raw[model], labels, positive_classes, rows) for model in MODELS])
    calibrated_point = {
        model: float(auc_by_rows(calibrated[model], labels, positive_classes, rows)) for model in MODELS
    }
    rng = np.random.default_rng(seed)
    label_groups = [np.flatnonzero(labels == label) for label in range(len(names))]
    samples = np.empty((replicates, len(MODELS)), dtype=float)
    for start in range(0, replicates, 100):
        stop = min(start + 100, replicates)
        sampled_rows = np.column_stack([
            rng.choice(group, size=(stop - start, len(group)), replace=True) for group in label_groups
        ])
        for column, model in enumerate(MODELS):
            samples[start:stop, column] = auc_by_rows(raw[model], labels, positive_classes, sampled_rows)

    def interval(estimate, values):
        lower, upper = np.percentile(values, [2.5, 97.5])
        return {'estimate': float(estimate), 'lower_95': float(lower), 'upper_95': float(upper)}

    return {
        'definition': ('binary AUROC' if len(names) == 2 else 'macro one-vs-rest AUROC'),
        'positive_class': names[1] if len(names) == 2 else None,
        'raw_with_bootstrap': {
            model: interval(point[column], samples[:, column]) for column, model in enumerate(MODELS)
        },
        'calibrated_point': calibrated_point,
        'paired_raw_densenet121_minus_resnet18': interval(point[1] - point[0], samples[:, 1] - samples[:, 0]),
        'seed': seed,
    }


def evaluate_task(task, directory, pneumonia_arrays, replicates, seed):
    names, val_ids, val_labels, val_logits, _, val_inputs = read_paired_split(directory, task, 'val')
    test_names, test_ids, test_labels, test_logits, raw_test, test_inputs = read_paired_split(directory, task, 'test')
    if names != test_names or set(val_ids) & set(test_ids):
        raise ValueError(f'{task}: validation/test overlap or class mismatch')
    val_original_n, test_original_n = len(val_ids), len(test_ids)
    duplicate_content_overlap = None
    if task == 'pneumoniamnist':
        val_keep, val_hashes = unique_pneumonia_rows(pneumonia_arrays, 'val', val_ids, val_labels)
        test_keep, test_hashes = unique_pneumonia_rows(pneumonia_arrays, 'test', test_ids, test_labels)
        duplicate_content_overlap = len(val_hashes & test_hashes)
        if duplicate_content_overlap:
            raise ValueError('PneumoniaMNIST: duplicate image content in validation and test')
        val_logits = {model: values[val_keep] for model, values in val_logits.items()}
        test_logits = {model: values[test_keep] for model, values in test_logits.items()}
        raw_test = {model: values[test_keep] for model, values in raw_test.items()}
        val_labels, test_labels = val_labels[val_keep], test_labels[test_keep]

    calibrated_test = {}
    model_results = {}
    for model in MODELS:
        temperature, at_bound = fit_temperature(val_logits[model], val_labels)
        model_result = {'temperature': temperature, 'temperature_at_search_bound': at_bound, 'versions': {}}
        for version, scale in [('raw', 1.0), ('temperature_scaled', temperature)]:
            val_log = log_probabilities(val_logits[model], scale)
            policies = fit_policies(np.exp(val_log), val_labels)
            test_log = log_probabilities(test_logits[model], scale)
            probabilities = np.exp(test_log)
            confidence, mistakes = confidence_and_mistakes(probabilities, test_labels)
            for name, policy in policies.items():
                policy['test'] = measure_policy(confidence, mistakes, policy['threshold'])
                observed = policy['test']['coverage' if name == 'target_coverage' else 'risk']
                if policy['threshold'] is None or observed is None:
                    policy['test_target_met'] = None
                elif name == 'target_coverage':
                    policy['test_target_met'] = observed >= COVERAGE_TARGET
                else:
                    policy['test_target_met'] = observed <= RISK_TARGET
            model_result['versions'][version] = {
                'val': classification_metrics(val_log, val_labels),
                'test': classification_metrics(test_log, test_labels),
                'policies': policies,
            }
            if version == 'temperature_scaled':
                calibrated_test[model] = probabilities
        model_results[model] = model_result

    return {
        'classes': names,
        'input_predictions': {'val': val_inputs, 'test': test_inputs},
        'overlap_validation_test_ids': 0,
        'overlap_validation_test_exact_pixels': duplicate_content_overlap,
        'unit': ('distinct image pixels' if task == 'pneumoniamnist' else 'image ID'),
        'val_original_rows': val_original_n,
        'test_original_rows': test_original_n,
        'val_n': len(val_labels),
        'test_n': len(test_labels),
        'models': model_results,
        'auc': paired_auc(raw_test, calibrated_test, test_labels, names, replicates, seed),
    }


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results(directory, results):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'calibration_results.json').write_text(
        json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8'
    )
    rows, policies = [], []
    for task, result in results['tasks'].items():
        for model, model_result in result['models'].items():
            for version, stats in model_result['versions'].items():
                info = {'task': task, 'model': model, 'version': version}
                raw = version == 'raw'
                auc = result['auc']['raw_with_bootstrap'][model] if raw else {}
                rows.append({
                    **info, 'val_n': result['val_n'], 'test_n': result['test_n'],
                    'temperature': 1.0 if raw else model_result['temperature'],
                    **{f'val_{key}': value for key, value in stats['val'].items()},
                    **{f'test_{key}': value for key, value in stats['test'].items()},
                    'test_auc': auc.get('estimate', result['auc']['calibrated_point'][model]),
                    'test_auc_lower_95': auc.get('lower_95'), 'test_auc_upper_95': auc.get('upper_95'),
                })
                for name, policy in stats['policies'].items():
                    policies.append({
                        **info, 'policy': name, 'target': policy['target'], 'status': policy['status'],
                        'threshold': policy['threshold'], 'min_validation_accepted': policy['min_validation_accepted'],
                        'test_target_met': policy['test_target_met'],
                        **{f'val_{key}': value for key, value in policy['val'].items()},
                        **{f'test_{key}': value for key, value in policy['test'].items()},
                    })
    write_csv(directory / 'calibration_summary.csv', rows)
    write_csv(directory / 'calibration_policies.csv', policies)


def main():
    cli = argparse.ArgumentParser(description='Verify held-out calibration and selective classification.')
    cli.add_argument('--pneumonia-predictions', type=Path,
                     default=WORK / 'mira-additional-runs' / 'pneumoniamnist_full' / 'predictions')
    cli.add_argument('--pneumonia-arrays', type=Path,
                     default=WORK / 'mira-additional-inputs' / 'pneumoniamnist')
    cli.add_argument('--kvasir-predictions', type=Path,
                     default=WORK / 'mira-kvasir-full' / 'full' / 'predictions')
    cli.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument('--bootstrap-replicates', type=int, default=2000)
    cli.add_argument('--seed', type=int, default=20261201)
    args = cli.parse_args()
    if args.bootstrap_replicates < 100:
        cli.error('--bootstrap-replicates must be at least 100')
    results = {
        'definitions': {
            'nll': 'Mean negative natural log of the predicted probability of the true class.',
            'brier': 'Mean per-image sum over classes of squared error against one-hot labels. For binary outcomes this is twice the positive-class-only Brier score.',
            'ece': 'Top-label absolute accuracy-confidence gap, weighted by counts across 15 equal-width bins over [0, 1].',
            'aurc': 'Area under the empirical selective risk-coverage curve using right-endpoint risks and accepting all tied confidence scores together. Lower is better. Held-out AURC is descriptive.',
            'temperature': 'Bounded scalar temperature fitted by minimizing validation NLL using fixed logits. Search also evaluates T=1 and both endpoints.',
            'target_coverage': 'Highest validation threshold that accepts at least 80% of validation images. Reapply this threshold unchanged to test.',
            'target_risk': 'Highest validation coverage with at most 5% observed selective error and at least max(25, ceil(10% of validation images)) accepted, capped at validation size. If unattainable, no threshold is deployed and risk is undefined. This empirical policy has no guaranteed future error rate.',
            'rejection': 'Accept top-label confidence >= threshold. Coverage is fraction accepted. Risk is misclassification fraction among accepted, undefined when none are accepted.',
            'auc_scores': 'Raw AUROC uses the stored prediction probabilities to reproduce the original notebook ranking. Calibrated AUROC uses float64 probabilities reconstructed from logits and can have different numerical ties. For binary outputs, scalar temperature preserves the ordering of logit margins.',
            'auc_uncertainty': 'Percentile 95% bootstrap intervals from shared test-image draws for both models, resampled within each class. Intervals apply to raw AUROC, with no adjustments across tasks. They do not quantify patient-level uncertainty.',
            'deduplication': 'PneumoniaMNIST uses SHA-256 of original 224x224 pixel arrays, keeping the lowest split index for a repeated image. Hyper-Kvasir verifies distinct image IDs only. Individual images cannot establish patient-level independence.',
        },
        'software': {'numpy': np.__version__, 'scipy': scipy.__version__},
        'temperature_bounds': TEMPERATURE_BOUNDS,
        'bootstrap_replicates': args.bootstrap_replicates,
        'tasks': {},
    }
    for task_index, task in enumerate(TASKS):
        directory = args.pneumonia_predictions if task == 'pneumoniamnist' else args.kvasir_predictions
        results['tasks'][task] = evaluate_task(
            task, directory, args.pneumonia_arrays, args.bootstrap_replicates, args.seed + task_index
        )
        result = results['tasks'][task]
        print(f'{task}: {result["val_n"]} validation, {result["test_n"]} test, 0 overlapping IDs', flush=True)
    write_results(args.output_dir, results)


if __name__ == '__main__':
    main()
