import argparse
import contextlib
import csv
import os
import random
import sys
from pathlib import Path

import lief
import magic
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

# Patch removed NumPy aliases for compatibility with ember/secml_malware.
# Use NumPy scalar types where NumPy internals expect ndarray-like behavior.
if "int" not in vars(np):
    np.int = int
if "float" not in vars(np):
    np.float = float
if "complex" not in vars(np):
    np.complex = complex
if "bool" not in vars(np):
    np.bool = np.bool_
if "object" not in vars(np):
    np.object = np.object_
if "str" not in vars(np):
    np.str = np.str_
if "unicode_" not in vars(np):
    np.unicode_ = np.str_
if "string_" not in vars(np):
    np.string_ = np.bytes_
if "infty" not in vars(np):
    np.infty = np.inf


def patch_lief_ember_compat():
    for name in (
        "bad_format",
        "bad_file",
        "not_found",
        "pe_error",
        "parser_error",
        "read_out_of_bound",
    ):
        if not hasattr(lief, name):
            setattr(lief, name, Exception)

    pe_module = getattr(lief, "PE", None)
    if pe_module is None or hasattr(pe_module, "SECTION_CHARACTERISTICS"):
        return

    section_class = getattr(pe_module, "Section", None)
    section_characteristics = getattr(section_class, "CHARACTERISTICS", None)
    if section_characteristics is not None:
        setattr(pe_module, "SECTION_CHARACTERISTICS", section_characteristics)


patch_lief_ember_compat()


@contextlib.contextmanager
def suppress_native_stderr():
    sys.stderr.flush()
    saved_stderr_fd = os.dup(2)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stderr_fd)
        os.close(devnull_fd)

import matplotlib.pyplot as plt
from ember.features import PEFeatureExtractor
from sklearn.feature_extraction import FeatureHasher
from secml.array import CArray
from secml.array.c_dense import CDense
from secml_malware.attack.blackbox.c_gamma_evasion import CGammaEvasionProblem
from secml_malware.attack.blackbox.c_wrapper_phi import CEmberWrapperPhi
from secml_malware.attack.blackbox.ga.c_base_genetic_engine import CGeneticAlgorithm
from secml_malware.models import CClassifierEmber
from tqdm import tqdm


_ORIGINAL_FEATURE_HASHER_TRANSFORM = FeatureHasher.transform


def _feature_hasher_transform_ember_compat(self, raw_X):
    if getattr(self, "input_type", None) == "string":
        try:
            raw_X = [[item] if isinstance(item, str) else item for item in raw_X]
        except TypeError:
            pass
    return _ORIGINAL_FEATURE_HASHER_TRANSFORM(self, raw_X)


FeatureHasher.transform = _feature_hasher_transform_ember_compat

_ORIGINAL_CDENSE_INIT = CDense.__init__


def _cdense_init_numpy2_compat(self, data=None, dtype=None, copy=False, shape=None):
    try:
        _ORIGINAL_CDENSE_INIT(self, data=data, dtype=dtype, copy=copy, shape=shape)
    except ValueError as exc:
        if copy or "Unable to avoid copy" not in str(exc):
            raise
        _ORIGINAL_CDENSE_INIT(self, data=data, dtype=dtype, copy=True, shape=shape)


CDense.__init__ = _cdense_init_numpy2_compat


EMBER_MODEL_PATH = Path(
    os.environ.get("EMBER_MODEL_PATH", "models/ember_model_2018.txt")
)
EMBER_THRESHOLD = 0.204
QUERY_BUDGETS = [10, 50, 100, 200]
LAMBDA_VALUES = [1e-3, 1e-5, 1e-7, 1e-9]
SECTION_POOL_SUBSETS = [None, 75, 50, 25, 20, 10]
DEFAULT_POOL_SIZE = 75
DEFAULT_POOL_MAX_BYTES = int(6 * 1024 * 1024)
DEFAULT_SECTIONS = [".rdata"]
DEFAULT_EXTENSIONS = {".exe", ".dll", ".sys", ".scr", ".ocx", ".com", ".bin"}


def patch_lief_ember_exception_aliases():
    patch_lief_ember_compat()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paper-style GAMMA sweep using secml_malware EMBER."
    )
    parser.add_argument("--benign-dir", type=Path, required=True)
    parser.add_argument("--malware-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("paper_sweep_ember_results"))
    parser.add_argument("--model-path", type=Path, default=EMBER_MODEL_PATH)
    parser.add_argument("--threshold", type=float, default=EMBER_THRESHOLD)
    parser.add_argument(
        "--threshold-mode",
        type=str,
        default="dataset-youden",
        choices=("fixed", "dataset-youden", "dataset-fpr"),
        help=(
            "How to set the EMBER threshold. "
            "'fixed' uses --threshold, 'dataset-youden' chooses the best threshold "
            "from the provided benign/malware datasets, and 'dataset-fpr' chooses "
            "the highest-TPR threshold subject to --threshold-fpr-max."
        ),
    )
    parser.add_argument("--threshold-fpr-max", type=float, default=0.05)
    parser.add_argument("--threshold-step", type=float, default=0.001)
    parser.add_argument("--calibration-benign-dir", type=Path, default=None)
    parser.add_argument("--calibration-malware-dir", type=Path, default=None)
    parser.add_argument("--population-size", type=int, default=10)
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument(
        "--query-budgets",
        type=str,
        default=",".join(str(value) for value in QUERY_BUDGETS),
        help="Comma-separated query budgets to run, e.g. 10,50,100,200.",
    )
    parser.add_argument(
        "--lambdas",
        type=str,
        default=",".join(f"{value:.0e}" for value in LAMBDA_VALUES),
        help="Comma-separated penalty regularizers to run, e.g. 1e-3,1e-5.",
    )
    parser.add_argument("--pool-max-bytes", type=int, default=DEFAULT_POOL_MAX_BYTES)
    parser.add_argument("--size-lower-bound", type=int, default=None)
    parser.add_argument("--sections", type=str, default=".rdata")
    parser.add_argument(
        "--subsets",
        type=str,
        default=",".join(subset_label_from_top_k(item) for item in SECTION_POOL_SUBSETS),
        help=(
            "Comma-separated pool subsets to run. "
            "Choices: random75,top75,top50,top25,top20,top10"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-index", type=int, default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--save-evaded", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def parse_positive_int_list(raw_value, name):
    try:
        values = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be a comma-separated list of integers.") from exc
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain at least one positive integer.")
    return values


def parse_positive_float_list(raw_value, name):
    try:
        values = [float(item.strip()) for item in raw_value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be a comma-separated list of numbers.") from exc
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain at least one positive number.")
    return values


def validate_probability(value, name):
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")


def build_thresholds(min_value=0.0, max_value=1.0, step=0.001):
    count = int(np.floor((max_value - min_value) / step)) + 1
    thresholds = min_value + np.arange(count) * step
    thresholds = thresholds[(thresholds >= min_value) & (thresholds <= max_value)]
    return np.round(thresholds, 10)


def choose_threshold(malware_scores, benign_scores, mode, fpr_max, step):
    thresholds = build_thresholds(step=step)
    best_row = None
    for threshold in thresholds:
        tp = int(np.sum(malware_scores >= threshold))
        fn = int(np.sum(malware_scores < threshold))
        fp = int(np.sum(benign_scores >= threshold))
        tn = int(np.sum(benign_scores < threshold))
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        row = {
            "threshold": float(threshold),
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "tpr": tpr,
            "fpr": fpr,
            "youden_j": tpr - fpr,
        }
        if mode == "dataset-youden":
            key = (row["youden_j"], row["tpr"], -row["fpr"], row["threshold"])
        else:
            if row["fpr"] > fpr_max:
                continue
            key = (row["tpr"], -row["fpr"], row["threshold"])
        if best_row is None or key > best_row["key"]:
            row["key"] = key
            best_row = row

    if best_row is None:
        raise RuntimeError(
            "Could not choose a threshold from the calibration scores. "
            "Try relaxing --threshold-fpr-max."
        )
    best_row.pop("key", None)
    return best_row


def slice_chunk(items, chunk_size, chunk_index):
    if chunk_size is None and chunk_index is None:
        return items
    if chunk_size is None or chunk_index is None:
        raise ValueError("--chunk-size and --chunk-index must be used together.")
    if chunk_size <= 0:
        raise ValueError("--chunk-size must be positive.")
    if chunk_index <= 0:
        raise ValueError("--chunk-index must be positive and 1-based.")

    start = (chunk_index - 1) * chunk_size
    end = start + chunk_size
    if start >= len(items):
        raise ValueError(
            f"Chunk {chunk_index} starts at {start}, but only {len(items)} items exist."
        )
    return items[start:end]


def collect_pe_files(folder, recursive=False):
    iterator = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(
        path for path in iterator
        if path.is_file() and path.suffix.lower() in DEFAULT_EXTENSIONS
    )


def score_file_list(wrapper, root_dir, paths, label):
    rows = []
    for path in tqdm(paths, desc=label, leave=False):
        try:
            rows.append(
                {
                    "path": path,
                    "relative_path": path.relative_to(root_dir).as_posix(),
                    "score": score_bytes(wrapper, path.read_bytes()),
                }
            )
        except Exception as exc:
            print(f"Warning: skipping {path.name} during {label}: {exc}")
    return rows


class ThresholdedCClassifierEmber(CClassifierEmber):
    def __init__(self, tree_path, threshold):
        super().__init__(tree_path=str(tree_path))
        self.threshold = threshold

    def extract_features(self, x):
        extractor = PEFeatureExtractor(2, print_feature_warning=False)
        x = x.atleast_2d()
        features = []
        for i in range(x.shape[0]):
            x_i = x[i, :]
            padding_positions = x_i.find(x_i == 256)
            if padding_positions:
                x_i = x_i[0, :padding_positions[0]]
            x_bytes = bytes(x_i.astype(np.uint8).tolist()[0])
            with suppress_native_stderr():
                features.append(extractor.feature_vector(x_bytes))
        return CArray(np.asarray(features, dtype=np.float32))

    def _forward(self, x):
        x = x.atleast_2d()
        malware_scores = self._lightgbm_model.predict(x.tondarray())
        confidence = np.column_stack((1 - malware_scores, malware_scores))
        return CArray(np.asarray(confidence, dtype=np.float64))

    def predict(self, x, return_decision_function=False):
        scores = self.decision_function(x, y=None)
        label = (scores[:, 1] >= self.threshold).astype(int).ravel()
        return (label, scores) if return_decision_function is True else label


def load_library_ember(model_path, threshold):
    patch_lief_ember_exception_aliases()
    return ThresholdedCClassifierEmber(tree_path=model_path, threshold=threshold)


def bytes_to_carray(raw_bytes):
    return CArray(np.frombuffer(raw_bytes, dtype=np.uint8).astype(int)).atleast_2d()


def label_to_carray(label):
    return CArray(np.asarray([label], dtype=int))


def score_bytes(wrapper, raw_bytes):
    x = bytes_to_carray(raw_bytes)
    with suppress_native_stderr():
        _, scores = wrapper.predict(x, return_decision_function=True)
    return float(scores[0, 1].item())


def query_budget_to_iterations(query_budget, population_size):
    return max(1, int(np.ceil(query_budget / population_size)))


def extract_benign_sections(
    benign_dir,
    sections=None,
    size_lower_bound=None,
    ignore=None,
    allowed_files=None,
    recursive=False,
    file_score_lookup=None,
):
    sections = sections or DEFAULT_SECTIONS
    ignore = set(ignore or [])
    allowed_files = set(allowed_files) if allowed_files is not None else None
    candidates = []

    iterator = benign_dir.rglob("*") if recursive else benign_dir.glob("*")
    for path in sorted(iterator):
        if not path.is_file():
            continue
        relative_path = path.relative_to(benign_dir).as_posix()
        if relative_path in ignore:
            continue
        if allowed_files is not None and relative_path not in allowed_files:
            continue
        try:
            if "PE" not in magic.from_file(str(path)):
                continue
            with suppress_native_stderr():
                pe = lief.PE.parse(str(path))
            if pe is None:
                continue
            for sec in pe.sections:
                if sec.name not in sections:
                    continue
                content = list(sec.content)
                if not content:
                    continue
                if size_lower_bound and len(content) < size_lower_bound:
                    continue
                candidates.append(
                    {
                        "file_path": relative_path,
                        "file_name": path.name,
                        "malware_score": (
                            file_score_lookup.get(relative_path)
                            if file_score_lookup is not None
                            else None
                        ),
                        "section_name": sec.name,
                        "content": content,
                        "size": len(content),
                    }
                )
        except Exception as exc:
            print(f"Warning: skipping {path.name}: {exc}")

    return candidates


def select_random_section_pool(candidates, how_many, max_total_size, seed):
    shuffled = list(candidates)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    selected_meta = []
    total_size = 0
    for item in shuffled:
        if len(selected_meta) >= how_many:
            break
        if total_size + item["size"] > max_total_size:
            continue
        selected_meta.append(item)
        total_size += item["size"]

    section_population = [item["content"] for item in selected_meta]
    return section_population, selected_meta, total_size


def select_top_section_pool(candidates, how_many, max_total_size):
    ranked = sorted(
        candidates,
        key=lambda item: (
            float("inf") if item["malware_score"] is None else item["malware_score"],
            item["size"],
            item["file_path"],
            item["section_name"],
        ),
    )

    selected_meta = []
    total_size = 0
    for item in ranked:
        if len(selected_meta) >= how_many:
            break
        if total_size + item["size"] > max_total_size:
            continue
        selected_meta.append(item)
        total_size += item["size"]

    section_population = [item["content"] for item in selected_meta]
    return section_population, selected_meta, total_size


def save_csv(rows, output_path, fieldnames):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_lambda_tag(value):
    return f"{value:.0e}".replace("-", "m")


def subset_label_from_top_k(top_k):
    return "random75" if top_k is None else f"top{top_k}"


def parse_selected_subsets(raw_value):
    if not raw_value:
        return None
    valid_labels = {subset_label_from_top_k(item) for item in SECTION_POOL_SUBSETS}
    selected = [item.strip() for item in raw_value.split(",") if item.strip()]
    invalid = [item for item in selected if item not in valid_labels]
    if invalid:
        raise ValueError(
            f"Invalid subset(s): {invalid}. Valid choices are: {sorted(valid_labels)}"
        )
    return set(selected)


def rank_benign_files(wrapper, benign_dir, benign_files):
    ranked = []
    for path in tqdm(benign_files, desc="Scoring benign files", leave=False):
        try:
            malware_score = score_bytes(wrapper, path.read_bytes())
            ranked.append(
                {
                    "file_path": path,
                    "relative_path": path.relative_to(benign_dir).as_posix(),
                    "file_name": path.name,
                    "malware_score": malware_score,
                }
            )
        except Exception as exc:
            print(f"Warning: skipping benign file {path.name}: {exc}")
    ranked.sort(key=lambda row: (row["malware_score"], row["file_name"]))
    return ranked


def plot_metric_curves(summary_rows, metric_key, ylabel, output_path, query_budgets):
    if not summary_rows:
        return
    plt.figure(figsize=(8, 5))
    subset_order = {
        "random75": 0,
        "top75": 1,
        "top50": 2,
        "top25": 3,
        "top20": 4,
        "top10": 5,
    }
    curve_keys = sorted(
        {(row["pool_subset"], row["lambda"]) for row in summary_rows},
        key=lambda item: (subset_order.get(item[0], 99), -item[1]),
    )
    for pool_subset, lam in curve_keys:
        rows = [
            row for row in summary_rows
            if row["pool_subset"] == pool_subset and row["lambda"] == lam
        ]
        rows = sorted(rows, key=lambda row: row["query_budget"])
        xs = [row["query_budget"] for row in rows]
        ys = [row[metric_key] for row in rows]
        plt.plot(xs, ys, marker="o", label=f"{pool_subset}, lambda={lam:.0e}")
    plt.xlabel("Query Budget")
    plt.ylabel(ylabel)
    plt.xticks(query_budgets)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    args = parse_args()
    benign_dir = args.benign_dir.expanduser().resolve()
    malware_dir = args.malware_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    model_path = args.model_path.expanduser().resolve()
    selected_subsets = parse_selected_subsets(args.subsets)
    query_budgets = parse_positive_int_list(args.query_budgets, "--query-budgets")
    lambda_values = parse_positive_float_list(args.lambdas, "--lambdas")
    validate_probability(args.threshold_fpr_max, "--threshold-fpr-max")
    if args.threshold_step <= 0:
        raise ValueError("--threshold-step must be positive.")

    if not benign_dir.exists():
        raise FileNotFoundError(f"Benign directory does not exist: {benign_dir}")
    if not malware_dir.exists():
        raise FileNotFoundError(f"Malware directory does not exist: {malware_dir}")
    if not model_path.exists():
        raise FileNotFoundError(f"EMBER model does not exist: {model_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    adversarial_dir = output_dir / "adversarial_samples"
    if args.save_evaded:
        adversarial_dir.mkdir(parents=True, exist_ok=True)

    sections_to_extract = [item.strip() for item in args.sections.split(",") if item.strip()]

    print("[*] Loading EMBER from secml_malware...")
    print(f"[*] EMBER model path: {model_path}")
    print("[*] EMBER/LightGBM runs on CPU in this script; CUDA is not used here.")
    classifier = load_library_ember(model_path=model_path, threshold=args.threshold)
    wrapper = CEmberWrapperPhi(classifier)

    calibration_benign_dir = (
        args.calibration_benign_dir.expanduser().resolve()
        if args.calibration_benign_dir is not None
        else benign_dir
    )
    calibration_malware_dir = (
        args.calibration_malware_dir.expanduser().resolve()
        if args.calibration_malware_dir is not None
        else malware_dir
    )

    if args.threshold_mode == "fixed":
        attack_threshold = args.threshold
        print(f"[*] EMBER threshold mode: fixed ({attack_threshold:.4f})")
    else:
        if not calibration_benign_dir.exists():
            raise FileNotFoundError(
                f"Calibration benign directory does not exist: {calibration_benign_dir}"
            )
        if not calibration_malware_dir.exists():
            raise FileNotFoundError(
                f"Calibration malware directory does not exist: {calibration_malware_dir}"
            )
        calibration_benign_files = collect_pe_files(
            calibration_benign_dir, recursive=args.recursive
        )
        calibration_malware_files = collect_pe_files(
            calibration_malware_dir, recursive=args.recursive
        )
        if not calibration_benign_files or not calibration_malware_files:
            raise RuntimeError("Calibration directories must contain scoreable PE files.")
        print(
            f"[*] Calibrating EMBER threshold from dataset "
            f"({len(calibration_malware_files)} malware, {len(calibration_benign_files)} benign)..."
        )
        malware_score_rows = score_file_list(
            wrapper,
            calibration_malware_dir,
            calibration_malware_files,
            "Calibrating malware",
        )
        benign_score_rows = score_file_list(
            wrapper,
            calibration_benign_dir,
            calibration_benign_files,
            "Calibrating benign",
        )
        if not malware_score_rows or not benign_score_rows:
            raise RuntimeError("Threshold calibration failed: could not score calibration files.")
        chosen = choose_threshold(
            malware_scores=np.asarray([row["score"] for row in malware_score_rows], dtype=float),
            benign_scores=np.asarray([row["score"] for row in benign_score_rows], dtype=float),
            mode=args.threshold_mode,
            fpr_max=args.threshold_fpr_max,
            step=args.threshold_step,
        )
        attack_threshold = chosen["threshold"]
        classifier.threshold = attack_threshold
        print(
            f"[*] EMBER threshold mode: {args.threshold_mode} -> threshold={attack_threshold:.4f} "
            f"(TPR={chosen['tpr']:.4f}, FPR={chosen['fpr']:.4f})"
        )

    benign_files = collect_pe_files(benign_dir, recursive=args.recursive)
    if not benign_files:
        raise RuntimeError(f"No PE-like benign files were found in: {benign_dir}")
    print(f"[*] Ranking {len(benign_files)} benign files by EMBER confidence...")
    ranked_benign_files = rank_benign_files(wrapper, benign_dir, benign_files)
    if not ranked_benign_files:
        raise RuntimeError("No benign files could be scored successfully.")
    file_score_lookup = {
        row["relative_path"]: row["malware_score"] for row in ranked_benign_files
    }

    print("[*] Extracting candidate benign sections...")
    benign_sections = extract_benign_sections(
        benign_dir=benign_dir,
        sections=sections_to_extract,
        size_lower_bound=args.size_lower_bound,
        ignore=[],
        allowed_files=None,
        recursive=args.recursive,
        file_score_lookup=file_score_lookup,
    )
    if not benign_sections:
        raise RuntimeError("No benign sections were extracted from the benign folder.")

    malware_files = collect_pe_files(malware_dir, recursive=args.recursive)
    malware_files = slice_chunk(malware_files, args.chunk_size, args.chunk_index)
    if args.limit is not None:
        malware_files = malware_files[: args.limit]
    print(f"[*] Evaluating {len(malware_files)} malware samples")
    if args.chunk_size is not None:
        print(
            f"[*] Malware chunk selection: chunk {args.chunk_index} "
            f"with chunk-size {args.chunk_size}"
        )

    detailed_rows = []
    summary_rows = []
    pool_rows = []
    adversarial_rows = []

    for top_k in SECTION_POOL_SUBSETS:
        subset_label = subset_label_from_top_k(top_k)
        if selected_subsets is not None and subset_label not in selected_subsets:
            continue
        print(
            f"\n[*] Building benign section pool for subset={subset_label} "
            f"from {len(benign_sections)} candidate sections..."
        )
        if top_k is None:
            section_population, section_meta, total_pool_size = select_random_section_pool(
                benign_sections,
                how_many=args.pool_size,
                max_total_size=args.pool_max_bytes,
                seed=args.seed,
            )
        else:
            section_population, section_meta, total_pool_size = select_top_section_pool(
                benign_sections,
                how_many=top_k,
                max_total_size=args.pool_max_bytes,
            )
        if not section_population:
            print(f"Warning: no benign sections extracted for subset={subset_label}; skipping")
            continue
        print(
            f"    Selected {len(section_population)} sections "
            f"with total size {total_pool_size / (1024 * 1024):.2f} MB"
        )
        if top_k is None and len(section_population) < args.pool_size:
            print(
                f"Warning: random75 requested {args.pool_size} sections but only "
                f"selected {len(section_population)} under the current pool-max-bytes cap."
            )

        pool_rows.extend(
            {
                "pool_subset": subset_label,
                "rank_in_subset": index if top_k is not None else "",
                "file_path": meta["file_path"],
                "file_name": meta["file_name"],
                "malware_score": meta["malware_score"] if meta["malware_score"] is not None else "",
                "meta_file_path": meta["file_path"],
                "section_name": meta["section_name"],
                "size": meta["size"],
            }
            for index, meta in enumerate(section_meta, start=1)
        )

        for lam in lambda_values:
            for query_budget in query_budgets:
                iterations = query_budget_to_iterations(query_budget, args.population_size)
                print(
                    f"\n[*] Sweep: subset={subset_label}, lambda={lam:.0e}, "
                    f"query_budget={query_budget}, population={args.population_size}, "
                    f"iterations={iterations}"
                )

                problem = CGammaEvasionProblem(
                    section_population=section_population,
                    model_wrapper=wrapper,
                    population_size=args.population_size,
                    penalty_regularizer=lam,
                    iterations=iterations,
                    seed=args.seed,
                    is_debug=args.debug,
                    threshold=attack_threshold,
                )
                engine = CGeneticAlgorithm(problem=problem, is_debug=args.debug)

                combo_rows = []
                for path in tqdm(
                    malware_files,
                    desc=f"{subset_label},lam={lam:.0e},T={query_budget}",
                    leave=False,
                ):
                    try:
                        raw_bytes = path.read_bytes()
                        original_score = score_bytes(wrapper, raw_bytes)
                        if original_score < attack_threshold:
                            continue

                        original_x = bytes_to_carray(raw_bytes)
                        with suppress_native_stderr():
                            y_pred, scores, adv_ds, _ = engine.run(
                                original_x, label_to_carray(1)
                            )
                        adv_x = adv_ds.X[0, :]
                        adv_array = np.asarray(adv_x.tondarray()).ravel().astype(int)
                        adv_array = adv_array[(adv_array >= 0) & (adv_array <= 255)]
                        adv_bytes = bytes(adv_array.tolist())
                        adversarial_score = float(scores[0, 1].item())
                        evaded = int(adversarial_score < attack_threshold)
                        queries_used = max(0, len(problem.confidences_) - 1)
                        payload_bytes = max(0, len(adv_bytes) - len(raw_bytes))

                        row = {
                            "file": path.name,
                            "pool_subset": subset_label,
                            "pool_source_files": len({meta["file_path"] for meta in section_meta}),
                            "lambda": lam,
                            "query_budget": query_budget,
                            "population_size": args.population_size,
                            "iterations": iterations,
                            "pool_size": len(section_population),
                            "pool_total_bytes": total_pool_size,
                            "original_score": original_score,
                            "adv_score": adversarial_score,
                            "evaded": evaded,
                            "queries_used": queries_used,
                            "payload_bytes": payload_bytes,
                            "payload_kb": payload_bytes / 1024.0,
                        }
                        combo_rows.append(row)
                        detailed_rows.append(row)

                        if args.save_evaded and evaded:
                            lambda_tag = format_lambda_tag(lam)
                            destination_dir = (
                                adversarial_dir
                                / subset_label
                                / f"lambda_{lambda_tag}"
                                / f"query_{query_budget}"
                            )
                            destination_dir.mkdir(parents=True, exist_ok=True)
                            save_name = f"{path.stem}_{subset_label}_lam{lam:.0e}_T{query_budget}{path.suffix}"
                            saved_path = destination_dir / save_name
                            CGeneticAlgorithm.write_adv_to_file(
                                adv_x.atleast_2d(), str(saved_path)
                            )
                            adversarial_rows.append(
                                {
                                    "original_file": path.name,
                                    "original_path": str(path.resolve()),
                                    "adversarial_file": save_name,
                                    "adversarial_path": str(saved_path.resolve()),
                                    "pool_subset": subset_label,
                                    "lambda": lam,
                                    "query_budget": query_budget,
                                    "original_score": original_score,
                                    "adv_score": adversarial_score,
                                    "payload_bytes": payload_bytes,
                                }
                            )
                    except Exception as exc:
                        print(f"Warning: skipping {path.name}: {exc}")

                attacked = len(combo_rows)
                evaded_count = sum(row["evaded"] for row in combo_rows)
                asr = (evaded_count / attacked) * 100 if attacked else 0.0
                mean_payload_kb = (
                    float(np.mean([row["payload_kb"] for row in combo_rows]))
                    if combo_rows
                    else 0.0
                )
                mean_queries = (
                    float(np.mean([row["queries_used"] for row in combo_rows]))
                    if combo_rows
                    else 0.0
                )

                summary = {
                    "pool_subset": subset_label,
                    "pool_source_files": len({meta["file_path"] for meta in section_meta}),
                    "lambda": lam,
                    "query_budget": query_budget,
                    "population_size": args.population_size,
                    "pool_size": len(section_population),
                    "pool_total_bytes": total_pool_size,
                    "samples_attacked": attacked,
                    "evaded_count": evaded_count,
                    "asr_percent": asr,
                    "mean_payload_kb": mean_payload_kb,
                    "mean_queries_used": mean_queries,
                }
                summary_rows.append(summary)
                print(
                    f"    attacked={attacked} | evaded={evaded_count} | "
                    f"ASR={asr:.2f}% | mean_payload={mean_payload_kb:.2f} KB"
                )

    detailed_csv = output_dir / "gamma_detailed_results.csv"
    summary_csv = output_dir / "gamma_summary_results.csv"

    save_csv(
        detailed_rows,
        detailed_csv,
        [
            "file",
            "pool_subset",
            "pool_source_files",
            "lambda",
            "query_budget",
            "population_size",
            "iterations",
            "pool_size",
            "pool_total_bytes",
            "original_score",
            "adv_score",
            "evaded",
            "queries_used",
            "payload_bytes",
            "payload_kb",
        ],
    )
    save_csv(
        summary_rows,
        summary_csv,
        [
            "pool_subset",
            "pool_source_files",
            "lambda",
            "query_budget",
            "population_size",
            "pool_size",
            "pool_total_bytes",
            "samples_attacked",
            "evaded_count",
            "asr_percent",
            "mean_payload_kb",
            "mean_queries_used",
        ],
    )

    plot_metric_curves(
        summary_rows,
        metric_key="asr_percent",
        ylabel="ASR (%)",
        output_path=output_dir / "gamma_asr_vs_query_budget.png",
        query_budgets=query_budgets,
    )
    plot_metric_curves(
        summary_rows,
        metric_key="mean_payload_kb",
        ylabel="Mean Payload (KB)",
        output_path=output_dir / "gamma_payload_vs_query_budget.png",
        query_budgets=query_budgets,
    )

    pool_csv = output_dir / "gamma_pool_metadata.csv"
    save_csv(
        pool_rows,
        pool_csv,
        [
            "pool_subset",
            "rank_in_subset",
            "file_path",
            "file_name",
            "malware_score",
            "meta_file_path",
            "section_name",
            "size",
        ],
    )
    if args.save_evaded:
        adversarial_csv = output_dir / "adversarial_sample_mapping.csv"
        save_csv(
            adversarial_rows,
            adversarial_csv,
            [
                "original_file",
                "original_path",
                "adversarial_file",
                "adversarial_path",
                "pool_subset",
                "lambda",
                "query_budget",
                "original_score",
                "adv_score",
                "payload_bytes",
            ],
        )

    print("\n" + "=" * 72)
    print("Paper-style GAMMA sweep finished")
    print(f"Detailed CSV : {detailed_csv}")
    print(f"Summary CSV  : {summary_csv}")
    print(f"Pool CSV     : {pool_csv}")
    if args.save_evaded:
        print(f"Adversarial samples : {adversarial_dir}")
        print(f"Adversarial map     : {output_dir / 'adversarial_sample_mapping.csv'}")
    print(f"Plots        : {output_dir / 'gamma_asr_vs_query_budget.png'}")
    print(f"              {output_dir / 'gamma_payload_vs_query_budget.png'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
