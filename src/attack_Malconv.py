import argparse
import csv
import random
from pathlib import Path

import lief
import magic
import matplotlib.pyplot as plt
import numpy as np
import torch
from secml.array import CArray
from secml_malware.attack.blackbox.c_gamma_evasion import CGammaEvasionProblem
from secml_malware.attack.blackbox.c_wrapper_phi import CEnd2EndWrapperPhi
from secml_malware.attack.blackbox.ga.c_base_genetic_engine import CGeneticAlgorithm
from secml_malware.models import CClassifierEnd2EndMalware, MalConv
from tqdm import tqdm


QUERY_BUDGETS = [10, 50, 100, 200]
LAMBDA_VALUES = [1e-3, 1e-5, 1e-7, 1e-9]
SECTION_POOL_SUBSETS = [None, 75, 50, 20, 10]
DEFAULT_POOL_SIZE = 75
DEFAULT_POOL_MAX_BYTES = int(6 * 1024 * 1024)
DEFAULT_SECTIONS = [".rdata"]
DEFAULT_EXTENSIONS = {".exe", ".dll", ".sys", ".scr", ".ocx", ".com", ".bin"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paper-style GAMMA sweep using secml_malware MalConv."
    )
    parser.add_argument("--benign-dir", type=Path, required=True)
    parser.add_argument("--malware-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("paper_sweep_results"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--population-size", type=int, default=10)
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument("--pool-max-bytes", type=int, default=DEFAULT_POOL_MAX_BYTES)
    parser.add_argument("--size-lower-bound", type=int, default=None)
    parser.add_argument("--sections", type=str, default=".rdata")
    parser.add_argument(
        "--subsets",
        type=str,
        default=None,
        help=(
            "Comma-separated pool subsets to run. "
            "Choices: random75,top75,top50,top20,top10"
        ),
    )
    parser.add_argument(
        "--lambda-values",
        type=str,
        default=None,
        help="Comma-separated lambda values to run, e.g. 1e-9 or 1e-7,1e-9.",
    )
    parser.add_argument(
        "--query-budgets",
        type=str,
        default=None,
        help="Comma-separated query budgets to run, e.g. 100 or 50,100.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--save-evaded", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--required-gpu-name",
        type=str,
        default="RTX 4060",
        help="Substring that must appear in the detected GPU name.",
    )
    return parser.parse_args()


def collect_pe_files(folder, recursive=False):
    iterator = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(
        path for path in iterator
        if path.is_file() and path.suffix.lower() in DEFAULT_EXTENSIONS
    )


def load_library_malconv(device_index=0):
    classifier = CClassifierEnd2EndMalware(model=MalConv())
    classifier.load_pretrained_model()
    classifier._model.cuda(device_index)
    classifier._model.eval()
    return classifier


def get_model_device(classifier):
    try:
        return next(classifier._model.parameters()).device
    except StopIteration:
        return torch.device("unknown")


def require_gpu(expected_name):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available. This script is configured to require a GPU "
            "and will not run on CPU."
        )

    device_count = torch.cuda.device_count()
    if device_count < 1:
        raise RuntimeError(
            "No CUDA devices were detected. This script is configured to require a GPU."
        )

    device_names = [torch.cuda.get_device_name(i) for i in range(device_count)]
    if expected_name and not any(expected_name.lower() in name.lower() for name in device_names):
        raise RuntimeError(
            f"Detected CUDA device(s): {device_names}, but none matched '{expected_name}'."
        )

    torch.cuda.set_device(0)
    return device_names


def bytes_to_carray(raw_bytes):
    return CArray(np.frombuffer(raw_bytes, dtype=np.uint8).astype(int)).atleast_2d()


def score_bytes(wrapper, raw_bytes):
    x = bytes_to_carray(raw_bytes)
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


def parse_float_list(raw_value, default_values, label):
    if not raw_value:
        return list(default_values)
    values = []
    for item in raw_value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(float(item))
        except ValueError as exc:
            raise ValueError(f"Invalid {label} value: {item}") from exc
    if not values:
        raise ValueError(f"No valid {label} values were provided.")
    return values


def parse_int_list(raw_value, default_values, label):
    if not raw_value:
        return list(default_values)
    values = []
    for item in raw_value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(int(item))
        except ValueError as exc:
            raise ValueError(f"Invalid {label} value: {item}") from exc
    if not values:
        raise ValueError(f"No valid {label} values were provided.")
    return values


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


def plot_metric_curves(summary_rows, metric_key, ylabel, output_path):
    plt.figure(figsize=(8, 5))
    subset_order = {"random75": 0, "top75": 1, "top50": 2, "top20": 3, "top10": 4}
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
    plt.xticks(QUERY_BUDGETS)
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
    selected_subsets = parse_selected_subsets(args.subsets)
    lambda_values = parse_float_list(args.lambda_values, LAMBDA_VALUES, "lambda")
    query_budgets = parse_int_list(args.query_budgets, QUERY_BUDGETS, "query budget")

    if not benign_dir.exists():
        raise FileNotFoundError(f"Benign directory does not exist: {benign_dir}")
    if not malware_dir.exists():
        raise FileNotFoundError(f"Malware directory does not exist: {malware_dir}")

    gpu_names = require_gpu(args.required_gpu_name)
    print(f"[*] Using CUDA GPU: {gpu_names[0]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    adversarial_dir = output_dir / "adversarial_samples"
    if args.save_evaded:
        adversarial_dir.mkdir(parents=True, exist_ok=True)

    sections_to_extract = [item.strip() for item in args.sections.split(",") if item.strip()]

    print("[*] Loading MalConv from secml_malware...")
    classifier = load_library_malconv(device_index=0)
    model_device = get_model_device(classifier)
    if model_device.type != "cuda":
        raise RuntimeError(f"MalConv was loaded on {model_device}, not on CUDA.")
    print(f"[*] MalConv model device: {model_device}")
    wrapper = CEnd2EndWrapperPhi(classifier)

    benign_files = collect_pe_files(benign_dir, recursive=args.recursive)
    if not benign_files:
        raise RuntimeError(f"No PE-like benign files were found in: {benign_dir}")
    print(f"[*] Ranking {len(benign_files)} benign files by MalConv confidence...")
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
    if args.limit is not None:
        malware_files = malware_files[: args.limit]
    print(f"[*] Evaluating {len(malware_files)} malware samples")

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
                how_many=DEFAULT_POOL_SIZE,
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
        if top_k is None and len(section_population) < DEFAULT_POOL_SIZE:
            print(
                f"Warning: random75 requested {DEFAULT_POOL_SIZE} sections but only "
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
                    threshold=args.threshold,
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
                        if original_score < args.threshold:
                            continue

                        original_x = bytes_to_carray(raw_bytes)
                        y_pred, scores, adv_ds, _ = engine.run(original_x, CArray([1]))
                        adv_x = adv_ds.X[0, :]
                        adv_array = np.asarray(adv_x.tondarray()).ravel().astype(int)
                        adv_array = adv_array[(adv_array >= 0) & (adv_array <= 255)]
                        adv_bytes = bytes(adv_array.tolist())
                        adversarial_score = float(scores[0, 1].item())
                        evaded = int(adversarial_score < args.threshold)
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
    )
    plot_metric_curves(
        summary_rows,
        metric_key="mean_payload_kb",
        ylabel="Mean Payload (KB)",
        output_path=output_dir / "gamma_payload_vs_query_budget.png",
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
