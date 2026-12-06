"""他家リーチ者の構造的待ち確率 v2 のformal test（lisbun/lisjong#285、学習専用の経路）。

凍結したselection（``riichi_wait_v2_evaluation select``の出力）を、新seed 200半荘の
test専用source（2 unit）で1回だけ評価する。条件は#285の事前登録・補足・formal計画
（2026-12-06）に従い、実行時に上書きするoptionはない。

```text
python -m lisjong.learning.riichi_wait_v2_formal test \\
    --selection SELECTION.json --selection-245 SELECTION_245.json \\
    --test-producer PRODUCER.json --test-producer-sha256 HEX \\
    --unit-sha256 MANIFEST_HEX:COVERAGE_HEX --unit-sha256 MANIFEST_HEX:COVERAGE_HEX \\
    --code-revision SHA --output RESULT.json UNIT0 UNIT1
```

## ラベルを読む前の照合（不一致なら止め、出力を作らない）

- selectionのSHA-256が凍結値（``SELECTION_V2_SHA256``）と一致し、schema・特徴量セット・
  L2格子・A2 baselineの仕様がこのcodeの固定値と一致すること
- #245の凍結selectionが登録済みのSHA-256と一致すること（A1の比較対象）
- sourceが登録した2 unit（unit順、各unitの``manifest.json``・``coverage.json``の
  SHA-256。生成記録の値をformal前に#285へ記録し、``--unit-sha256``で渡す）であること
- seedがちょうど941000..941199（全てtest）で、selectionの使用seedと重ならないこと
- producerが事前登録したproducer（#279の方式、``--test-producer``）と全fieldで一致し、
  selectionのproducerとはrevision系のfieldだけが違うこと

## 実行前のgate（このmoduleの外。selectと同じ方式で、満たさなければ起動しない）

``--code-revision``は形式（40桁）だけを検査する申告値で、実行コードとの一致はここでは
照合しない。formal（1回）の直前に、ユーザー環境の固定scriptで次を照合し、#285へ記録する。

- 実行するcheckoutがclean（未追跡fileなし）で、``HEAD``が本経路のmerge commit。
  ``--code-revision``にはそのcommitを渡す
- lisjongはそのcheckoutから通常install（editableなし）し、``lisjong.__file__``がvenvを指し、
  installされた``src/lisjong``がcheckoutと一致。``python -I``、``PYTHONPATH``なし
- native wheelがmerge commitのmain CI artifact（BUILD-INFO・SHA256SUMS）で、
  ``SOURCE_REVISION``がmerge commit、``API_VERSION``が一致し、Rust backendのprobeが通る
- 生成の``generation.json``があり、2 unitの``manifest.json``・``coverage.json``のSHA-256が
  #285に記録した値と一致する（``--unit-sha256``へ渡す値と同じ）
- seed allocation（941000..941199）がlive ledgerでCOMMITTED

write-onceは同じ出力先の上書きを防ぐだけで、別の出力先での再実行は防がない。formalは
1回だけ実行し、STOP・失敗時も再試行しない（運用上の制約）。

## 判定（群ごとに別々）

- A1: v2と#245の凍結v1を同じA1の行で比べる。A2: v2とselectionに凍結したA2 baseline
- 主指標log loss（牌種平均 → エピソード内の行平均 → エピソード間の平均。重みは群ごと）
- 半荘単位のpaired bootstrap（2,000回、seed 245、2.5% / 97.5%の百分位。#245と同じ）
- **PASS**: Δ（v2 − 比較対象）のlog lossの95%区間の上端が0未満。
  **NOT-ESTABLISHED**: 区間が0をまたぐ。**EXCLUDED**: 正例を含む独立半荘が50未満、
  または正例エピソードが100未満（判定しない）
- A1とA2の同時成功は両方がPASSのときだけ主張する。個別の95%区間は同時95%ではない
- 副指標（記述のみ）: Brier、判断内AUC、校正表、待ち牌種数の期待値と実際
"""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log
from pathlib import Path

from lisjong.learning._canonical import canonical_json_text
from lisjong.learning.hand_belief_accuracy import (
    check_population,
    check_test_producer,
    kyoku_instances,
    load_245_model,
    read_registered_producer,
)
from lisjong.learning.hand_belief_source import read_labelled_source
from lisjong.learning.riichi_deal_in_estimator import riichi_view
from lisjong.learning.riichi_wait_estimator import (
    TILE_TYPES,
    LogisticWaitModel,
    clip_probability,
)
from lisjong.learning.riichi_wait_evaluation import (
    _RELIABILITY_EDGES,
    L2_GRID,
    _Weighted,
    bootstrap_difference,
)
from lisjong.learning.riichi_wait_v2_estimator import (
    CLIP_EPSILON,
    FEATURE_SET,
    LogisticWaitModelV2,
)
from lisjong.learning.riichi_wait_v2_evaluation import (
    A2_BASELINE_SPEC,
    A2_SUBGROUPS,
    GROUPS,
    SELECTION_245_SHA256,
    SELECTION_SCHEMA,
    RiichiWaitV2Error,
    RiichiWaitV2Stop,
    V2Row,
    _rows_of,
    write_new_text,
)

RESULT_SCHEMA = "lisjong-riichi-wait-v2-test-result-v1"
# #285 selectの凍結selection（lisbun/lisjong#285 issuecomment-7450097921）
SELECTION_V2_SHA256 = "f03f9f8f0e3d1af9d782ea392f3055a7b57a388c8abd5e1140254a7ce5de2cfe"
TEST_SEEDS = tuple(range(941000, 941200))
UNIT_COUNT = 2
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 245
HOLD_MIN_HANCHAN = 50
HOLD_MIN_EPISODES = 100
REFERENCES = {"A1": "frozen #245 v1 estimator", "A2": "frozen A2 tile prevalence"}
PASS_RULE = "the 95% interval upper end of the v2-minus-reference log loss is below 0"
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")

_E = RiichiWaitV2Error

# --- 入力の照合 --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Frozen:
    """凍結したselectionから読む比較対象。"""

    model: LogisticWaitModelV2
    a2_baseline: tuple[float, ...]
    used_seeds: frozenset[int]
    producer: dict[str, object]


def load_selection(path: Path) -> Frozen:
    """凍結したv2 selectionを読む。SHA-256・固定条件が違えば拒否する。"""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SELECTION_V2_SHA256:
        raise _E("the v2 selection does not match the frozen SHA-256")
    chosen = json.loads(data.decode("utf-8"))
    if chosen.get("schema") != SELECTION_SCHEMA:
        raise _E("not a v2 selection document")
    if chosen.get("feature_set") != FEATURE_SET:
        raise _E("the selection's feature set differs from this code's")
    if chosen.get("clip_epsilon") != CLIP_EPSILON:
        raise _E("the selection's clip differs from this code's")
    if [item.get("l2") for item in chosen.get("l2_grid", ())] != list(L2_GRID):
        raise _E("the selection's L2 grid differs from this code's")
    if chosen.get("chosen_l2") not in L2_GRID:
        raise _E("the selection's chosen L2 is not in the grid")
    model_value = chosen["model"]
    model = LogisticWaitModelV2(
        weights=tuple(model_value["weights"].items()),
        feature_set=model_value["feature_set"],
    )
    baseline = chosen.get("a2_baseline", {})
    spec = {key: value for key, value in baseline.items() if key != "probabilities"}
    if spec != A2_BASELINE_SPEC:
        raise _E("the selection's A2 baseline spec differs from this code's")
    probabilities = tuple(baseline.get("probabilities", ()))
    if len(probabilities) != 34 or not all(
        isinstance(p, float) and isfinite(p) and 0.0 < p < 1.0 for p in probabilities
    ):
        raise _E("the selection's A2 baseline is not 34 probabilities in (0, 1)")
    preset = chosen["split_preset"]
    used = frozenset(
        seed for name in ("train", "valid", "eval") for seed in preset[name]
    )
    return Frozen(
        model=model,
        a2_baseline=probabilities,
        used_seeds=used,
        producer=dict(chosen["population"]["producer"]),
    )


def parse_unit(text: str) -> tuple[str, str]:
    manifest, separator, coverage = text.partition(":")
    if (
        not separator
        or not _HEX64.fullmatch(manifest)
        or not _HEX64.fullmatch(coverage)
    ):
        raise argparse.ArgumentTypeError("use MANIFEST_SHA256:COVERAGE_SHA256")
    return manifest, coverage


def check_units(
    sources: Sequence[Path], registered: Sequence[tuple[str, str]]
) -> list[dict[str, str]]:
    """sourceが登録した2 unitそのものか（unit順、manifest・coverageのSHA-256）。"""
    if len(registered) != UNIT_COUNT or len(sources) != UNIT_COUNT:
        raise _E(f"give exactly the {UNIT_COUNT} registered units, in unit order")
    identity = []
    for index, (source, (manifest, coverage)) in enumerate(zip(sources, registered)):
        for name, expected in (
            ("manifest.json", manifest),
            ("coverage.json", coverage),
        ):
            path = Path(source) / name
            if not path.is_file():
                raise _E(f"unit {index}: {name} is missing")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise _E(f"unit {index}: {name} does not match the registered SHA-256")
        identity.append({"manifest_sha256": manifest, "coverage_sha256": coverage})
    return identity


# --- 行と予測 ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScoredRow:
    """1行のv2と比較対象の確率（clip済み、34牌種のcanonical順）。"""

    row: V2Row
    candidate: tuple[float, ...]
    reference: tuple[float, ...]


def _v1_prediction(model: LogisticWaitModel, policy_input, target: int):
    if riichi_view(policy_input).riichi_seat != target:
        raise _E("the #245 estimator's riichi seat is not the A1 target seat")
    predicted = model.predict(policy_input)
    return tuple(predicted[tile] for tile in TILE_TYPES)


def scored_rows(
    labelled, frozen: Frozen, v1: LogisticWaitModel
) -> dict[str, list[ScoredRow]]:
    """test splitのラベル付き判断から、群ごとの行とv2・比較対象の確率を作る。"""
    by_seed = defaultdict(list)
    for item in labelled:
        by_seed[item.decision.key.seed].append(item)
    a2 = tuple(clip_probability(p) for p in frozen.a2_baseline)
    result: dict[str, list[ScoredRow]] = {group: [] for group in GROUPS}
    for seed in sorted(by_seed):
        instances = kyoku_instances(by_seed[seed])
        for item in sorted(by_seed[seed], key=lambda r: r.decision.key.sequence):
            pi = item.decision.policy_input
            for row in _rows_of(item, instances[item.decision.key.sequence]):
                if row.group == "A1":
                    reference = _v1_prediction(v1, pi, row.episode[1])
                else:
                    reference = a2
                candidate = frozen.model.predict_table(row.table)
                result[row.group].append(ScoredRow(row, candidate, reference))
    return result


# --- 指標 ------------------------------------------------------------------


def _row_metrics(probabilities, labels) -> tuple[float, float]:
    log_loss = sum(
        -log(p if label else 1.0 - p) for p, label in zip(probabilities, labels)
    )
    brier = sum((p - label) ** 2 for p, label in zip(probabilities, labels))
    return log_loss / len(labels), brier / len(labels)


def _auc(probabilities, labels) -> float | None:
    positives = [p for p, label in zip(probabilities, labels) if label]
    negatives = [p for p, label in zip(probabilities, labels) if not label]
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def evaluate(rows: Sequence[ScoredRow], which: str) -> dict[str, object]:
    """``which``（candidate / reference）のepisode-macro指標と、半荘別の合計。

    ``per_game``は半荘ごとの（エピソード数、エピソードごとの平均lossの和）で、
    ``bootstrap_difference``が使う（#245と同じ形）。校正表も#245と同じく、各行に
    そのエピソードの重み1を行数で等分した重みを付けて集計する。
    """
    rows_per_episode: dict[tuple, int] = defaultdict(int)
    for scored in rows:
        rows_per_episode[(scored.row.seed, scored.row.episode)] += 1
    episodes: dict[tuple, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    bins = [_Weighted() for _ in range(len(_RELIABILITY_EDGES) - 1)]
    for scored in rows:
        probabilities = getattr(scored, which)
        labels = scored.row.labels
        if len(probabilities) != 34 or len(labels) != 34:
            raise _E("a row without 34 probabilities and labels")
        if not all(CLIP_EPSILON <= p <= 1.0 - CLIP_EPSILON for p in probabilities):
            raise _E("a probability outside the clip range")
        log_loss, brier = _row_metrics(probabilities, labels)
        episode = (scored.row.seed, scored.row.episode)
        stats = episodes[episode]
        stats["log_loss"].append(log_loss)
        stats["brier"].append(brier)
        stats["expected_kinds"].append(sum(probabilities))
        stats["actual_kinds"].append(float(sum(labels)))
        auc = _auc(probabilities, labels)
        if auc is not None:
            stats["auc"].append(auc)
        weight = 1.0 / rows_per_episode[episode]
        for p, label in zip(probabilities, labels):
            edge = next(i for i in range(len(bins)) if p <= _RELIABILITY_EDGES[i + 1])
            bins[edge].add(weight, p, label)
    if not episodes:
        raise RiichiWaitV2Stop("no episode to evaluate")
    per_game: dict[str, dict[str, float]] = defaultdict(
        lambda: {"episodes": 0, "log_loss_sum": 0.0, "brier_sum": 0.0}
    )
    means: dict[str, list[float]] = defaultdict(list)
    for (seed, _), stats in episodes.items():
        game = per_game[str(seed)]
        game["episodes"] += 1
        for metric, values in stats.items():
            if values:
                means[metric].append(sum(values) / len(values))
        game["log_loss_sum"] += sum(stats["log_loss"]) / len(stats["log_loss"])
        game["brier_sum"] += sum(stats["brier"]) / len(stats["brier"])
    count = len(episodes)
    document = {
        "riichi_episodes": count,
        "log_loss": sum(means["log_loss"]) / count,
        "brier": sum(means["brier"]) / count,
        "expected_wait_kinds": sum(means["expected_kinds"]) / count,
        "actual_wait_kinds": sum(means["actual_kinds"]) / count,
        "auc": {
            "mean_over_episodes": (
                sum(means["auc"]) / len(means["auc"]) if means["auc"] else None
            ),
            "episodes_with_auc": len(means["auc"]),
        },
        "reliability": [
            {"low": _RELIABILITY_EDGES[i], "high": _RELIABILITY_EDGES[i + 1]}
            | bins[i].summary()
            for i in range(len(bins))
        ],
        "per_game": dict(sorted(per_game.items())),
    }
    for name in ("log_loss", "brier"):
        if not isfinite(document[name]):
            raise RiichiWaitV2Stop(f"a non-finite {name}")
    return document


def positive_support(rows: Sequence[ScoredRow]) -> dict[str, int]:
    """行数・エピソード数・半荘数と、正例を含むエピソード数・半荘数。"""
    episodes = {(s.row.seed, s.row.episode) for s in rows}
    positive = {(s.row.seed, s.row.episode) for s in rows if any(s.row.labels)}
    return {
        "rows": len(rows),
        "episodes": len(episodes),
        "hanchan": len({seed for seed, _ in episodes}),
        "positive_episodes": len(positive),
        "positive_hanchan": len({seed for seed, _ in positive}),
    }


def judge_group(group: str, rows: Sequence[ScoredRow]) -> dict[str, object]:
    counts = positive_support(rows)
    document: dict[str, object] = {"reference": REFERENCES[group], "support": counts}
    if group == "A2":
        document["subgroup_support"] = {
            name: positive_support([s for s in rows if s.row.subgroup == name])
            for name in A2_SUBGROUPS
        }
    if (
        counts["positive_hanchan"] < HOLD_MIN_HANCHAN
        or counts["positive_episodes"] < HOLD_MIN_EPISODES
    ):
        document["verdict"] = "EXCLUDED"
        return document
    candidate, reference = evaluate(rows, "candidate"), evaluate(rows, "reference")
    delta = {
        metric: bootstrap_difference(candidate, reference, metric)
        for metric in ("log_loss", "brier")
    }
    for draw in delta.values():
        if draw["resamples"] != BOOTSTRAP_RESAMPLES:
            raise _E("the bootstrap resample count differs from the protocol")
    document |= {
        "candidate": candidate,
        "reference_metrics": reference,
        "delta": delta,
        "verdict": "PASS"
        if delta["log_loss"]["high_97.5"] < 0.0
        else "NOT-ESTABLISHED",
    }
    return document


# --- 実行 ------------------------------------------------------------------


def run_test(
    sources: Sequence[Path],
    output: Path,
    *,
    selection: Path,
    selection_245: Path,
    test_producer: Path,
    test_producer_sha256: str,
    units: Sequence[tuple[str, str]],
    code_revision: str,
) -> dict[str, object]:
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not _HEX40.fullmatch(code_revision):
        raise _E("the code revision must be a full 40-hex commit id")
    if not _HEX64.fullmatch(test_producer_sha256):
        raise _E("the test producer SHA-256 must be 64 lowercase hex digits")
    sources = [Path(source) for source in sources]
    frozen = load_selection(selection)
    v1 = load_245_model(Path(selection_245), SELECTION_245_SHA256)
    unit_identity = check_units(sources, units)
    if frozen.used_seeds & set(TEST_SEEDS):
        raise _E("a test seed was used by the selection")
    population = check_population(
        sources, {"train": [], "valid": [], "eval": list(TEST_SEEDS)}
    )
    registration = check_test_producer(
        population,
        frozen.producer,
        read_registered_producer(Path(test_producer), test_producer_sha256),
    )
    labelled = []
    for source in sources:
        manifest, decisions = read_labelled_source(source)
        wanted = set(manifest.splits["test"])
        chosen = [r for r in decisions if r.decision.key.seed in wanted]
        if {r.decision.key.seed for r in chosen} != wanted:
            raise _E(f"{source}: a test seed has no decision")
        labelled.extend(chosen)
    rows = scored_rows(labelled, frozen, v1)
    groups = {group: judge_group(group, rows[group]) for group in GROUPS}
    verdicts = {group: groups[group]["verdict"] for group in GROUPS}
    document = {
        "schema": RESULT_SCHEMA,
        "selection_sha256": SELECTION_V2_SHA256,
        "selection_245_sha256": SELECTION_245_SHA256,
        "feature_set": FEATURE_SET,
        "clip_epsilon": CLIP_EPSILON,
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "unit": "hanchan",
            "interval": "percentile 2.5 / 97.5",
        },
        "hold": {
            "min_positive_hanchan": HOLD_MIN_HANCHAN,
            "min_positive_episodes": HOLD_MIN_EPISODES,
        },
        "pass_rule": PASS_RULE,
        "joint_rule": "both A1 and A2 PASS; the two 95% intervals are not simultaneous",
        "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
        "units": unit_identity,
        "population": population,
        "producer_registration": registration,
        "code_revision_declared": code_revision,
        "verdicts": verdicts,
        "joint_pass": all(value == "PASS" for value in verdicts.values()),
        "groups": groups,
    }
    text = canonical_json_text(document)
    write_new_text(output, text)
    return document


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=__name__)
    commands = parser.add_subparsers(dest="command", required=True)
    tested = commands.add_parser("test")
    tested.add_argument("sources", type=Path, nargs="+")
    tested.add_argument("--selection", type=Path, required=True)
    tested.add_argument("--selection-245", type=Path, required=True)
    tested.add_argument("--test-producer", type=Path, required=True)
    tested.add_argument("--test-producer-sha256", required=True)
    tested.add_argument(
        "--unit-sha256", type=parse_unit, action="append", required=True
    )
    tested.add_argument("--code-revision", required=True)
    tested.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    document = run_test(
        arguments.sources,
        arguments.output,
        selection=arguments.selection,
        selection_245=arguments.selection_245,
        test_producer=arguments.test_producer,
        test_producer_sha256=arguments.test_producer_sha256,
        units=arguments.unit_sha256,
        code_revision=arguments.code_revision,
    )
    summary = {
        "verdicts": document["verdicts"],
        "joint_pass": document["joint_pass"],
        "groups": {
            group: {
                "support": value["support"],
                "delta_log_loss": value.get("delta", {}).get("log_loss"),
            }
            for group, value in document["groups"].items()
        },
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
