"""他家リーチ者の構造的待ち確率 v2 の学習・選択（lisbun/lisjong#285、学習専用の経路）。

#257のsource（``hand_belief_source``、chunk複数）のtrain / validを読み、v2推定器
（``riichi_wait_v2_estimator``）を1つの共有モデルとして当てはめ、L2強度をvalidで選ぶ。
条件は#285の事前登録と補足（2026-12-05）に従い、実行時に上書きするoptionはない。

```text
python -m lisjong.learning.riichi_wait_v2_evaluation select \\
    --selection-245 SELECTION_245.json --lisjong-revision SHA \\
    --output SELECTION.json UNIT0 UNIT1 UNIT2 UNIT3
```

ラベルを読む前に、次を照合し、一致しなければ止める（出力は作らない）。

- sourceが#257の登録済み4 unitそのものであること（unit順、各unitの``manifest.json``と
  ``coverage.json``のSHA-256が生成記録の値と一致。``REGISTERED_257_UNITS``）
- #245の凍結selectionが登録済みのSHA-256と一致し、v1の固定条件を満たすこと
- seed範囲（train 933000..933159 / valid 933160..933239 / eval 933240..933399）とproducer

元ZIP・archive・``generation.json``の照合は、select前にユーザー環境の既存の復元手順で行い
記録する。``--lisjong-revision``は申告値で、実行コードとの一致はselect前の手順で別に照合する。
eval（dev-eval）の行は作らない（開発中の診断専用で、選択には使わない）。
出力は直列化を済ませてから新規fileへ書き、書込みに失敗したら自分が作ったfileだけを消す。

## 行と群

行は「観測者の1打牌判断 × 対象席（観測者以外でリーチ中の席）」。エピソードは
(半荘seed, 局instance, 対象席)。正解は#257の全他家truthのうち対象席のもの。

- **A1**: #245（S1）の対象条件（``s1_scope_seat``）をそのまま使い、その対象席の行
- **A2**: 選んだ行動が打牌で、「他家のリーチ者が2人以上」または「観測者がリーチ中」の
  判断の、各対象席の行。打牌候補数の条件は課さない。内訳（記述のみ）は
  (a) 他家2人以上・観測者非リーチ、(b) 観測者リーチ・他家1人、(c) 観測者リーチ・他家2人以上

A1とA2は互いに排他的。どちらにも入らない行は使わない。

## 学習と選択

- fit: trainのA1∪A2の全行。各エピソードの重み1をその行で等分する（A1とA2にまたがる
  エピソードも合計1）。目的関数は#245と同じ（34牌種の和、切片は正則化しない）
- 選択: L2格子``(0.01, 0.1, 1, 10, 100)``のうち、validのA1・A2それぞれの
  episode-macro log loss（牌種平均 → エピソード内の行平均 → エピソード間の平均。重みは
  群ごと）の**等重み平均**が最小のもの。同値なら小さいL2
- 最低support（選択できるための最低条件。精度・検出力の保証ではない）: trainで両群に
  行があり、validで各群が10半荘以上かつ30エピソード以上。満たさなければ選択せずに止める。
  lossが非有限の場合も止める。格子の縮小・splitの変更・救済モデルの導入はしない

## A2 baseline（selectと同時に凍結）

formalでA2の比較相手にする牌種別出現率を、selectと同じ実行で求めて同じselectionへ保存する
（formalでは再fitしない）。

- fit: **trainのA2行だけ**。``fit_a2_prevalence``はtrainの行だけを受ける契約で、``select``は
  ``rows["train"]``だけを渡す（``V2Row``はsplitを持たないので、split境界は呼出し側で担保する）
- 重み: A2の行の中で各エピソードの重み1を等分し直す（A1とまたがるエピソードもA2内で合計1）
- 牌種tごとに ``p_t = (Σ w_i·y_{i,t} + 0.5) / (Σ w_i + 1)``（Jeffreys 0.5）。34牌種の
  canonical順（``lisjong.belief.canonical_axes``の牌種index順）。各値は有限かつ0 < p < 1
- 単体のhashは出さない。selection file全体のSHA-256で束縛する

formal test（各群のpaired bootstrapによる判定）はこのmoduleの範囲外で、別承認の後に扱う。
"""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import isfinite, log
from pathlib import Path

from lisjong.belief.fixed_point import SCALE
from lisjong.learning._canonical import canonical_json_text
from lisjong.learning.hand_belief_accuracy import (
    PRESET_257,
    check_population,
    kyoku_instances,
    load_245_model,
    s1_scope_seat,
)
from lisjong.learning.hand_belief_source import (
    HandBeliefLabelledDecision,
    read_labelled_source,
)
from lisjong.learning.riichi_deal_in_evaluation import fit_logistic
from lisjong.learning.riichi_wait_evaluation import L2_GRID, _patterns, feature_names
from lisjong.learning.riichi_wait_v2_estimator import (
    BIAS,
    CLIP_EPSILON,
    FEATURE_SET,
    Features,
    LogisticWaitModelV2,
    riichi_targets,
    wait_feature_table_v2,
)
from lisjong.policy_contract.action import DiscardAction
from lisjong.policy_contract.riichi import RiichiState

SELECTION_SCHEMA = "lisjong-riichi-wait-v2-selection-v2"
GROUPS = ("A1", "A2")
A2_SUBGROUPS = ("a_others2plus", "b_observer_others1", "c_observer_others2plus")
VALID_MIN_HANCHAN = 10
VALID_MIN_EPISODES = 30
ROW_PREDICATES = {
    "A1": "s1_scope_seat(decision) == target_seat",
    "A2": (
        "selected_action is DiscardAction and target_seat in riichi_targets and "
        "(len(riichi_targets) >= 2 or observer in riichi); no candidate-count condition"
    ),
}
A2_BASELINE_JEFFREYS = 0.5
A2_BASELINE_SPEC = {
    "kind": "tile-prevalence",
    "fit_rows": "train A2 rows only",
    "weighting": "each A2 episode's unit weight split over its A2 rows",
    "jeffreys": A2_BASELINE_JEFFREYS,
    "formula": "(sum w*y + jeffreys) / (sum w + 2*jeffreys)",
    "tile_order": "canonical 34 tile types (lisjong.belief.canonical_axes index order)",
}
OBJECTIVE = "equal-weight mean of the A1 and A2 valid episode-macro log losses"
_HEX40 = re.compile(r"[0-9a-f]{40}")


class RiichiWaitV2Error(ValueError):
    """入力・sourceの不整合（fail closed）。"""


class RiichiWaitV2Stop(RiichiWaitV2Error):
    """事前に固定した条件（最低support・有限のloss）を満たさず、選択を止める。"""


_E = RiichiWaitV2Error


# --- 行 --------------------------------------------------------------------


def row_group(decision, target_seat: int) -> str | None:
    """判断と対象席が、A1 / A2のどちらの行か。どちらでもなければ``None``。"""
    pi = decision.policy_input
    targets = riichi_targets(pi)
    if target_seat not in targets:
        return None
    if s1_scope_seat(decision) == target_seat:
        return "A1"
    if not isinstance(decision.selected_action, DiscardAction):
        return None
    observer = pi.players[int(pi.self_seat)].riichi is not RiichiState.NONE
    if len(targets) >= 2 or observer:
        return "A2"
    return None


def a2_subgroup(policy_input) -> str:
    observer = (
        policy_input.players[int(policy_input.self_seat)].riichi is not RiichiState.NONE
    )
    others = len(riichi_targets(policy_input))
    if not observer:
        return A2_SUBGROUPS[0]
    return A2_SUBGROUPS[1] if others == 1 else A2_SUBGROUPS[2]


@dataclass(frozen=True, slots=True)
class V2Row:
    """観測者の1判断 × 対象席1つ。``table``と``labels``は34牌種のcanonical順。"""

    seed: int
    episode: tuple[int, int]  # (局instance, 対象席)
    group: str
    subgroup: str | None
    table: tuple[Features, ...]
    labels: tuple[bool, ...]


def _wait_labels(truth) -> tuple[bool, ...]:
    raw = truth.wait_probability_raw
    if raw is None:
        raise _E("the truth lacks a wait table")
    return tuple(value == SCALE for value in raw)


def _rows_of(row: HandBeliefLabelledDecision, instance: int) -> Iterator[V2Row]:
    decision = row.decision
    pi = decision.policy_input
    truths = {opponent.seat: opponent.truth for opponent in row.opponents}
    for target in riichi_targets(pi):
        group = row_group(decision, target)
        if group is None:
            continue
        if target not in truths:
            raise _E(
                f"seed {decision.key.seed} sequence {decision.key.sequence}: "
                f"no truth for the target seat {target}"
            )
        yield V2Row(
            seed=decision.key.seed,
            episode=(instance, target),
            group=group,
            subgroup=a2_subgroup(pi) if group == "A2" else None,
            table=wait_feature_table_v2(pi, target),
            labels=_wait_labels(truths[target]),
        )


def build_rows(labelled: Sequence[HandBeliefLabelledDecision]) -> list[V2Row]:
    """ラベル付き判断からA1 / A2の行を作る（seed順・判断順）。"""
    by_seed = defaultdict(list)
    for row in labelled:
        by_seed[row.decision.key.seed].append(row)
    rows: list[V2Row] = []
    for seed in sorted(by_seed):
        instances = kyoku_instances(by_seed[seed])
        for row in sorted(by_seed[seed], key=lambda r: r.decision.key.sequence):
            rows.extend(_rows_of(row, instances[row.decision.key.sequence]))
    return rows


# --- 重み・fit ----------------------------------------------------------------


def episode_weights(rows: Sequence[V2Row]) -> list[float]:
    """各エピソードの重み1を、与えた行の集合の中で等分する。"""
    counts: dict[tuple[int, tuple[int, int]], int] = defaultdict(int)
    for row in rows:
        counts[(row.seed, row.episode)] += 1
    return [1.0 / counts[(row.seed, row.episode)] for row in rows]


def training_rows(rows: Sequence[V2Row]):
    """(特徴, ラベル, 重み)の牌単位の行。重みはA1∪A2をまとめたエピソード等分。"""
    for row, weight in zip(rows, episode_weights(rows)):
        for features, label in zip(row.table, row.labels):
            yield features, label, weight


def fit(tile_rows, l2: float) -> LogisticWaitModelV2:
    names = feature_names(tile_rows)
    if BIAS not in names:
        raise _E("no training rows")
    ordered = (BIAS, *[name for name in names if name != BIAS])
    solved = fit_logistic(_patterns(tile_rows, ordered), len(ordered), l2)
    if not all(isfinite(weight) for weight in solved):
        raise RiichiWaitV2Stop(f"a non-finite coefficient at L2 {l2}")
    return LogisticWaitModelV2(
        weights=tuple((name, weight) for name, weight in zip(ordered, solved))
    )


def fit_a2_prevalence(train_rows: Sequence[V2Row]) -> tuple[float, ...]:
    """trainのA2行だけから牌種別出現率（episode重み・Jeffreys 0.5）を求める。

    呼出し側はtrain splitの行だけを渡す（``V2Row``はsplitを持たない）。A1の行は除く。
    """
    rows = [row for row in train_rows if row.group == "A2"]
    if not rows:
        raise RiichiWaitV2Stop("train has no A2 row for the A2 baseline")
    total = 0.0
    positive = [0.0] * 34
    for row, weight in zip(rows, episode_weights(rows)):
        if len(row.labels) != 34:
            raise _E("a row without 34 wait labels")
        total += weight
        for index, label in enumerate(row.labels):
            if label:
                positive[index] += weight
    jeffreys = A2_BASELINE_JEFFREYS
    probabilities = tuple(
        (value + jeffreys) / (total + 2 * jeffreys) for value in positive
    )
    if not all(isfinite(p) and 0.0 < p < 1.0 for p in probabilities):
        raise RiichiWaitV2Stop("a non-finite or degenerate A2 baseline probability")
    return probabilities


# --- 指標 ------------------------------------------------------------------


def group_log_loss(model: LogisticWaitModelV2, rows: Sequence[V2Row]) -> float:
    """episode-macro log loss（牌種平均 → エピソード内の行平均 → エピソード間の平均）。"""
    if not rows:
        raise RiichiWaitV2Stop("no row to evaluate")
    per_episode: dict[tuple[int, tuple[int, int]], list[float]] = defaultdict(list)
    for row in rows:
        probabilities = model.predict_table(row.table)
        loss = sum(
            -log(p if label else 1.0 - p) for p, label in zip(probabilities, row.labels)
        ) / len(row.labels)
        per_episode[(row.seed, row.episode)].append(loss)
    value = sum(sum(v) / len(v) for v in per_episode.values()) / len(per_episode)
    if not isfinite(value):
        raise RiichiWaitV2Stop("a non-finite log loss")
    return value


def support(rows: Sequence[V2Row]) -> dict[str, object]:
    """群・A2内訳ごとの行数・エピソード数・半荘数。"""

    def counts(selected):
        return {
            "rows": len(selected),
            "episodes": len({(r.seed, r.episode) for r in selected}),
            "hanchan": len({r.seed for r in selected}),
        }

    result: dict[str, object] = {
        group: counts([r for r in rows if r.group == group]) for group in GROUPS
    }
    result["A2_subgroups"] = {
        name: counts([r for r in rows if r.subgroup == name]) for name in A2_SUBGROUPS
    }
    return result


def check_support(train: Sequence[V2Row], valid: Sequence[V2Row]) -> None:
    """選択できるための最低条件。満たさなければ``RiichiWaitV2Stop``。"""
    train_support, valid_support = support(train), support(valid)
    for group in GROUPS:
        if not train_support[group]["rows"]:
            raise RiichiWaitV2Stop(f"train has no {group} row")
        counted = valid_support[group]
        if (
            counted["hanchan"] < VALID_MIN_HANCHAN
            or counted["episodes"] < VALID_MIN_EPISODES
        ):
            raise RiichiWaitV2Stop(
                f"valid {group} has {counted['hanchan']} hanchan and "
                f"{counted['episodes']} episodes (needs {VALID_MIN_HANCHAN} and "
                f"{VALID_MIN_EPISODES})"
            )


def choose_l2(
    tile_rows, valid: Sequence[V2Row]
) -> tuple[float, LogisticWaitModelV2, list[dict[str, object]]]:
    """格子の各L2でfitし、validの両群のlossの等重み平均で選ぶ（同値なら小さいL2）。"""
    by_group = {group: [r for r in valid if r.group == group] for group in GROUPS}
    grid = []
    for l2 in L2_GRID:
        model = fit(tile_rows, l2)
        losses = {group: group_log_loss(model, by_group[group]) for group in GROUPS}
        objective = sum(losses.values()) / len(GROUPS)
        if not isfinite(objective):
            raise RiichiWaitV2Stop("a non-finite selection objective")
        grid.append((objective, l2, model, losses))
    objective, l2, model, _ = min(grid, key=lambda item: (item[0], item[1]))
    entries = [
        {"l2": value, "valid_log_loss": losses, "objective": score}
        for score, value, _, losses in grid
    ]
    return l2, model, entries


# --- 実行 ------------------------------------------------------------------


# #257の生成記録（lisbun/lisjong#257 issuecomment-6037482397）の4 unit。sourceから
# 計算した値ではなく、生成時に独立に記録した値を期待値とする。
REGISTERED_257_UNITS = (
    (
        "f5e4300e9148c6ec31213f583780f2c30ea8ca84d00523f55eff2b688778e578",
        "19b7e9b2940d6c325802e211a636433cbb027f9b937c750f10b9b05207bfc180",
    ),
    (
        "d60cd3df057f077b191f9b38620862b476932d1e80a750f87b3cff351cf0a048",
        "09037bfc7796cdc17069042744dbb7cb28f92970d3e7109cc4fa481b568e3250",
    ),
    (
        "5f5e4c0ec93090ee68370d9dc9ebea0075aa9bf0c18c58b471a4a2182ffd56cc",
        "bd95940a7a040f6ced8c1d0a396ac203d8ac682aeb894b18600d2cdcee9ae9a0",
    ),
    (
        "14b3eb9d015b2ce9819e9afc77d5740cdbd3dd75f9745a9b2b2234b7df76dcd6",
        "4fa10e1140658afee4de1c5f36337f90ce197172ccab014f65564fe6d1628c73",
    ),
)
# #245の凍結selection（lisbun/lisjong#245 issuecomment-5994603761）
SELECTION_245_SHA256 = (
    "14475264d7fe4137a9ac8a23ee1d27b420bff2f4434c6e93ca72ecfcf24ccc38"
)


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_registered_units(sources: Sequence[Path]) -> list[dict[str, str]]:
    """sourceが登録済みの4 unitそのものか（unit順、manifest・coverageのSHA-256）。

    ラベルは読まない。元ZIP・archive・``generation.json``の照合は、select前にユーザー
    環境の既存の復元手順（``restore_unit``）で行い、記録する（ここでは扱わない）。
    """
    registered = REGISTERED_257_UNITS
    if len(sources) != len(registered):
        raise _E(f"give exactly the {len(registered)} registered units, in unit order")
    identity = []
    for index, (source, (manifest, coverage)) in enumerate(zip(sources, registered)):
        for name, expected in (
            ("manifest.json", manifest),
            ("coverage.json", coverage),
        ):
            actual = _file_sha256(Path(source) / name)
            if actual is None:
                raise _E(f"unit {index}: {name} is missing")
            if actual != expected:
                raise _E(f"unit {index}: {name} does not match the registered SHA-256")
        identity.append({"manifest_sha256": manifest, "coverage_sha256": coverage})
    return identity


def _split_rows(sources: Sequence[Path]) -> dict[str, list[V2Row]]:
    result: dict[str, list[V2Row]] = {"train": [], "valid": []}
    for source in sources:
        manifest, labelled = read_labelled_source(source)
        for split in result:
            wanted = set(manifest.splits[split])
            chosen = [r for r in labelled if r.decision.key.seed in wanted]
            if {r.decision.key.seed for r in chosen} != wanted:
                raise _E(f"{source}: a {split} seed has no decision")
            result[split].extend(build_rows(chosen))
    return result


def write_new_text(path: Path, text: str) -> None:
    """新しいfileだけへ書く。書込み・flush・closeのどれかが失敗したら、自分が作った
    fileだけを消して例外を送出する（既存fileは``open("x")``で拒否し、消さない）。"""
    stream = path.open("x", encoding="utf-8", newline="\n")
    try:
        try:
            stream.write(text)
        finally:
            stream.close()
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def select(
    sources: Sequence[Path],
    output: Path,
    *,
    selection_245: Path,
    lisjong_revision: str,
) -> dict[str, object]:
    """登録identityを照合してから、v2の共有モデルを当てはめL2を選ぶ。

    ``lisjong_revision``は実行者が申告する値で、実行コードとの一致はこの関数では
    証明しない。clean checkout / installed revisionとの照合は、select前の手順で別に
    行い記録する。
    """
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not _HEX40.fullmatch(lisjong_revision):
        raise _E("the lisjong revision must be a full 40-hex commit id")
    sources = [Path(source) for source in sources]
    registered = check_registered_units(sources)
    load_245_model(Path(selection_245), SELECTION_245_SHA256)
    population = check_population(sources, PRESET_257.expected())
    rows = _split_rows(sources)
    check_support(rows["train"], rows["valid"])
    a2_baseline = fit_a2_prevalence(rows["train"])
    tile_rows = list(training_rows(rows["train"]))
    chosen_l2, model, grid = choose_l2(tile_rows, rows["valid"])
    document = {
        "schema": SELECTION_SCHEMA,
        "feature_set": FEATURE_SET,
        "feature_names": [name for name, _ in model.weights],
        "clip_epsilon": CLIP_EPSILON,
        "row_predicates": ROW_PREDICATES,
        "groups": list(GROUPS),
        "a2_subgroups": list(A2_SUBGROUPS),
        "episode": "(hanchan seed, kyoku instance, target seat)",
        "training": "train A1+A2 rows, each episode's unit weight split over its rows",
        "objective": OBJECTIVE,
        "valid_min_support": {
            "hanchan": VALID_MIN_HANCHAN,
            "episodes": VALID_MIN_EPISODES,
        },
        "l2_grid": grid,
        "chosen_l2": chosen_l2,
        "model": {"feature_set": model.feature_set, "weights": dict(model.weights)},
        "a2_baseline": {**A2_BASELINE_SPEC, "probabilities": list(a2_baseline)},
        "registered_units": registered,
        "selection_245_sha256": SELECTION_245_SHA256,
        "population": population,
        "split_preset": {"preset_id": PRESET_257.preset_id, **PRESET_257.expected()},
        "lisjong_revision_declared": lisjong_revision,
        "support": {name: support(value) for name, value in rows.items()},
    }
    # 直列化を先に済ませ、失敗しても出力fileを作らない
    text = canonical_json_text(document)
    write_new_text(output, text)
    return document


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=__name__)
    commands = parser.add_subparsers(dest="command", required=True)
    select_parser = commands.add_parser("select")
    select_parser.add_argument("sources", type=Path, nargs="+")
    select_parser.add_argument("--selection-245", type=Path, required=True)
    select_parser.add_argument("--lisjong-revision", required=True)
    select_parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    document = select(
        arguments.sources,
        arguments.output,
        selection_245=arguments.selection_245,
        lisjong_revision=arguments.lisjong_revision,
    )
    summary = {
        "chosen_l2": document["chosen_l2"],
        "l2_grid": document["l2_grid"],
        "support": document["support"],
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
