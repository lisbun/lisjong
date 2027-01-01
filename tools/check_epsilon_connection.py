"""手元のEpsilon AI Reviewerを動かし、合法手と応答時間を確かめるtool。

解析アプリに入っているエンジンを、アプリの画面を使わずに子プロセスとして起動する。合成の対局
（`external_engine_check.json.gz`）だけを渡し、次を確かめる。

1. 合成の対局を、全て牌譜として受け付けるか
2. 各判断の合法手が、`lisjong-engine`（天鳳の設定）と同じか
3. 候補の値が全て有限の数か
4. 1つの判断を評価する時間が、平均0.5秒以内か

Python 3.11以上の標準ライブラリだけで動く。通信、ダウンロード、実際の牌譜の読み込み、対局サイトへの
接続はしない。解析の結果は一時フォルダーに置いて最後に消し、アプリの保存先には触れない。
Epsilon（GPL-3.0）のコードは含まず、別のプロセスとして動かすだけである。

    python tools/check_epsilon_connection.py

アプリが見つからない時は、`--engine`で入っているフォルダーを指定する。`--download`で、手元の
インストーラーやzipを公表されたSHA-256と照合できる。
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

DATA = Path(__file__).with_name("external_engine_check.json.gz")
DATA_FORMAT = "lisjong-external-engine-check-v1"
REPORT = Path("epsilon_connection_result.json")
JAR = Path("lib") / "epsilon-reviewer.jar"
ENGINE_PLACES = (Path(), Path("engine"), Path("resources") / "engine")
AVERAGE_LIMIT_SECONDS = 0.5
SINGLE_DECISIONS = 60
MISMATCH_EXAMPLES = 20

# https://github.com/KoutaChan/Epsilon/releases/tag/epsilon-prism-4p-v4.0 の公表値。
PUBLISHED = {
    "2df3c038f1b60a3b9d2037dcf855dd9c4cdfd9cd98e3db7c927cf6877bdc25e3": (
        "v4.0 Epsilon-AI-Reviewer-Setup-win-x64.exe"
    ),
    "64083a11383d651e9e024012b3bd0b872f817780dd06a05123612bedf5fcb5a4": (
        "v4.0 epsilon-prism-1.0-SNAPSHOT-all.jar"
    ),
    "d2e67af6946631890db3b088feb48cc5bf85f0ca8d29c1f680cdb6986893a34b": (
        "v760 epsilon-prism-1.0-SNAPSHOT-all.jar"
    ),
    "502074c14410b2cfd67da35e83f644f6292564f8afb8b9c7bfc1dacc2ffb1631": (
        "v4.0 epsilon-prism-v4.0-all.zip"
    ),
    "8cc0ea87cc29abf066ef5ed64f79d4543fb7f10e25cbba998acb8e588c04cf3e": (
        "v4.0 epsilon-prism-v4.0-attack.zip"
    ),
    "daaa68b32baf8c421fbaa2eb75a05a1087972d9b6c6f934e4979fd0bca789fab": (
        "v4.0 epsilon-prism-v4.0-balance.zip"
    ),
    "7e6b3d094a7e1b9f91988c50d1d185b81328b56cb4929c7d8035e048f1bdf817": (
        "v4.0 epsilon-prism-v4.0-defence.zip"
    ),
}

# 解析アプリが同梱する推論ライブラリ（desktop/native.json）の公表値。
NATIVE = {
    "c10.dll": "741b809377335af07b889f7a2bc616b43f50ab13e3dd7a2774f1e3c8c8872853",
    "djl_torch.dll": "b6b5d5a0df58657fdacd20acebd32f9f3b32e8e2c74ba00370201640da1afca7",
    "libiomp5md.dll": "eb14cf741b10a6ca176acded284bff7b069e421f49927e28fef9685c6f62abf3",
    "torch.dll": "55a2e13946d0af1abf532f3340f410cda8cebcd3e768c1ad768c7a1021e3f601",
    "torch_cpu.dll": "f31ca43359b065449bc4f3e3f53a4ade7d5e462ff230ccfdbac2bc637dd63cfa",
    "torch_global_deps.dll": (
        "68a927105265e11e3b758ab20718ddb3e47c4d8442215966d742c8bec93025df"
    ),
    "uv.dll": "fa569e682fc5fb7a8eb94c6829af9f30a569748dbbc6bce39735d48bc960bcf8",
}


class CheckError(Exception):
    """確認を続けられない理由。"""


class EngineRefused(CheckError):
    """エンジンが要求を断った。"""


# ---- 行動の番号 ----


def _tile_names() -> list[str]:
    suited = [f"{rank}{suit}" for suit in "mps" for rank in range(1, 10)]
    return suited + list("ESWNPFC")


def _action_tokens() -> list[str]:
    """Epsilonの行動の番号（0始まり）を、合成の対局と同じ合法手の表記にする表。"""
    tiles = _tile_names()
    red = ["5mr", "5pr", "5sr"]

    def discards(prefix: str) -> list[str]:
        names = [*tiles, *(f"{tile}*" for tile in tiles)]
        names += [*red, *(f"{tile}*" for tile in red)]
        return [prefix + name for name in names]

    def chis(with_red: bool) -> list[str]:
        names = []
        for suit in "mps":
            for start in range(1, 8):
                for called in range(start, start + 3):
                    hand = [rank for rank in range(start, start + 3) if rank != called]
                    if with_red and 5 not in hand:
                        continue
                    consumed = [
                        f"{rank}{suit}{'r' if with_red and rank == 5 else ''}"
                        for rank in hand
                    ]
                    names.append("-".join(["chi", *consumed]))
        return names

    pons = [f"pon-{tile}-{tile}" for tile in tiles]
    pons += [f"pon-{tile[:-1]}-{tile}" for tile in red]
    kans = [
        f"{kind}-{tile}" for kind in ("daiminkan", "ankan", "kakan") for tile in tiles
    ]
    return [
        *discards(""),
        *chis(with_red=False),
        *chis(with_red=True),
        *pons,
        *kans,
        *discards("riichi-"),
        "tsumo",
        "ron",
        "pass",
        "kyushu",
    ]


ACTION_TOKENS = _action_tokens()


def action_token(action_id: int) -> str:
    if 0 <= action_id < len(ACTION_TOKENS):
        return ACTION_TOKENS[action_id]
    return f"unknown-{action_id}"


# ---- エンジンの場所と版 ----


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _registered_folders() -> list[Path]:
    """Windowsの「インストールされているアプリ」に書かれた場所。"""
    if sys.platform != "win32":
        return []
    import winreg

    places = []
    uninstall = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            parent = winreg.OpenKey(root, uninstall)
        except OSError:
            continue
        with parent:
            for index in range(winreg.QueryInfoKey(parent)[0]):
                try:
                    with winreg.OpenKey(parent, winreg.EnumKey(parent, index)) as key:
                        name = winreg.QueryValueEx(key, "DisplayName")[0]
                        place = winreg.QueryValueEx(key, "InstallLocation")[0]
                except OSError:
                    continue
                if "epsilon" in str(name).lower() and place:
                    places.append(Path(str(place).strip('"')))
    return places


def _usual_folders() -> list[Path]:
    places = []
    for variable, *rest in (
        ("LOCALAPPDATA", "Programs"),
        ("LOCALAPPDATA",),
        ("ProgramFiles",),
        ("ProgramFiles(x86)",),
    ):
        base = os.environ.get(variable)
        if base:
            folder = Path(base, *rest)
            places += sorted(folder.glob("*psilon*")) if folder.is_dir() else []
    return places


def find_engine(given: Path | None) -> Path:
    places = [given] if given else [*_registered_folders(), *_usual_folders()]
    for place in places:
        folder = place if place.is_dir() else place.parent
        for inner in ENGINE_PLACES:
            if (folder / inner / JAR).is_file():
                return (folder / inner).resolve()
    if given:
        raise CheckError(f"指定した場所に {JAR.as_posix()} がありません。")
    raise CheckError(
        "解析アプリ（Epsilon AI Reviewer）が見つかりません。入っているフォルダーを"
        "--engine で指定してください。"
    )


def _model_digest(folder: Path) -> str:
    """models.jsonのsha256と同じ計算（名前の順に、名前・大きさ・中身をつなぐ）。"""
    digest = hashlib.sha256()
    files = [path for path in folder.rglob("*") if path.is_file()]
    for path in sorted(files, key=lambda item: item.relative_to(folder).as_posix()):
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        digest.update(struct.pack(">Q", path.stat().st_size))
        with path.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
    return digest.hexdigest()


def inspect_engine(engine: Path) -> dict:
    native = {}
    for name, expected in NATIVE.items():
        path = engine / "native" / name
        native[name] = (
            "missing"
            if not path.is_file()
            else "match"
            if sha256(path) == expected
            else "different"
        )
    catalog = json.loads((engine / "models" / "models.json").read_text("utf-8"))
    models = []
    for model in catalog["models"]:
        recorded = model.get("sha256")
        actual = _model_digest(engine / "models" / model["checkpoint"])
        models.append(
            {
                "modelId": model["modelId"],
                "revision": model["revision"],
                "sha256": actual,
                "files": "unrecorded"
                if recorded is None
                else "match"
                if recorded == actual
                else "different",
            }
        )
    return {"jar_sha256": sha256(engine / JAR), "native": native, "models": models}


# ---- 子プロセスとのやり取り ----


def launch_command(engine: Path) -> list[str]:
    java = engine / "runtime" / "bin" / "java.exe"
    return [
        str(java),
        "-Xms32m",
        "-Xmx1g",
        "-XX:+UseSerialGC",
        "-Dfile.encoding=UTF-8",
        "-Dlogback.configurationFile=reviewer-stdio-logback.xml",
        "-cp",
        str(JAR),
        "com.epsilon.reviewer.StdioMain",
    ]


def launch_environment(engine: Path, work: Path) -> dict[str, str]:
    """解析アプリと同じ設定。保存先・ログ・キャッシュだけを一時フォルダーにする。"""
    dropped = {"JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS", "JDK_JAVA_OPTIONS"}
    kept = {name: value for name, value in os.environ.items() if name not in dropped}
    cache = str(work / "djl")
    return kept | {
        "EPSILON_REVIEWER_DATA": str(work / "results"),
        "EPSILON_REVIEWER_MODELS": str(engine / "models" / "models.json"),
        "EPSILON_REVIEWER_LOGS": str(work / "logs"),
        "PYTORCH_LIBRARY_PATH": str(engine / "native"),
        "PYTORCH_FLAVOR": "cpu",
        "PYTORCH_VERSION": "2.11.0",
        "DJL_OFFLINE": "true",
        "OPT_OUT_TRACKING": "true",
        "ENGINE_CACHE_DIR": cache,
        "DJL_CACHE_DIR": cache,
        "OMP_NUM_THREADS": "2",
        "KMP_BLOCKTIME": "1",
    }


class EngineProcess:
    """フレーム（長さ付きのJSONと本文）で話す子プロセス。"""

    def __init__(
        self, command: list[str], *, cwd: Path, env: dict[str, str], log: Path
    ) -> None:
        self._log = log.open("wb")
        try:
            self._process = subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            self._log.close()
            raise CheckError(f"エンジンを起動できません: {error.strerror}") from error
        self._frames: queue.Queue = queue.Queue()
        self._next = 1
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        stream = self._process.stdout
        try:
            while True:
                header = self._block(stream)
                self._frames.put((json.loads(header), self._block(stream)))
        except EOFError:
            pass
        except ValueError:
            pass
        # 終わりの印。閉じたか、フレームとして読めない出力があった。
        self._frames.put(None)

    @staticmethod
    def _block(stream) -> bytes:
        size = stream.read(4)
        if len(size) < 4:
            raise EOFError
        length = struct.unpack(">I", size)[0]
        block = stream.read(length)
        if len(block) < length:
            raise EOFError
        return block

    def _receive(self, timeout: float) -> tuple[dict, bytes]:
        try:
            frame = self._frames.get(timeout=timeout)
        except queue.Empty:
            raise CheckError(f"{timeout:.0f}秒待っても応答がありません。") from None
        if frame is None:
            raise CheckError("エンジンが途中で終了しました。")
        return frame

    def wait_ready(self, timeout: float) -> None:
        header, _ = self._receive(timeout)
        if header.get("event") != "ready":
            raise EngineRefused(f"エンジンが起動できません: {header.get('error')}")

    def request(
        self, command: str, request: dict, body: bytes = b"", timeout: float = 120
    ) -> tuple[dict | None, bytes]:
        header = {"id": self._next, "command": command, "request": request}
        self._next += 1
        data = json.dumps(header).encode()
        frame = struct.pack(">I", len(data)) + data + struct.pack(">I", len(body))
        try:
            self._process.stdin.write(frame + body)
            self._process.stdin.flush()
        except OSError:
            raise CheckError("エンジンが途中で終了しました。") from None
        answer, content = self._receive(timeout)
        if answer.get("id") != header["id"]:
            raise CheckError("応答の順番が要求と合いません。")
        if not answer.get("ok"):
            error = answer.get("error") or {}
            raise EngineRefused(f"{error.get('code')}: {error.get('message')}")
        return answer.get("response"), content

    def close(self) -> None:
        try:
            self._process.stdin.close()
        except OSError:
            pass
        try:
            self._process.wait(5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._reader.join(5)
        self._process.stdout.close()
        self._log.close()


# ---- 照合 ----

MOVES = {"tsumo", "dahai", "chi", "pon", "daiminkan", "ankan", "kakan"}


def document_decisions(document: dict) -> list[dict]:
    """結果の文書から判断を取り出す。

    局・その局で起きた手の数・席で、合成の対局の判断と対応させる。
    """
    decisions = []
    for index, round_ in enumerate(document["rounds"]):
        moves = events = 0
        for step in round_["steps"]:
            if "event" in step:
                events += 1
                moves += step["event"] in MOVES
                continue
            decisions.append(
                {
                    "key": (index, moves, step["seat"]),
                    "event": round_["firstEvent"] + events,
                    "candidates": step["candidates"],
                    "chosen": step.get("chosen"),
                }
            )
    return decisions


def _problem(kind: str, key: tuple, **fields) -> dict:
    return {"kind": kind, "round": key[0], "moves": key[1], "seat": key[2], **fields}


def compare(expected: list[list], actual: list[dict]) -> tuple[Counter, list[dict]]:
    """合法手の集合・選んだ手・値を照合し、件数と食い違いを返す。"""
    counts: Counter[str] = Counter()
    problems = []
    remaining = {(row[0], row[1], row[2]): row for row in expected}
    for decision in actual:
        key = decision["key"]
        row = remaining.pop(key, None)
        legal = [action_token(item[0]) for item in decision["candidates"]]
        values = [item[1] for item in decision["candidates"]]
        if row is None:
            counts["extra"] += 1
            problems.append(_problem("extra", key, epsilon=sorted(legal)))
            continue
        counts["compared"] += 1
        if sorted(legal) != row[3]:
            counts["legal_mismatch"] += 1
            problems.append(
                _problem(
                    "legal_mismatch",
                    key,
                    only_epsilon=sorted(set(legal) - set(row[3])),
                    only_lisjong=sorted(set(row[3]) - set(legal)),
                    actions=[item[0] for item in decision["candidates"]],
                )
            )
        chosen = decision["chosen"]
        if chosen is not None and legal[chosen] != row[4]:
            counts["chosen_mismatch"] += 1
            problems.append(
                _problem("chosen_mismatch", key, epsilon=legal[chosen], lisjong=row[4])
            )
        if not values or not all(
            isinstance(value, int | float) and math.isfinite(value) for value in values
        ):
            counts["bad_value"] += 1
            problems.append(_problem("bad_value", key))
    for key, row in remaining.items():
        counts["missing"] += 1
        problems.append(_problem("missing", key, lisjong=row[3]))
    return counts, problems


def record_bytes(game: dict) -> bytes:
    lines = (
        json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        for event in game["record"]
    )
    return ("\n".join(lines) + "\n").encode()


def analyze(process: EngineProcess, game: dict, model: dict) -> tuple[str, dict, float]:
    """1本を解析し、結果のid・文書・かかった秒を返す。"""
    imported, _ = process.request("importBytes", {}, record_bytes(game))
    started = time.perf_counter()
    job, _ = process.request(
        "startAnalysis",
        {
            "recordId": imported["recordId"],
            "modelId": model["modelId"],
            "revision": model["revision"],
        },
    )
    while job["status"] in {"queued", "running", "saving"}:
        if time.perf_counter() - started > 1800:
            raise CheckError("解析が30分たっても終わりません。")
        time.sleep(0.05)
        job, _ = process.request("job", {"jobId": job["jobId"]})
    seconds = time.perf_counter() - started
    if job["status"] != "completed":
        raise EngineRefused(f"解析が{job['status']}: {job.get('error')}")
    _, content = process.request("result", {"resultId": job["resultId"]})
    return job["resultId"], json.loads(gzip.decompress(content)), seconds


def time_single_decisions(
    process: EngineProcess, result_id: str, decisions: list[dict], count: int
) -> dict:
    """解析済みの局面を1つずつ評価し直し、1判断の時間と値の再現を確かめる。"""
    choices = [item for item in decisions if len(item["candidates"]) > 1]
    step = max(1, len(choices) // count)
    seconds = []
    different = 0
    for decision in choices[::step][:count]:
        index, _, seat = decision["key"]
        request = {
            "resultId": result_id,
            "round": index,
            "eventIndex": decision["event"],
            "seat": seat,
            "edits": {},
        }
        started = time.perf_counter()
        answer, _ = process.request("scenario", request)
        seconds.append(time.perf_counter() - started)
        again = {item[0]: item[1] for item in answer["candidates"]}
        first = {item[0]: item[1] for item in decision["candidates"]}
        different += again.keys() != first.keys() or any(
            not math.isclose(again[key], first[key], abs_tol=1e-4) for key in first
        )
    ordered = sorted(seconds)
    return {
        "count": len(ordered),
        "average": sum(ordered) / len(ordered),
        "median": ordered[len(ordered) // 2],
        "p95": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
        "max": ordered[-1],
        "different_values": different,
    }


# ---- 全体の流れ ----


def choose_models(models: list[dict]) -> list[dict]:
    """四人打ちのv4を全て使う。なければ、使える四人打ちのモデルを使う。"""
    usable = [item for item in models if item["seats"] == 4 and item["available"]]
    v4 = [item for item in usable if item["version"].startswith("v4")]
    balance_first = sorted(v4, key=lambda item: "balance" not in item["modelId"])
    return balance_first or usable


def check_model(
    process: EngineProcess, model: dict, games: list[dict], singles: int
) -> dict:
    counts: Counter[str] = Counter()
    report = {
        "modelId": model["modelId"],
        "version": model["version"],
        "reward": model.get("reward"),
        "games": [],
        "examples": [],
    }
    for game in games:
        entry = {"seed": game["seed"], "decisions": len(game["decisions"])}
        report["games"].append(entry)
        try:
            result_id, document, seconds = analyze(process, game, model)
        except EngineRefused as error:
            counts["refused"] += 1
            entry["refused"] = str(error)
            continue
        decisions = document_decisions(document)
        found, problems = compare(game["decisions"], decisions)
        counts += found
        report["examples"] += [{"seed": game["seed"], **item} for item in problems]
        entry["seconds"] = round(seconds, 2)
        report["temperature"] = document.get("temperature")
        if "single" not in report and decisions:
            report["single"] = time_single_decisions(
                process, result_id, decisions, singles
            )
    report["examples"] = report["examples"][:MISMATCH_EXAMPLES]
    report["counts"] = dict(counts)
    return report


def judge(reports: list[dict]) -> dict[str, bool]:
    """始める前に決めた4つの条件を満たすか。"""
    total: Counter[str] = Counter()
    for report in reports:
        total.update(report["counts"])
    different = ("legal_mismatch", "chosen_mismatch", "missing", "extra")
    singles = [report["single"] for report in reports if "single" in report]
    return {
        "合成の対局を全て受け付けた": total["refused"] == 0,
        "合法手が全て一致した": total["compared"] > 0
        and not any(total[name] for name in different),
        "候補の値が全て有限の数": total["compared"] > 0 and total["bad_value"] == 0,
        f"1判断の平均が{AVERAGE_LIMIT_SECONDS}秒以内": len(singles) == len(reports)
        and all(item["average"] <= AVERAGE_LIMIT_SECONDS for item in singles),
    }


def describe(result: dict) -> str:
    """貼り付けるための要約。個人のフォルダー名は含めない。"""
    machine = result["machine"]
    lines = [
        "=== Epsilon 接続確認 ===",
        f"環境: {machine['system']} / 論理CPU {machine['cpus']} / "
        f"Python {machine['python']}",
        f"jar: {result['engine']['jar_sha256'][:16]}",
        "推論ライブラリ: "
        + (
            "全て公表値と一致"
            if set(result["engine"]["native"].values()) == {"match"}
            else str(result["engine"]["native"])
        ),
    ]
    for model in result["engine"]["models"]:
        lines.append(
            f"同梱モデル: {model['modelId']} {model['revision']} "
            f"{model['sha256'][:16]} ({model['files']})"
        )
    lines.append(f"起動: {result['startup_seconds']:.1f}秒")
    for report in result["models"]:
        counts = report["counts"]
        lines.append(f"--- {report['modelId']} ({report['version']}) ---")
        for game in report["games"]:
            outcome = (
                f"拒否 {game['refused']}"
                if "refused" in game
                else f"解析 {game['seconds']}秒"
            )
            lines.append(f"対局 {game['seed']}: {game['decisions']}判断 / {outcome}")
        lines.append(
            f"照合 {counts.get('compared', 0)}判断 / "
            f"合法手の不一致 {counts.get('legal_mismatch', 0)} / "
            f"選んだ手の不一致 {counts.get('chosen_mismatch', 0)} / "
            f"判断の不足 {counts.get('missing', 0)}・余分 {counts.get('extra', 0)} / "
            f"値の異常 {counts.get('bad_value', 0)}"
        )
        if "single" in report:
            single = report["single"]
            lines.append(
                f"1判断ずつ {single['count']}回: 平均 {single['average']:.3f}秒 / "
                f"中央 {single['median']:.3f}秒 / 95% {single['p95']:.3f}秒 / "
                f"最大 {single['max']:.3f}秒 / 値の違い {single['different_values']}"
            )
        for item in report["examples"][:3]:
            lines.append(f"例: {json.dumps(item, ensure_ascii=False)}")
    lines.append("--- 判定 ---")
    for name, passed in result["verdict"].items():
        lines.append(f"{'OK' if passed else 'NG'}: {name}")
    return "\n".join(lines)


def load_games(path: Path) -> list[dict]:
    if not path.is_file():
        raise CheckError(f"{path.name} を、このtoolと同じフォルダーに置いてください。")
    document = json.loads(gzip.decompress(path.read_bytes()))
    if document.get("format") != DATA_FORMAT:
        raise CheckError("合成の対局の形式が、このtoolと合いません。")
    return document["games"]


def run(engine: Path, command: list[str], singles: int) -> dict:
    games = load_games(DATA)
    print("ファイルを照合しています。", flush=True)
    inspected = inspect_engine(engine)
    with tempfile.TemporaryDirectory(
        prefix="epsilon-check-", ignore_cleanup_errors=True
    ) as folder:
        work = Path(folder)
        for name in ("results", "logs", "djl"):
            (work / name).mkdir()
        started = time.perf_counter()
        process = EngineProcess(
            command,
            cwd=engine,
            env=launch_environment(engine, work),
            log=work / "logs" / "stderr.log",
        )
        try:
            process.wait_ready(120)
            startup = time.perf_counter() - started
            catalog, _ = process.request("models", {})
            models = choose_models(catalog["models"])
            if not models:
                raise CheckError("使える四人打ちのモデルがありません。")
            reports = []
            for index, model in enumerate(models):
                print(f"{model['modelId']} を確認しています。", flush=True)
                # 合法手はモデルによらないので、2つ目からは1本だけにする。
                used = games if index == 0 else games[:1]
                reports.append(check_model(process, model, used, singles))
        finally:
            process.close()
    return {
        "machine": {
            "system": f"{platform.system()} {platform.release()}",
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "engine": inspected,
        "startup_seconds": startup,
        "models": reports,
        "verdict": judge(reports),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", type=Path, help="解析アプリのフォルダー")
    parser.add_argument(
        "--download",
        type=Path,
        action="append",
        default=[],
        help="公表されたSHA-256と照合する、手元のファイル",
    )
    parser.add_argument("--singles", type=int, default=SINGLE_DECISIONS)
    parser.add_argument("--output", type=Path, default=REPORT)
    arguments = parser.parse_args(argv)
    # 日本語を表せない端末でも、途中で止めない。
    sys.stdout.reconfigure(errors="replace")
    try:
        for path in arguments.download:
            if not path.is_file():
                raise CheckError(f"ファイルがありません: {path.name}")
            known = PUBLISHED.get(sha256(path), "公表値のどれとも一致しません")
            print(f"{path.name}: {known}")
        engine = find_engine(arguments.engine)
        result = run(engine, launch_command(engine), arguments.singles)
    except CheckError as error:
        print(f"確認できませんでした: {error}")
        return 2
    arguments.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(describe(result))
    print(f"詳しい結果: {arguments.output.name}")
    return 0 if all(result["verdict"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
