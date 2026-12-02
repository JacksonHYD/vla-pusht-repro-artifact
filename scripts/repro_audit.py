"""Audit training conventions, rollout determinism, and paired success rates."""

import argparse
import json
import math
import random
import struct
import sys


HIGH_IMPACT = set("""
    crop_shape crop_is_random use_group_norm pretrained_backbone_weights
    normalization_mapping use_separate_rgb_encoder_per_camera n_action_steps
    horizon batch_size steps seed
""".split())
METRICS = ("successes", "max_rewards", "done_steps")
MISSING = object()
Z = 1.959963984540054


def load(path):
    with open(path, encoding="utf-8-sig") as stream:
        obj = json.load(stream, parse_constant=reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object in " + path)
    return obj


def reject_constant(value):
    raise ValueError("invalid JSON number " + value)


def literal(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True)


def field_path(path, key):
    if key.isidentifier():
        return path + "." + key if path else key
    return path + "[" + literal(key) + "]"


def config_diffs(a, b, path="", high=False):
    # Descend through added/deleted objects too, so nested conventions are visible.
    if (isinstance(a, list) or a is MISSING) and (isinstance(b, list) or b is MISSING):
        left = [] if a is MISSING else a
        right = [] if b is MISSING else b
        if any(isinstance(item, (dict, list)) for items in (left, right) for item in items):
            for i in range(max(len(left), len(right))):
                yield from config_diffs(left[i] if i < len(left) else MISSING,
                                        right[i] if i < len(right) else MISSING,
                                        "%s[%d]" % (path, i), high)
            return
    if isinstance(a, dict) or isinstance(b, dict):
        if (isinstance(a, dict) or a is MISSING) and (isinstance(b, dict) or b is MISSING):
            left = {} if a is MISSING else a
            right = {} if b is MISSING else b
            keys = sorted(left.keys() | right.keys())
            if keys:
                for key in keys:
                    yield from config_diffs(left.get(key, MISSING), right.get(key, MISSING),
                                            field_path(path, key), high or key in HIGH_IMPACT)
                return
    if a is not MISSING and b is not MISSING and literal(a) == literal(b):
        return
    row = {"path": path, "high_impact": high}
    if a is not MISSING:
        row["A"] = a
    if b is not MISSING:
        row["B"] = b
    yield row


def tasks(doc):
    rows = doc.get("per_task")
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty per_task array")
    result = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("metrics"), dict):
            raise ValueError("expected metrics object at per_task[%d]" % i)
        key = (row.get("task_group"), row.get("task_id", i))
        if key[0] is not None and not isinstance(key[0], str):
            raise ValueError("invalid task_group")
        if type(key[1]) not in (int, str) or key in result:
            raise ValueError("invalid or duplicate task ID %r" % (key,))
        result[key] = row["metrics"]
    return result


def series(metrics, name, key):
    values = metrics.get(name)
    if not isinstance(values, list):
        raise ValueError("%r requires a %s array" % (key, name))
    for i, value in enumerate(values):
        if name == "successes":
            valid = type(value) in (int, bool) and value in (0, 1)
        elif name == "done_steps":
            valid = type(value) is int and value >= 0
        else:
            valid = type(value) in (float, int) and math.isfinite(value)
        if not valid:
            raise ValueError("invalid %r %s[%d]" % (key, name, i))
    return values


def identical(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return struct.pack("!d", a) == struct.pack("!d", b)
    return a == b


def check_det(a, b):
    left, right = tasks(a), tasks(b)
    checked = 0

    def mismatch(path, x, y):
        return {"identical": False, "path": path, "A": x, "B": y}

    for i, (ka, kb) in enumerate(zip(left, right)):
        path = "per_task[%d]" % i
        if ka != kb:
            return mismatch(path + ".task", ka, kb)
        n = None
        for name in METRICS:
            x, y = series(left[ka], name, ka), series(right[kb], name, kb)
            field = path + ".metrics." + name
            for j, (v, w) in enumerate(zip(x, y)):
                if not identical(v, w):
                    return mismatch("%s[%d]" % (field, j), v, w)
            if len(x) != len(y):
                return mismatch(field + ".length", len(x), len(y))
            if not x or (n is not None and n != len(x)):
                raise ValueError("empty or inconsistent episode arrays at " + field)
            n = len(x)
        checked += n
    if len(left) != len(right):
        return mismatch("per_task.length", len(left), len(right))
    return {"identical": True, "tasks": len(left), "episodes": checked}


def wilson(count, n):
    p = count / n
    scale = 1 + Z**2 / n
    center = (p + Z**2 / (2 * n)) / scale
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / scale
    return [0.0 if count == 0 else center - half, 1.0 if count == n else center + half]


def mcnemar(a_only, b_only):
    n = a_only + b_only
    if a_only == b_only:
        return 1.0
    term = total = 1
    for k in range(1, min(a_only, b_only) + 1):
        term = term * (n - k + 1) // k
        total += term
    return min(1.0, (2 * total) / (1 << n))


def compare(a, b):
    left, right = ({k: series(v, "successes", k) for k, v in tasks(doc).items()}
                   for doc in (a, b))
    deltas = []
    count_a = count_b = 0
    for key, arm_a in left.items():
        for x, y in zip(arm_a, right.get(key, [])):
            count_a += x
            count_b += y
            deltas.append(y - x)
    n = len(deltas)
    if not n:
        raise ValueError("no shared episodes")
    a_only, b_only = deltas.count(-1), deltas.count(1)
    delta = (b_only - a_only) / n
    normal = None
    if n > 1:
        se = math.sqrt(sum((d - delta)**2 for d in deltas) / (n * (n - 1)))
        normal = [max(-1, delta - Z * se), min(1, delta + Z * se)]
    rng = random.Random(0)
    # Percentile interval from 2,000 resamples of whole episode pairs.
    samples = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(2000))
    bootstrap = [samples[math.ceil(q * len(samples)) - 1] for q in (0.025, 0.975)]

    def arm(count, rows):
        p = count / n
        return {"successes": count, "rate": p, "wilson95": wilson(count, n),
                "binomial_sd": math.sqrt(p * (1 - p) / n),
                "unpaired": sum(map(len, rows.values())) - n}

    return {"pairs": n, "pairing": "task and episode index (assumes same initial-state order)",
            "A": arm(count_a, left), "B": arm(count_b, right),
            "A_only": a_only, "B_only": b_only, "mcnemar_p": mcnemar(a_only, b_only),
            "difference_B_minus_A": delta, "paired_normal95": normal,
            "paired_bootstrap95": bootstrap}


def table(rows):
    widths = [max(map(len, col)) for col in zip(*rows)]
    for row in rows:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())


def interval(bounds, signed=False):
    if bounds is None:
        return "undefined (n=1)"
    fmt = "{:+.2f}" if signed else "{:.2f}"
    return "[" + ", ".join(fmt.format(x * 100) for x in bounds) + "]"


def display(command, result):
    if command == "diff-config":
        rows = [["Field", "Impact", "A", "B"]]
        for d in result["diffs"]:
            rows.append([d["path"], "HIGH" if d["high_impact"] else "-"] +
                        [literal(d[k]) if k in d else "<missing>" for k in ("A", "B")])
        table(rows)
        print("%d differing fields" % len(result["diffs"]))
    elif command == "check-det":
        if result["identical"]:
            table([["Result", "Tasks", "Episodes"],
                   ["Identical", str(result["tasks"]), str(result["episodes"])]])
        else:
            table([["First mismatch", "A", "B"],
                   [result["path"], literal(result["A"]), literal(result["B"])]])
    else:
        n = result["pairs"]
        print("Paired by " + result["pairing"])
        rows = [["Arm", "Success", "Rate", "Wilson 95% (%)", "Binomial SD (pp)", "Unpaired"]]
        for name in ("A", "B"):
            arm = result[name]
            rows.append([name, "%d/%d" % (arm["successes"], n), "{:.2%}".format(arm["rate"]),
                         interval(arm["wilson95"]), "%.2f" % (100 * arm["binomial_sd"]),
                         str(arm["unpaired"])])
        table(rows)
        print("A_only={A_only}  B_only={B_only}  exact McNemar p={mcnemar_p:.6g}".format(**result))
        print("B - A: %+.2f pp  paired normal 95%% %s pp  bootstrap 95%% %s pp" %
              (100 * result["difference_B_minus_A"], interval(result["paired_normal95"], True),
               interval(result["paired_bootstrap95"], True)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("diff-config", "compare training conventions"),
                            ("check-det", "check repeated rollout metrics"),
                            ("compare", "compare paired episode successes")):
        sub = subs.add_parser(name, help=help_text)
        sub.add_argument("a", metavar="A.json")
        sub.add_argument("b", metavar="B.json")
        sub.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    try:
        a, b = load(args.a), load(args.b)
        if args.command == "diff-config":
            result = {"diffs": list(config_diffs(a, b))}
        elif args.command == "check-det":
            result = check_det(a, b)
        else:
            result = compare(a, b)
    except (OSError, ValueError, OverflowError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print("error:", exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        display(args.command, result)
    return int(result.get("identical") is False)


if __name__ == "__main__":
    sys.exit(main())
