import argparse
import json
import math
from collections import Counter, namedtuple
from pathlib import Path

import galois
import numpy as np


PARAMETER_LIMIT = 127
TARGETS = (
    (2, 5), (2, 10), (2, 18), (2, 50), (2, 124),
    (3, 5), (3, 10), (3, 18), (3, 50), (3, 124),
    (4, 9),
)
FAMILIES = ("Cyclic RDS", "Ruzsa--Spence", "Singer", "Paley")
CYCLIC_RDS, RUZSA, SINGER, PALEY = range(4)
Candidate = namedtuple("Candidate", "family nominal_h modulus parameters")

KNOWN_G = {
    (2, 5): 6,
    (2, 10): 29,
    (2, 18): 111,
    (3, 5): 5,
    (3, 10): 20,
    (3, 18): 73,
    (4, 9): 13,
}

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "explicit_selected_data.json"
RESULTS_PATH = HERE / "explicit_selected_results.json"


def primes_up_to(limit):
    return [
        p for p in range(2, limit + 1)
        if all(p % d for d in range(2, math.isqrt(p) + 1))
    ]


def prime_powers_up_to(limit):
    values = set()
    for p in primes_up_to(limit):
        q = p
        while q <= limit:
            values.add(q)
            q *= p
    return sorted(values)


def candidate_parents():
    for q in prime_powers_up_to(PARAMETER_LIMIT):
        degree = 2
        while q ** (degree - 2) <= 4:
            base = q ** (degree - 2)
            original_modulus = q ** degree - 1
            for eta in range(1, 4 // base + 1):
                if original_modulus % eta == 0:
                    yield Candidate(
                        CYCLIC_RDS,
                        eta * base,
                        original_modulus // eta,
                        (q, degree, eta),
                    )
            degree += 1

        singer_modulus = q * q + q + 1
        for tau in range(1, 5):
            if singer_modulus % tau == 0:
                yield Candidate(
                    SINGER, tau, singer_modulus // tau, (q, tau)
                )

    for p in primes_up_to(PARAMETER_LIMIT):
        if p == 2:
            continue
        ruzsa_modulus = p * (p - 1)
        for tau in range(1, 5):
            if ruzsa_modulus % tau == 0:
                yield Candidate(
                    RUZSA, tau, ruzsa_modulus // tau, (p, tau)
                )
        if p >= 5:
            yield Candidate(PALEY, (p - 1) // 4, p, (p,))


def trace_exponents(q, degree, trace_value, period):
    field = galois.GF(q ** degree)
    exponents = np.arange(period)
    powers = field.primitive_element ** exponents
    traces = powers.copy()
    for i in range(1, degree):
        traces += powers ** (q ** i)
    return tuple(int(j) for j in exponents[traces == trace_value])


def ruzsa_marks(p):
    primitive_root = next(
        a for a in range(2, p)
        if len({pow(a, t, p) for t in range(1, p)}) == p - 1
    )
    return tuple(
        (t + (p - 1) * (t - pow(primitive_root, t, p))) % (p * (p - 1))
        for t in range(1, p)
    )


def construct_marks(candidate):
    q = candidate.parameters[0]
    if candidate.family == CYCLIC_RDS:
        degree = candidate.parameters[1]
        original = trace_exponents(q, degree, 1, q ** degree - 1)
    elif candidate.family == RUZSA:
        original = ruzsa_marks(q)
    elif candidate.family == SINGER:
        original = trace_exponents(q, 3, 0, q * q + q + 1)
    else:
        original = (x * x % q for x in range(1, q))
    return sorted({a % candidate.modulus for a in original})


def modular_multiplicity(marks, modulus):
    counts = Counter(
        (b - a) % modulus for a in marks for b in marks if a != b
    )
    return max(counts.values(), default=0)


def unit_representatives(modulus):
    return [
        u for u in range(1, modulus // 2 + 1)
        if math.gcd(u, modulus) == 1
    ]


def optimize_parent(marks, modulus, n):
    multipliers = np.asarray(unit_representatives(modulus), dtype=np.int64)
    rows = np.sort(
        multipliers[:, None] * np.asarray(marks)[None, :] % modulus,
        axis=1,
    )
    doubled = np.concatenate((rows, rows + modulus), axis=1)
    k = len(marks)
    spans = doubled[:, n - 1:n - 1 + k] - doubled[:, :k]
    row, start = np.unravel_index(int(np.argmin(spans)), spans.shape)
    return [int(spans[row, start]), int(multipliers[row]), int(start)]


def nominal_cap(g):
    return 4 if g == 4 else 3


def build_records():
    records = []
    candidates = list(candidate_parents())
    for index, candidate in enumerate(candidates, 1):
        marks = construct_marks(candidate)
        actual_h = modular_multiplicity(marks, candidate.modulus)
        best = {}
        for g, n in TARGETS:
            if (
                candidate.nominal_h <= nominal_cap(g)
                and actual_h <= g
                and len(marks) >= n
            ):
                best[str(n)] = optimize_parent(marks, candidate.modulus, n)
        records.append({
            "family": candidate.family,
            "parameters": list(candidate.parameters),
            "M": candidate.modulus,
            "nominal_h": candidate.nominal_h,
            "h": actual_h,
            "marks": marks,
            "best": best,
        })
        if index % 25 == 0 or index == len(candidates):
            print(f"Constructed {index} of {len(candidates)} parents", flush=True)
    DATA_PATH.write_text(json.dumps(records), encoding="utf-8")
    return records


def load_records(recalculate=False):
    if DATA_PATH.exists() and not recalculate:
        return json.loads(DATA_PATH.read_text(encoding="utf-8"))
    return build_records()


def eligible(record, g, n):
    return (
        record["nominal_h"] <= nominal_cap(g)
        and record["h"] <= g
        and len(record["marks"]) >= n
        and str(n) in record["best"]
    )


def selection_key(record, n):
    return (
        record["best"][str(n)][0],
        record["M"],
        record["h"],
        record["parameters"],
    )


def select_parent(records, family, g, n):
    options = [
        record for record in records
        if record["family"] == family and eligible(record, g, n)
    ]
    return min(options, key=lambda record: selection_key(record, n), default=None)


def ordinary_ruler(record, n):
    diameter, multiplier, start = record["best"][str(n)]
    row = sorted(multiplier * a % record["M"] for a in record["marks"])
    doubled = row + [a + record["M"] for a in row]
    block = doubled[start:start + n]
    ruler = [a - block[0] for a in block]
    assert len(ruler) == len(set(ruler)) == n
    assert ruler[-1] == diameter
    return row, block, ruler


def positive_multiplicity(ruler):
    counts = Counter(
        b - a for i, a in enumerate(ruler) for b in ruler[i + 1:]
    )
    return max(counts.values(), default=0)


def martos_alignment(rds_parent):
    martos_parent = {1, 12, 22, 29, 31, 34, 35}
    martos_fold_2 = sorted({a % 24 for a in martos_parent})
    martos_fold_3 = sorted({a % 16 for a in martos_parent})
    ours = set(rds_parent["marks"])
    equivalences = []
    for u in unit_representatives(16) + [u for u in range(9, 16, 2)]:
        if math.gcd(u, 16) != 1:
            continue
        for t in range(16):
            if {(u * a + t) % 16 for a in ours} == set(martos_fold_3):
                equivalences.append((u, t))
    return martos_fold_2, martos_fold_3, sorted(set(equivalences))


def make_output(records):
    chosen = {}
    rows = []

    for g, n in TARGETS:
        cells = []
        for family in range(4):
            parent = select_parent(records, family, g, n)
            chosen[family, g, n] = parent
            if parent is None:
                cells.append("--")
                continue
            diameter, multiplier, start = parent["best"][str(n)]
            row, block, ruler = ordinary_ruler(parent, n)
            assert positive_multiplicity(ruler) <= g
            cells.append(diameter)
        rows.append({
            "g": g,
            "n": n,
            "G(g,n)": KNOWN_G.get((g, n)),
            "diameters": dict(zip(FAMILIES, cells)),
        })

    winners = {}
    for family in range(4):
        parent = chosen[family, 3, 5]
        diameter, multiplier, start = parent["best"]["5"]
        _, block, ruler = ordinary_ruler(parent, 5)
        winners[FAMILIES[family]] = {
            "parameters": parent["parameters"],
            "M": parent["M"],
            "actual_h": parent["h"],
            "modular_marks": parent["marks"],
            "multiplier": multiplier,
            "cyclic_start": start,
            "unwrapped_block": block,
            "ordinary_ruler": ruler,
            "diameter": diameter,
        }

    rds = chosen[CYCLIC_RDS, 3, 5]
    fold_2, fold_3, equivalences = martos_alignment(rds)
    results = {
        "parameter_limit": PARAMETER_LIMIT,
        "comparison": rows,
        "winners_at_g_3_n_5": winners,
        "martos_alignment": {
            "fold_by_2": fold_2,
            "fold_by_3": fold_3,
            "cyclic_rds_marks": rds["marks"],
            "affine_equivalences": equivalences,
        },
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Wrote {RESULTS_PATH.name}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recalculate",
        action="store_true",
        help="recompute the modular constructions",
    )
    args = parser.parse_args()
    make_output(load_records(recalculate=args.recalculate))


if __name__ == "__main__":
    main()
