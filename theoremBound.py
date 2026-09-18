import math
import statistics
from collections import Counter, defaultdict, namedtuple


MAX_G = 500
MAX_B = 500
MAX_N = MAX_G + MAX_B
INF = 10**18

METHODS = (
    "Cyclic RDS",
    "Ruzsa--Spence",
    "Singer",
    "Paley quadratic residues",
)

CYCLIC_RDS, RUZSA, SINGER, PALEY = range(4)
Candidate = namedtuple("Candidate", "method h marks modulus")


def primes_upto(limit):
    sieve = bytearray(b"\x01") * (limit + 1)
    if limit >= 0:
        sieve[0] = 0
    if limit >= 1:
        sieve[1] = 0
    for p in range(2, math.isqrt(limit) + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = b"\x00" * (
                (limit - p * p) // p + 1
            )
    return [p for p in range(2, limit + 1) if sieve[p]]


def prime_powers_upto(limit):
    powers = set()
    for p in primes_upto(limit):
        q = p
        while q <= limit:
            powers.add(q)
            q *= p
    return sorted(powers)


def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    for d in range(3, math.isqrt(n) + 1, 2):
        if n % d == 0:
            return False
    return True


def next_prime_at_least(n):
    if n <= 2:
        return 2
    p = n if n % 2 else n + 1
    while not is_prime(p):
        p += 2
    return p


def divisors(n, maximum):
    result = []
    for d in range(1, math.isqrt(n) + 1):
        if n % d == 0:
            if d <= maximum:
                result.append(d)
            other = n // d
            if other != d and other <= maximum:
                result.append(other)
    return sorted(result)


def ceil_div(a, b):
    return (a + b - 1) // b


def extracted_bound(modulus, h, n):
    a, r = divmod(n, h)
    correction = h * a * (a - 1) // 2 + r * a
    return modulus - ceil_div(modulus + correction, n)


def ruzsa_baseline():
    """A valid bound, independent of the target multiplicity g, for every n."""
    baseline = [INF] * (MAX_N + 1)
    for n in range(3, MAX_N + 1):
        p = next_prime_at_least(n + 1)
        baseline[n] = extracted_bound(p * (p - 1), 1, n)
    return baseline


def modulus_can_matter(modulus, baseline):
    """Whether this modulus could match or improve the fixed baseline."""
    for h in range(1, MAX_G + 1):
        for n in range(h + 2, MAX_N + 1):
            if extracted_bound(modulus, h, n) <= baseline[n]:
                return True
    return False


def modulus_cutoff(baseline):
    """First modulus that is strictly worse than the baseline everywhere."""
    upper = 1
    while modulus_can_matter(upper, baseline):
        upper *= 2

    lower = 1
    while lower < upper:
        middle = (lower + upper) // 2
        if modulus_can_matter(middle, baseline):
            lower = middle + 1
        else:
            upper = middle
    return lower


def keep_candidate(candidates, method, h, marks, modulus, cutoff):
    if 1 <= h <= MAX_G and marks >= h + 2 and modulus < cutoff:
        candidates.append(Candidate(method, h, marks, modulus))


def enumerate_candidates(cutoff):
    """Enumerate all usable parameter choices from the four theorems."""
    parameter_limit = math.isqrt(cutoff * MAX_G) + 2
    primes = primes_upto(parameter_limit)
    prime_powers = prime_powers_upto(parameter_limit)
    candidates = []

    for q in prime_powers:
        if ceil_div(q * q - 1, MAX_G) >= cutoff:
            break
        d = 2
        while q ** (d - 2) <= MAX_G:
            base = q ** (d - 2)
            eta_max = MAX_G // base
            original_modulus = q**d - 1
            if ceil_div(original_modulus, eta_max) >= cutoff:
                break

            for eta in divisors(original_modulus, eta_max):
                h = eta * base
                rho = math.gcd(eta, q - 1)
                deletion = base * (eta - rho) // 2
                marks = q ** (d - 1) - deletion
                modulus = original_modulus // eta
                keep_candidate(
                    candidates, CYCLIC_RDS, h, marks, modulus, cutoff
                )
            d += 1

    for p in primes:
        if p == 2:
            continue
        original_modulus = p * (p - 1)
        if ceil_div(original_modulus, MAX_G) >= cutoff:
            break

        for tau in divisors(original_modulus, MAX_G):
            marks = p - 1 - (tau - 1) // 2
            keep_candidate(
                candidates, RUZSA, tau, marks,
                original_modulus // tau, cutoff
            )
        for tau in divisors(p - 1, MAX_G):
            keep_candidate(
                candidates, RUZSA, tau, p - 1,
                original_modulus // tau, cutoff
            )

    for q in prime_powers:
        original_modulus = q * q + q + 1
        if ceil_div(original_modulus, MAX_G) >= cutoff:
            break
        for tau in divisors(original_modulus, MAX_G):
            marks = q + 1 - (tau - 1) // 2
            keep_candidate(
                candidates, SINGER, tau, marks,
                original_modulus // tau, cutoff
            )

    for p in primes:
        if p < 5:
            continue
        h = (p - 1) // 4
        if h > MAX_G or p >= cutoff:
            break
        keep_candidate(candidates, PALEY, h, (p - 1) // 2, p, cutoff)

    return candidates


def compute_best_bounds(candidates):
    """Compute the best family bound at every (g,n) in the grid."""
    best = [
        [[INF] * (MAX_N + 1) for _ in range(MAX_G + 1)]
        for _ in METHODS
    ]

    for candidate in candidates:
        row = best[candidate.method][candidate.h]
        last_n = min(candidate.marks, MAX_N)
        for n in range(candidate.h + 2, last_n + 1):
            if candidate.modulus < row[n]:
                row[n] = candidate.modulus

    for method in range(len(METHODS)):
        for h in range(1, MAX_G + 1):
            row = best[method][h]
            for n in range(h + 2, MAX_N + 1):
                if row[n] < INF:
                    row[n] = extracted_bound(row[n], h, n)

    for method in range(len(METHODS)):
        for n in range(3, MAX_N + 1):
            smallest = INF
            for g in range(1, MAX_G + 1):
                smallest = min(smallest, best[method][g][n])
                best[method][g][n] = smallest

    return best


def analyze(best):
    strict_wins = Counter()
    ties = 0
    margins = defaultdict(list)
    relative_margins = defaultdict(list)
    within_one_percent = Counter()
    within_five_percent = Counter()
    total = MAX_G * (MAX_B - 1)

    for g in range(1, MAX_G + 1):
        for b in range(2, MAX_B + 1):
            n = g + b
            values = [best[method][g][n] for method in range(len(METHODS))]
            finite = [value for value in values if value < INF]
            if not finite:
                raise RuntimeError(f"No bound found for g={g}, n={n}")

            winner_value = min(finite)
            winners = [i for i, value in enumerate(values) if value == winner_value]

            for method, value in enumerate(values):
                if value < INF and 100 * value <= 101 * winner_value:
                    within_one_percent[method] += 1
                if value < INF and 20 * value <= 21 * winner_value:
                    within_five_percent[method] += 1

            if len(winners) == 1:
                winner = winners[0]
                strict_wins[winner] += 1
                second = sorted(set(finite))[1]
                margin = second - winner_value
                margins[winner].append(margin)
                relative_margins[winner].append(margin / second)
            else:
                ties += 1

    return {
        "total": total,
        "strict_wins": strict_wins,
        "ties": ties,
        "margins": margins,
        "relative_margins": relative_margins,
        "within_one_percent": within_one_percent,
        "within_five_percent": within_five_percent,
    }


def percent(value):
    return f"{100 * value:.2f}%"


def print_table(title, headers, rows):
    rows = [[str(value) for value in row] for row in rows]
    widths = [
        max(len(str(headers[i])), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def line(row):
        return "| " + " | ".join(
            str(row[i]).ljust(widths[i]) for i in range(len(row))
        ) + " |"

    print(f"\n{title}\n{border}")
    print(line(headers))
    print(border)
    for row in rows:
        print(line(row))
    print(border)


def main():
    baseline = ruzsa_baseline()
    cutoff = modulus_cutoff(baseline)
    candidates = enumerate_candidates(cutoff)
    best = compute_best_bounds(candidates)
    results = analyze(best)
    total = results["total"]

    win_rows = []
    for method, name in enumerate(METHODS):
        wins = results["strict_wins"][method]
        win_rows.append([name, f"{wins:,}", percent(wins / total)])
    win_rows.append(["Ties", f'{results["ties"]:,}', percent(results["ties"] / total)])

    comparison_rows = []
    for method, name in enumerate(METHODS):
        comparison_rows.append([
            name,
            f'{statistics.mean(results["margins"][method]):.2f}',
            percent(statistics.mean(results["relative_margins"][method])),
            percent(results["within_one_percent"][method] / total),
            percent(results["within_five_percent"][method] / total),
        ])
    print_table(
        "STRICT WIN PERCENTAGES",
        ["Construction", "Strict wins", "Share"],
        win_rows,
    )
    print_table(
        "COMPARATIVE PERFORMANCE",
        [
            "Construction", "Mean winning margin", "Mean relative margin",
            "Within 1% of best", "Within 5% of best",
        ],
        comparison_rows,
    )


if __name__ == "__main__":
    main()
