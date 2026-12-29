"""sum_check.py FILE: adds up the CHECK lines by kind of guess."""
import collections
import sys

sums, order = collections.defaultdict(lambda: [0, 0, 0, 0, 0.0]), []
for line in open(sys.argv[1], errors="replace"):
    if line.startswith("CHECK "):
        _, name, same, steps, written, spent = line.split()
        if name not in order:
            order.append(name)
        s = sums[name]
        s[0] += 1
        s[1] += same == "same"
        s[2] += int(steps)
        s[3] += int(written)
        s[4] += float(spent)
if not order:
    sys.exit("no CHECK lines")
first = sums[order[0]]
print(f"{'guess':10} {'same':>11} {'steps':>7} {'tokens':>7} {'seconds':>8} {'of first':>8} {'ms/step':>8} {'ms/token':>8}")
for name in order:
    n, same, steps, written, spent = sums[name]
    print(f"{name:10} {same:5}/{n:<5} {steps:7} {written:7} {spent:8.3f} {spent / first[4]:8.3f} {1e3 * spent / steps:8.3f} {1e3 * spent / written:8.3f}")
sys.exit(any(s[0] != s[1] for s in sums.values()))
