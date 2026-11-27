"""Run Ebocs on a toy pipeline from the simulation and compare it with the original design
and with exhaustive search.

    python examples/run_toy.py                       # 4 agents, 100 queries, instance 17 (the doc's worked example)
    python examples/run_toy.py --pipeline chain8 --queries 400 --seed 2 --estimate reversed --verbose"""
import argparse

from ebocs import Settings, search
from ebocs import toy
from ebocs.evaluation import exhaustive, frontier, gap

ap = argparse.ArgumentParser()
ap.add_argument("--pipeline", choices=["toy4", "chain8"], default="toy4")
ap.add_argument("--queries", type=int, default=100)
ap.add_argument("--seed", type=int, default=17)
ap.add_argument("--estimate", choices=["good", "reversed"], default="good", help="the first load estimate")
ap.add_argument("--verbose", action="store_true", help="print every test")
args = ap.parse_args()

t = toy.toy4(args.seed, args.queries) if args.pipeline == "toy4" else toy.chain8(args.seed, args.queries)
prior = {("toy4", "good"): toy.P4, ("toy4", "reversed"): toy.P4_REV,
         ("chain8", "good"): toy.G8, ("chain8", "reversed"): toy.G8_REV}[args.pipeline, args.estimate]
budgets = toy.B4 if args.pipeline == "toy4" else toy.B8
log = print if args.verbose else None

print("== Ebocs (reworked) ==")
r = search(t.pipeline, t.queries, toy.SimulatedBlameEstimator(prior, t.culprit, seed=args.seed),
           Settings(order_seed=1000 + args.seed), log=log)
print(r.summary())

print("\n== Original design (no cache, no bounds, one estimate) ==")
o = search(t.pipeline, t.queries,
           toy.SimulatedBlameEstimator(prior, t.culprit, seed=args.seed, read_start_traces=False),
           Settings.original(order_seed=1000 + args.seed))
print(o.summary())

table, ex = exhaustive(t.pipeline, t.queries)
front = frontier(table)
print(f"\n== Exhaustive search with the same cache: {ex.calls} agent calls, price {ex.price:g} ==")
print("True frontier: " + "; ".join(f"{''.join(c)} {table[c][0]:g} {100 * table[c][1]:.0f}%" for c in front))
print(f"Gap to the true frontier, averaged over budgets {budgets}:")
print(f"  reworked {100 * gap(r, table, budgets):.1f} points with {r.calls} calls; "
      f"original {100 * gap(o, table, budgets):.1f} points with {o.calls} calls")
