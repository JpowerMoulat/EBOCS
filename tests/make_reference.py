"""Writes fixtures/sim_reference.json from the original simulation code, which the regression
test compares the package against. Run: python tests/make_reference.py <path to the sim folder>"""
import importlib.util, json, os, sys

CASES = []
for seed in range(1, 11):
    for prior in ("P4", "P4_REV"):
        for variant in ("final", "original", "cache_only", "static"):
            CASES.append(dict(kind="toy4", n=100, seed=seed, prior=prior, variant=variant))
for seed in range(1, 5):
    for prior in ("P4", "P4_REV"):
        CASES.append(dict(kind="toy4", n=400, seed=seed, prior=prior, variant="final"))
for seed in range(1, 4):
    for prior in ("G8", "G8_REV"):
        CASES.append(dict(kind="chain8", n=100, seed=seed, prior=prior, variant="final"))
    CASES.append(dict(kind="chain8", n=100, seed=seed, prior="G8", variant="original"))
CASES.append(dict(kind="chain8", n=400, seed=1, prior="G8", variant="final"))
CASES.append(dict(kind="chain8", n=400, seed=2, prior="G8_REV", variant="final"))

SIM_SWITCHES = {
    "final": dict(),
    "original": dict(cache=False, bounds=False, dynamic=False),
    "cache_only": dict(cache=True, bounds=False, dynamic=False),
    "static": dict(dynamic=False),
}
PRIORS = {
    "P4": {"C": 45, "B": 30, "A": 15, "D": 10},
    "P4_REV": {"D": 45, "A": 30, "B": 15, "C": 10},
    "G8": {"Solve": 30, "Plan": 20, "Critique": 12, "Verify": 12, "Parse": 8, "Extract": 6, "Explain": 6, "Format": 6},
}
PRIORS["G8_REV"] = dict(zip(PRIORS["G8"], reversed(list(PRIORS["G8"].values()))))

if __name__ == "__main__":
    sim = os.path.abspath(sys.argv[1])
    sys.path.insert(0, sim)
    spec = importlib.util.spec_from_file_location("simalg", os.path.join(sim, "ebocs.py"))
    simalg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simalg)
    from toy import Toy
    from chain import Chain, SPECS8
    out = []
    for c in CASES:
        toy = Toy(c["seed"], c["n"]) if c["kind"] == "toy4" else Chain(SPECS8, c["seed"], c["n"])
        r = simalg.ebocs(toy, PRIORS[c["prior"]], seed=c["seed"], **SIM_SWITCHES[c["variant"]])
        out.append(dict(case=c,
                        staircase=[[list(cfg), cost, acc] for cfg, cost, acc in r["staircase"]],
                        tests=[[t["agent"], t["to"], t["n"], t["fixed"], t["broken"], t["decision"], t["calls"]]
                               for t in r["tests"]],
                        calls=r["calls"], price=r["price"], llm_calls=r["llm_calls"]))
        print(c, r["calls"], len(r["tests"]), flush=True)
    path = os.path.join(os.path.dirname(__file__), "fixtures", "sim_reference.json")
    with open(path, "w") as f:
        json.dump(out, f)
