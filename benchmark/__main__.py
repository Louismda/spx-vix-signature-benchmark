"""Export numerical tables for the results page on the analysis branch."""
from .experiment import run, LABELS
from .payoffs import CONTRACTS
from .simulation import GENERATORS

for mode in ("quick", "research"):
    data = run(mode, "selected", mode)
    keys = ["generator", "product", "level"]
    models = ["Monte Carlo", "Monte Carlo on grid", *LABELS.values()]
    prices = data["prices"].pivot(index=keys, columns="model", values="price")[models]
    precision = data["precision"].set_index(keys).drop(columns=["raw_price", "control_beta"])
    bounds = data["bounds"].set_index(keys)
    table = prices.join(precision).join(bounds).reset_index()
    for line in table.to_csv(index=False, float_format="%.8f").splitlines():
        print("HYBRID_" + mode + "|" + line, flush=True)
