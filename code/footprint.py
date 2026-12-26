"""Nominal weight footprint (Table 1): parameters x bits / 8. Excludes KV cache and overhead."""
PARAMS = 671e9

for name, bits in [("FP8", 8), ("Q8", 8), ("Q6", 6), ("Q4", 4), ("Q3", 3), ("Q2", 2)]:
    print(f"{name:4s} {PARAMS * bits / 8 / 1e9:7.1f} GB")
