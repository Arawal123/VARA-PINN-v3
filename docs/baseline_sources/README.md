# Authoritative source inventory

Retrieved/inspected 2026-10-10. `SOURCE_HASHES.json` records inspected file bytes;
downloaded source files are local inspection caches, not dependencies. Commit
metadata files pin the upstream revision. The RoPINN MIT license is retained for
the isolated port; other downloaded sources are not vendored into the package.

| Method | Pinned revision / source files |
|---|---|
| RoPINN | `thuml/RoPINN@cc4d70826473e0a5cea88a81f8baac09f8c41a02`; `1d_reaction_region_optimization.py`, `LICENSE` |
| RAD | `lu-group/pinn-sampling@c20433036c3eaec21758384e1710e15024745d95`; `src/allen_cahn/RAD.py` |
| ReLoBRaLo | `rbischof/relative_balancing@b3c76d2bed7c6bebb2e2628575008a04858472cf`; `src/update_rules.py`, `src/train.py` |
| SA-PINN | `levimcclenny/SA-PINNs@30b5927b3b9f414f99d406c05299f129894f4f6d`; `Allen-Cahn/AC.py` |
| LSFD-PINN | `XiaoY-1012/LSFD-PINN@2041117bf02df0e98ce8310c4fb868771f42cacd`; `LSFD-PINN_Cavity.ipynb` (read only, not executed) |
| PaRS | DOI `10.1021/acs.iecr.6c00048`; ACS abstract accessible, main full text unavailable. Possible preprint `https://openreview.net/pdf?id=j1J253hU2k` also restricted; identity with final ACS equations not established |

PaRS supporting-information descriptions concern loss/weight evolution and CSTR
parameters; these do not establish the exact main algorithm. The unrecovered
items are enumerated in `pars.BLOCKER`. Do not infer equations from the abstract.

Links: [RoPINN](https://github.com/thuml/RoPINN),
[sampling](https://github.com/lu-group/pinn-sampling),
[ReLoBRaLo](https://github.com/rbischof/relative_balancing),
[SA-PINNs](https://github.com/levimcclenny/SA-PINNs),
[LSFD](https://github.com/XiaoY-1012/LSFD-PINN),
[PaRS publisher](https://pubs.acs.org/doi/10.1021/acs.iecr.6c00048).
