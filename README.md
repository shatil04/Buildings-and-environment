# Equity currencies for residential cooling allocation during heat waves

Code and derived data for the manuscript "Equity metrics for allocating scarce
residential cooling during heat waves: evidence from three US cities"
(Building and Environment, revision of BAE-D-26-10238).

## Requirements

Python 3.11 or later with

    numpy  pandas  scipy  matplotlib  numba  pythermalcomfort==4.4.2  jos3==0.5.0

## Input data (public, not redistributed here)

1. ResStock housing characteristics (NREL), commit
   33433157aa52d1a97f35b9640bdf7a2c46f5d908:

       git clone https://github.com/NREL/resstock data/resstock
       git -C data/resstock checkout 33433157aa52d1a97f35b9640bdf7a2c46f5d908

   The sampler reads `data/resstock/project_national/housing_characteristics`
   (override with the environment variable `RESSTOCK_HC`).
2. RECS 2020 public-use microdata, version 7 (US EIA), saved as
   `data/recs2020_public_v7.csv`.
3. Weather: hourly ASOS observations (Iowa Environmental Mesonet) and NASA
   POWER global horizontal irradiance for the four 2023 episodes are included in
   `data/wx_observed_2023.py`.

## Pipeline

Main analysis

    python src/forcing.py              # 96-h forcing per episode   -> work/forcing_*.npz
    python src/build_stock.py --n 300  # stocks + linked occupants -> work/stock_*.npz
    python src/baseline_core.py        # usual core temperature    -> work/core_base_*.npy
    ./run_all.sh                       # coupled simulations       -> work/curves_*.npz
    python src/bootstrap2.py --runs HOU-A HOU-B PHX CHI HOU-A-UQ HOU-A-FAN PHX-FAN --nboot 1000
    python src/analyse.py  --runs HOU-A HOU-B PHX CHI HOU-A-UQ HOU-A-FAN PHX-FAN
    python src/recs_evidence.py        # survey evidence, replicate weights
    python src/fig_episodes.py; python src/fig_results.py; python src/make_tables.py

Analyses added in revision

    python src/relink.py               # redrawn linkage and household-member occupant sets
    ./run_revision.sh                  # sensitivity, benchmark and convergence runs (simulate2.py)
    python src/sens_summary.py         # allocation results for every sensitivity run
    python src/make_supp.py            # Supplementary Tables S8-S15
    python src/make_numbers2.py        # numbers quoted in the revised text

`src/simulate2.py` extends the coupled simulation with a five-node
ISO 13790/52016-1 type building model (`--model 5r1c`), alternative indoor
humidity treatments (`--rh nocap|latent`), clothing and activity (`--clo`,
`--met`), redrawn body characteristics (`--body`), alternative occupant sets
(`--stockfile`) and the number of cooling levels (`--levels`). With its
defaults it reproduces `src/simulate.py` exactly. It also computes each
occupant's usual core temperature under the same assumptions.

`src/analyse2.py` holds the allocation solver (dynamic programming on the
discretised problem, costs rounded up to the grid, service floor 1e-4) and the
checks of the allocation formulation: service floor, M4 normaliser, grid,
spin-up energy, electricity costs and peaks, the safety-constrained rule and
imperfect knowledge.

## Thermoregulation set-point correction

pythermalcomfort 4.4.2 returns an implausible core set point for some
low-metabolic-rate occupants (Supplementary Appendix C). `make_person` in
`src/simulate2.py` (and `occupant` in `src/simulate.py`) substitutes the set
points of the reference implementation (jos3 0.5.0) when the mean core set point
is non-finite or below 35.5 C, and resets the body temperatures.

## Runs

| Run           | Stock   | Episode           | Variant                                   |
|---------------|---------|-------------------|-------------------------------------------|
| HOU-A         | Houston | 20-22 Aug 2023    | base                                      |
| HOU-B         | Houston | 25-27 Aug 2023    | base                                      |
| PHX           | Phoenix | 18-20 Jul 2023    | base                                      |
| CHI           | Chicago | 22-24 Aug 2023    | base                                      |
| HOU-A-UQ      | Houston | 20-22 Aug 2023    | building-parameter perturbation           |
| *-FAN         |         |                   | electric fan above 26 C                   |
| *-5R1C        |         |                   | five-node building model, radiant temp.   |
| *-NOCAP       |         |                   | no indoor humidity limit                  |
| *-LATENT      |         |                   | hourly moisture balance, latent loads     |
| *-HH          |         |                   | most susceptible adult household member   |
| *-LINK1       |         |                   | RECS linkage redrawn                      |
| *-STOCK2      |         |                   | second independent stock and linkage      |
| *-BODY1       |         |                   | body characteristics redrawn              |
| HOU-A-CLO50   |         |                   | clothing 0.5 clo                          |
| HOU-A-MET13   |         |                   | activity 1.3 met                          |
| HOU-A-L17     |         |                   | 17 cooling levels                         |

## Derived data included

`work/` holds the sampled stocks with linked occupants, the forcing series, the
usual core temperatures and the simulated response curves of every run; `out/`
holds the analysis outputs. Together they reproduce every table and figure
without re-running the simulations.

## Rebuilding the manuscript

`manuscript_source/finalize.sh` (in the manuscript source package) regenerates
the numbers, tables and figures from `out/` and `work/`, then compiles the clean
manuscript, the tracked-changes version, the Supplementary Material, the
response letter and the cover letter. `manuscript_source/wordcount.py` counts
the words of the manuscript excluding references, tables and figures.

