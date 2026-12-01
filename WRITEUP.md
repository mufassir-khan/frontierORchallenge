# FrontierOR Solver Writeup

This submission contains six optimization algorithms, each in its own problem folder with `solve.py` as the entry point and `model.py` as the implementation. The common approach is to find a feasible solution, improve its objective within the time budget, and validate the final decisions before returning them. The methods combine constructive heuristics, mathematical programming, and open-source routing solvers; they do not guarantee global optimality within 60 seconds.

## Dial a Ride Problem — cordeau2006

**Problem.** Transport every passenger from pickup to drop-off while minimizing total distance. Each pair must use the same vehicle, with pickup first, while respecting capacity, service windows, maximum ride time, and route duration.

**Algorithm.** A deadline-bounded insertion heuristic constructs an initial route plan. OR-Tools then improves it using pickup-and-delivery constraints and guided local search. Integer-scaled travel times make the routing model conservative. An independent scheduling check uses the original Euclidean distances to verify time windows, ride times, and capacity, including cases requiring delayed depot departure. Only solutions serving every request are accepted.

[Implementation](submission/cordeau2006/model.py)

## Orienteering Problem — fischetti1998

**Problem.** Select a subset of prize-bearing cities and visit them in one depot-to-depot tour within a travel budget. Maximize collected prize while visiting at least three distinct cities, including the depot.

**Algorithm.** Construct a feasible starting cycle with prize-aware insertion and 2-opt, then use adaptive destroy-and-repair while retaining the last 20 improving tours. The default `recombine` mode reserves up to the final 20 search seconds for two-worker CP-SAT. Its sparse graph combines elite-tour edges, every incumbent edge, and cheap alternatives; it chooses cities and reconnects the whole tour under the original travel budget. Only validated improvements replace the incumbent. Under the 60-second CLI limit, search ends around 55 seconds to leave time for output. OR-Tools and NumPy are required; no new package is needed. Prior `block-repair` and `segment-repair` modes remain available. Enable progress logs with `FRONTIER_PROGRESS=1`.

[Implementation](submission/fischetti1998/model.py)

## Integer Multicommodity Flow — barnhart2000

**Problem.** Route each commodity along one directed path without splitting its demand or exceeding shared arc capacities. Commodities may instead be rejected. Minimize routing and rejection costs; rejection contributes demand multiplied by its artificial-arc cost.

**Algorithm.** Small instances use an arc-based binary optimization model. Larger instances start with capacity-aware greedy paths, then use linear-programming capacity prices to generate alternative shortest paths. A binary path-selection model chooses compatible routes. Randomized removal and rerouting explores residual capacity and supplies additional paths for a final optimization. SciPy/HiGHS solves the mathematical programs, while an independently validated feasible assignment is retained throughout.

[Implementation](submission/barnhart2000/model.py)

## Airline Crew Set Partitioning — hoffman1993

**Problem.** Choose crew rotations of minimum total cost so that every flight leg is covered exactly once, while satisfying any crew-base utilization bounds.

**Algorithm.** A bitset implementation of Algorithm X branches on the least flexible uncovered flight and tries input-order and cost-per-leg construction strategies. OR-Tools CP-SAT then searches for or improves a feasible cover. Base constraints and selected rotations are validated independently. Every improving feasible solution is checkpointed atomically. A separate supervisor enforces the wall-clock deadline and can return the saved solution even if the optimization worker crashes or overruns its budget.

[Implementation](submission/hoffman1993/model.py)

## Stochastic Facility Location — bodur2017

**Problem.** Choose facilities before uncertain customer demand is realized, then allocate shipments for each demand scenario. Minimize opening costs plus probability-weighted transportation costs while meeting demand and respecting facility capacities.

**Algorithm.** Simulated annealing now selects facilities by exploring opening, closing, and multi-facility changes from a greedy initial plan. Specialized minimum-cost-flow models score candidates quickly on sampled scenarios. The best candidates are then ranked across all scenarios. Rounded data is used only for search scoring: final shipment allocations and objective values use the original floating-point data, with transportation LP refinement and independent feasibility validation. The previous Benders solver remains available through `--search baseline`.

[Implementation](submission/bodur2017/model.py)

## Divisible Delivery and Pickup Routing — nagy2015

**Problem.** Minimize vehicle travel while serving every customer's delivery and pickup demands. Delivery and pickup may use different vehicles, but each individual request must be served entirely on one visit. Remaining deliveries and collected pickups jointly consume capacity.

**Algorithm.** Represent each customer with separate delivery and pickup nodes and build an initial feasible plan. VROOM constructs an improved candidate using supplied distance matrices without a routing server. PyVRP then improves the best plan through iterated local search. OR-Tools provides a fallback using coupled delivery and cargo dimensions. Independent checks enforce complete service, capacity throughout each route, and the checker's restrictions on colocated visits.

[Implementation](submission/nagy2015/model.py)

## Execution and validation

All entry points accept `--problem`, `--instance`, `--output`, and `--time-limit`. Search budgets leave time to write the solution and exit. Each problem folder is self-contained, and runtime computation uses no network services.

For the optional routing improvements and orienteering acceleration, enter these versions in the challenge's **Extra packages** field; including the requirements file alone does not install them:

```text
pyvroom==1.15.2
pyvrp==0.14.0
numba==0.68.1
```

Local validation passed **16 public benchmark cases within 60 seconds**. These are feasibility and runtime checks, not confirmation of private leaderboard scores. Regression tests also cover timing, capacity, rational base constraints, optional-engine failures, and recovery from optimization-worker failures.

See the [validation report](tests/optimization_report.json), [dependency list](submission/requirements.txt), and [official submission contract](https://frontieror-challenge.com/docs/main/submission-format).

## Current execution modes

The five solvers `cordeau2006`, `fischetti1998`, `barnhart2000`, `hoffman1993`, and `bodur2017` have been restored to their pre-portfolio implementations from commit `10caccd` (matching the saved experimental baselines). Their original solver budgets and native parallelism are preserved, including the crew solver's checkpoint watchdog.

`nagy2015` retains the two-process, four-round portfolio, shared warm starts, and detailed terminal logging. Its entry point accepts `--portfolio` and `--no-portfolio`; portfolio mode remains the default. The benchmark runner applies those overrides only to `nagy2015` and continues to display runtime, objective, and checker results for all problems.

The downloaded `instances` folders are preserved. The historical [portfolio report](tests/portfolio/summary.json) records the earlier experiment, rather than the current configuration.

## Current orienteering search and experiments

The best submitted destroy-and-repair implementation was restored from `submission 2` and is now extended with CP-SAT segment repair. Both the CLI and model now default to `recombine`; `--search destroy-repair` selects the prior algorithm, while `baseline` and `hybrid` remain available. This supersedes the historical orienteering restoration described above.

On public `large_instance_1`, matched 60-second experiments with seeds 0, 1, and 2 gave prior-algorithm objectives 16,494 / 16,408 / 16,315 and segment-repair objectives 16,494 / 16,564 / 16,350. Mean objective improved by 0.39%; all six solutions passed independent validation and finished in approximately 55 seconds. These are local results, not measured private leaderboard improvements. Wall-clock search and parallel CP-SAT can vary between runs. See [results](tests/orienteering_options/segment-summary.json).

A subsequent three-seed 60-second comparison gave current segment-repair prizes 16,417 / 16,316 / 16,302, block-repair prizes 16,543 / 16,674 / 16,535, and wider-segment prizes 16,605 / 16,386 / 16,452. Block repair improved the mean by 1.46% and was selected as the new default. Graph-guided removal scored 16,146 in its one screening run. All outputs were feasible and finished in about 55 seconds. Identical-start 20-second repair diagnostics were mixed: segment repair won one and block repair won one, so the new method is not uniformly better. Timing-dependent search varies across runs, and these results do not establish private-instance gains. Results and reproducible experiments are in `tests/orienteering_next/`.

The latest two-seed comparison selected elite-tour recombination as the default: objectives 16,621 and 16,747 versus block repair's 16,436 and 16,532, a 1.21% mean improvement. Sparse whole-tour search without the elite pool averaged +0.11%; temporary budget violations and city-selection search averaged -0.57% and -0.52%. All ten outputs were feasible and under 60 seconds. These public-instance results do not establish private-score gains. See [results](tests/orienteering_global/report.json). No other problem solver was changed.

Run the default with `python tests/run_benchmarks.py --slugs fischetti1998 --instances large_instance_1 --time-limit 60`.

## Facility open/close/swap experiment

`bodur2017` supports `--search open-close-swap`; the submission default is now `annealing-flow`. After the existing solver completes, spare time is used to screen capacity-feasible opening, closing, and one-for-one swap moves. A cheap capacity-free transport bound ranks candidates, then an eight-scenario LP sample screens a shortlist. Promising candidates receive explicit shipments across the full scenario distribution, with transportation LPs improving those shipments. Only a lower full feasible objective replaces the incumbent. No change is made if time expires before a complete feasible alternative is available.

Two public large-instance runs per method, each allocated 60 seconds, gave baseline 63,738.290935 and local search 63,736.431503: a 0.002917% improvement. Both local-search runs closed facility 13 and opened 25, finished in about 52 seconds, and passed the supplied checker. All 1,500 scenarios of the accepted candidate received optimal LP allocations. The tiny instance stayed at 74,706.089881 and passed. This is a small measured public-instance gain, not evidence of private-score improvement. See [results](tests/facility_local_search/report.json).

Run `python tests/run_benchmarks.py --slugs bodur2017 --instances large_instance_1 --time-limit 60 --search open-close-swap` to reproduce the experiment.

## Remaining facility experiments

The submission default is now `annealing-flow`. Additional `--search` modes are `scenario-cluster` (probability-weighted clustering of customer demand vectors, choosing real representative scenarios), `reuse` (warm-start opening patterns and reuse scenario-specific LP dual cuts, including cuts obtained during full recourse evaluation), `adaptive` (measure recourse cost to allocate planning time), `combined` (all three), and `combined-local` (all three followed by open/close/swap). The terminal benchmark runner accepts these modes.

On public large_instance_1, each method was tested with seeds 0 and 1 under a 60-second limit. Baseline, reuse, and adaptive all returned 63,738.290935. Clustering, combined, and combined-local returned 63,750.036978 for seed 0 and 63,738.667702 for seed 1: slightly worse. All 12 runs passed the supplied checker and the time limit. The prior open/close/swap experiment remains the best public result at 63,736.431503, a 0.002917% improvement.

On a deliberately constructed rare-region demand stress case, clustering and both combined methods reduced cost from 865 to 618; on a balanced-regions case every method returned 618. These are synthetic diagnostics, not evidence of private leaderboard improvement. All 12 synthetic outputs passed the checker. The combined mode matched the public tiny objective of 74,706.089881. All 30 regression tests passed, including probability-mass preservation and validity of reused cuts. Full details: [experiment report](tests/facility_experiments/report.json).

## Facility metaheuristics without Benders

Six experimental modes bypass Benders entirely: `annealing-flow`, `tabu-flow`, `ils-flow`, `multistart-flow`, `annealing-wide`, and `full-flow`. They construct an initial opening pattern through mean-demand greedy closing, then search opening combinations using OR-Tools minimum-cost-flow recourse scores. Demand, capacity, and cost quantization accelerates search only; finalists are ranked across all original scenarios and final shipment allocations use original floating-point data, with LP refinement and independent validation. Annealing permits temporary deterioration, tabu restricts recent moves, iterated local search perturbs local optima, and multi-start repeatedly restarts from perturbed incumbents. The wide variant scores 128 scenarios rather than 32. Full-flow accepts its later moves against the full scenario distribution.

Under 60-second allocations, seed-0 objectives were: annealing 63,726.606006; tabu 63,904.603595; iterated local search 63,888.129703; multi-start 63,802.548960; wide annealing 63,727.526524; full-flow 63,726.606006. A second seed reproduced the annealing result, while full-flow returned the baseline objective of 63,738.290935. The final timing-tuned annealing runs both returned 63,726.606006 in approximately 57.2 seconds, leaving a small shutdown/output buffer. This improves the public baseline by 0.018333%, but does not establish gains on private instances.

Annealing also returned 618 on both the rare-region and balanced synthetic cases (baseline 865 and 618 respectively). All benchmark results passed feasibility checks and all 34 regression tests passed. The submission default is now `annealing-flow`; use `python tests/run_benchmarks.py --slugs bodur2017 --instances large_instance_1 --time-limit 60 --search annealing-flow` to test the recommended experimental mode. No new extra package is required beyond the preinstalled OR-Tools, SciPy, and NumPy. See [full results](tests/facility_metaheuristics/report.json).

## Callback Benders without Gurobi

Experimental modes `benders-scip`, `benders-scip-shared`, and `benders-scip-greedy` use a persistent SCIP master and constraint-handler callbacks. Two independent reusable HiGHS LPs evaluate all original scenarios in parallel, retaining their simplex state. Tiny instances use one probability-weighted cut per scenario; the 1,500-scenario instance uses 32 exact scenario batches. Cut coefficients are based on duals of the original floating-point subproblems and are adjusted for numerical dual feasibility. The lower bound therefore concerns the full problem, not a sampled or rounded model. Incomplete callbacks stop the solve without reporting an unverified solution or a false zero gap. Valid incumbents are retained independently and final shipments are validated.

The greedy variant also evaluates a cost/capacity opening pattern and retains whichever initial solution is better, adding valid cuts from both. The shared variant reuses cuts obtained from rejected candidate solutions. SCIP is configured for one master thread, and each of the two subproblem workers uses one HiGHS thread.

With 60-second public-instance allocations, greedy-warm-start Benders returned 63,738.290935 on both large-instance seeds, versus annealing's 63,726.606006. Basic callback Benders returned 63,743.051170 and 63,727.526524; shared-cut Benders returned 63,806.389192 and 63,773.438640. Large Benders runs took about 55.7 seconds and retained gaps around 0.7–0.8%. All variants matched the tiny objective 74,706.089881 in about 0.5–0.6 seconds with a reported zero gap; annealing took about 38 seconds. Both synthetic region cases returned 618, with zero Benders gaps. These are public/synthetic results, not private-score predictions.

All 20 comparison outputs passed feasibility and runtime checks. Bounds were independently checked against exhaustive small-instance solutions and a 300-scenario aggregation case. The submission default remains `annealing-flow`. Callback experiments require `pyscipopt==6.3.0` and `highspy==1.16.0` (installed locally; add them to Extra packages only if submitting a callback variant). Run `python tests/run_benchmarks.py --slugs bodur2017 --instances tiny_instance large_instance_1 --time-limit 60 --search benders-scip-greedy`. See [full results](tests/facility_callback_benders/report.json) and the [SCIP callback documentation](https://pyscipopt.readthedocs.io/en/stable/tutorials/lazycons.html).

## Selective Numba acceleration

Numba is enabled only for `fischetti1998`'s handwritten route-length summation. The recombination algorithm, NumPy neighborhoods, random-number generation, and external solver calls remain unchanged. The other five solvers were tested with targeted Numba candidates and restored because their final objective did not improve. `FRONTIER_NUMBA=0` disables the retained kernel; absence of Numba automatically uses the original Python code. Kernels use no disk cache, no additional worker threads, and no relaxed floating-point arithmetic. Very large integer distances fall back to Python to preserve integer range.

Fresh-process 60-second comparisons included compilation. Orienteering's five-seed mean prize rose from 16,744.8 to 16,827.2 (+0.49%), with three wins and two small regressions. The two-seed means for flow (4,951), DARP (475.297340), facility location (63,726.606006), VRP (13,154), and crew scheduling (657) were unchanged. The first facility experiment regressed because compilation distorted its per-scenario runtime estimate; moving compilation before that estimator, still inside the global budget, restored parity but did not improve its objective.

All 32 large-instance runs and six accelerated tiny-instance checks passed their supplied checkers within their time limits. This is public-instance evidence, not a private leaderboard guarantee. Numba 0.68.1 was tested with Python 3.12 and NumPy 2.5.5. Add the pinned Numba line to Extra packages to activate it on the platform. See the [comparison report](tests/numba/report.json). The archived candidates, original solvers, kernel tests, and benchmark runner are in `tests/numba/` for reproducibility.
