# AMPL Model Colaboratory in GAMSPy

GAMSPy translations of the notebooks in the [AMPL Model Colaboratory](https://ampl.com/colab/)
([ampl/colab.ampl.com](https://github.com/ampl/colab.ampl.com)): examples from the AMPL book and lectures, and notebooks by many
authors on energy, finance, logistics, scheduling, supply chains, conic and nonlinear optimization and decomposition methods.

Translated from `ampl/colab.ampl.com` at commit `f54abc298671ec0ae5b97249dbb543c0b1a9b07a`.
This is an independent adaptation, not affiliated with or endorsed by AMPL Optimization Inc. or the authors of the notebooks.

## Usage

```sh
uv sync
uv run gamspy install solver ipopt scip knitro --use-uv
uv run python models/ampl-book/diet.py   # run one model
uv run pytest -n 4                       # compare every model with its reference value
```

Most models use solvers that come with GAMSPy; some need IPOPT, SCIP or KNITRO, which the second command installs. Some of them exceed the demo limits and need a full or academic GAMSPy license.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares them with `oracle/expected_a.json` (folders
`ampl-book`, `ampl-lecture`, `template` and the authors eduardosalaz, fdabrandao, glebbelov and gomfy) and `oracle/expected_b.json`
(the other authors). The kinds of reference values are

- executed: the notebook was run with amplpy, often with HiGHS, SCIP or Ipopt instead of a commercial solver, and within the limits
  of the AMPL demo license (500 variables and constraints, 300 for nonlinear models). Large notebooks were run on a smaller instance;
- published: saved in the notebook;
- derived: computed without GAMSPy by a separate program.

The scripts in `oracle/` record the values and regenerate the data that the notebooks draw at random. Remarks on single models are in
the `note` fields. Where a problem has several optimal solutions, only the objective is compared.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [ampl-book/diet](models/ampl-book/diet.py) | Diet problem of the AMPL book, chapter 2 (ampl-book/diet.ipynb). | `ampl-book/diet.ipynb` | executed |
| [ampl-book/multmip1](models/ampl-book/multmip1.py) | Multicommodity transportation with fixed route costs (ampl-book/multmip1.ipynb). | `ampl-book/multmip1.ipynb` | executed |
| [ampl-book/net1](models/ampl-book/net1.py) | General transshipment model (ampl-book/net1.ipynb). | `ampl-book/net1.ipynb` | executed |
| [ampl-book/nltrans](models/ampl-book/nltrans.py) | Transportation with concave, congestion dependent costs (ampl-book/nltrans.ipynb). | `ampl-book/nltrans.ipynb` | executed |
| [ampl-book/prod](models/ampl-book/prod.py) | Production model with explicit limit constraints, AMPL book chapter 1 (ampl-book/prod.ipynb). | `ampl-book/prod.ipynb` | executed |
| [ampl-book/steel](models/ampl-book/steel.py) | Production model with bounded variables, AMPL book chapter 1 (ampl-book/steel.ipynb). | `ampl-book/steel.ipynb` | executed |
| [ampl-book/transp](models/ampl-book/transp.py) | Transportation model, AMPL book chapter 3 (ampl-book/transp.ipynb). | `ampl-book/transp.ipynb` | executed |
| [ampl-lecture/diet_case_study](models/ampl-lecture/diet_case_study.py) | Diet case study: explicit LP, general model, infeasible data and whole packages (ampl-lecture/diet_case_study.ipynb). | `ampl-lecture/diet_case_study.ipynb` | executed |
| [ampl-lecture/economic_eq_lecture](models/ampl-lecture/economic_eq_lecture.py) | Economic equilibrium as a cost minimising LP and as an MCP (ampl-lecture/economic_eq_lecture.ipynb). | `ampl-lecture/economic_eq_lecture.ipynb` | executed |
| [ampl-lecture/nltrans_lecture](models/ampl-lecture/nltrans_lecture.py) | Nonlinear transportation: convex and concave costs (ampl-lecture/nltrans_lecture.ipynb). | `ampl-lecture/nltrans_lecture.ipynb` | executed |
| [ampl-lecture/steel_lecture](models/ampl-lecture/steel_lecture.py) | Steel production with plate, minimum production and two stages (ampl-lecture/steel_lecture.ipynb). | `ampl-lecture/steel_lecture.ipynb` | executed |
| [ampl-lecture/transp_lecture](models/ampl-lecture/transp_lecture.py) | Transportation model used for shipping steel and for assigning offices (ampl-lecture/transp_lecture.ipynb). | `ampl-lecture/transp_lecture.ipynb` | executed |
| [authors/eduardosalaz/bilevel/bilevel_introduction](models/authors/eduardosalaz/bilevel/bilevel_introduction.py) | Toy Stackelberg game as an MPEC (authors/eduardosalaz/bilevel/bilevel_introduction.ipynb). | `authors/eduardosalaz/bilevel/bilevel_introduction.ipynb` | executed |
| [authors/eduardosalaz/bilevel/bilevel_markets](models/authors/eduardosalaz/bilevel/bilevel_markets.py) | Strategic bidding in an electricity market (authors/eduardosalaz/bilevel/bilevel_markets.ipynb). | `authors/eduardosalaz/bilevel/bilevel_markets.ipynb` | executed |
| [authors/eduardosalaz/f1/f1_scheduling_routing](models/authors/eduardosalaz/f1/f1_scheduling_routing.py) | Formula 1 calendar with the shortest route (authors/eduardosalaz/f1/f1_scheduling_routing.ipynb). | `authors/eduardosalaz/f1/f1_scheduling_routing.ipynb` | derived |
| [authors/eduardosalaz/hydrogen/hydrogen_operations](models/authors/eduardosalaz/hydrogen/hydrogen_operations.py) | Operation of a green hydrogen facility over a day (authors/eduardosalaz/hydrogen/hydrogen_operations.ipynb). | `authors/eduardosalaz/hydrogen/hydrogen_operations.ipynb` | published |
| [authors/eduardosalaz/minelib/MineLib_AMPL](models/authors/eduardosalaz/minelib/MineLib_AMPL.py) | Open pit mining models UPIT, CPIT and PCPSP on MineLib's newman1 (authors/eduardosalaz/minelib/MineLib_AMPL.ipynb). | `authors/eduardosalaz/minelib/MineLib_AMPL.ipynb` | published |
| [authors/fdabrandao/amplpyfinance/amplpyfinance_vs_amplpy](models/authors/fdabrandao/amplpyfinance/amplpyfinance_vs_amplpy.py) | Seven mean-variance portfolio models (authors/fdabrandao/amplpyfinance/amplpyfinance_vs_amplpy.ipynb). | `authors/fdabrandao/amplpyfinance/amplpyfinance_vs_amplpy.ipynb` | executed |
| [authors/fdabrandao/chatgpt/christmas](models/authors/fdabrandao/chatgpt/christmas.py) | Christmas gifts within a budget (authors/fdabrandao/chatgpt/christmas.ipynb). | `authors/fdabrandao/chatgpt/christmas.ipynb` | executed |
| [authors/fdabrandao/cookbook/batch_processessing](models/authors/fdabrandao/cookbook/batch_processessing.py) | Batch process scheduling on a state-task network (authors/fdabrandao/cookbook/batch_processessing.ipynb). | `authors/fdabrandao/cookbook/batch_processessing.ipynb` | published |
| [authors/fdabrandao/examples/magics](models/authors/fdabrandao/examples/magics.py) | Small 0-1 knapsack (authors/fdabrandao/examples/magics.ipynb). | `authors/fdabrandao/examples/magics.ipynb` | executed |
| [authors/fdabrandao/examples/pattern_enumeration](models/authors/fdabrandao/examples/pattern_enumeration.py) | Roll cutting with all maximal patterns enumerated (authors/fdabrandao/examples/pattern_enumeration.ipynb). | `authors/fdabrandao/examples/pattern_enumeration.ipynb` | executed |
| [authors/fdabrandao/examples/pattern_generation](models/authors/fdabrandao/examples/pattern_generation.py) | Roll cutting by column generation (authors/fdabrandao/examples/pattern_generation.ipynb). | `authors/fdabrandao/examples/pattern_generation.ipynb` | executed |
| [authors/fdabrandao/examples/pattern_tradeoff](models/authors/fdabrandao/examples/pattern_tradeoff.py) | Roll cutting: number of rolls against waste (authors/fdabrandao/examples/pattern_tradeoff.ipynb). | `authors/fdabrandao/examples/pattern_tradeoff.ipynb` | executed |
| [authors/fdabrandao/global/christmas_tree](models/authors/fdabrandao/global/christmas_tree.py) | Ornaments on the waves of a Christmas tree (authors/fdabrandao/global/christmas_tree.ipynb). | `authors/fdabrandao/global/christmas_tree.ipynb` | executed |
| [authors/fdabrandao/military/electric_grid_with_redundancy](models/authors/fdabrandao/military/electric_grid_with_redundancy.py) | Electric grid that survives the loss of a node (authors/fdabrandao/military/electric_grid_with_redundancy.ipynb). | `authors/fdabrandao/military/electric_grid_with_redundancy.ipynb` | derived |
| [authors/fdabrandao/quick-start/nativediet](models/authors/fdabrandao/quick-start/nativediet.py) | Diet problem re-solved with changed food prices (authors/fdabrandao/quick-start/nativediet.ipynb). | `authors/fdabrandao/quick-start/nativediet.ipynb` | executed |
| [authors/fdabrandao/vpsolver/vpsolver](models/authors/fdabrandao/vpsolver/vpsolver.py) | Arc-flow model of a multiple-choice bin packing problem (authors/fdabrandao/vpsolver/vpsolver.ipynb). | `authors/fdabrandao/vpsolver/vpsolver.ipynb` | published |
| [authors/glebbelov/conic/hydrothermal](models/authors/glebbelov/conic/hydrothermal.py) | Hydrothermal scheduling as a second-order cone model (authors/glebbelov/conic/hydrothermal.ipynb). | `authors/glebbelov/conic/hydrothermal.ipynb` | executed |
| [authors/glebbelov/conic/logistic_regression](models/authors/glebbelov/conic/logistic_regression.py) | Regularised logistic regression, direct and conic (authors/glebbelov/conic/logistic_regression.ipynb). | `authors/glebbelov/conic/logistic_regression.ipynb` | published |
| [authors/glebbelov/miscellaneous/nqueens](models/authors/glebbelov/miscellaneous/nqueens.py) | N queens as a feasibility problem (authors/glebbelov/miscellaneous/nqueens.ipynb). | `authors/glebbelov/miscellaneous/nqueens.ipynb` | executed |
| [authors/glebbelov/miscellaneous/sched_numberof](models/authors/glebbelov/miscellaneous/sched_numberof.py) | Assign jobs to machines with limited capacity (authors/glebbelov/miscellaneous/sched_numberof.ipynb). | `authors/glebbelov/miscellaneous/sched_numberof.ipynb` | executed |
| [authors/glebbelov/miscellaneous/sol-check](models/authors/glebbelov/miscellaneous/sol-check.py) | Discontinuous objective and the strict comparison tolerance (authors/glebbelov/miscellaneous/sol-check.ipynb). | `authors/glebbelov/miscellaneous/sol-check.ipynb` | executed |
| [authors/glebbelov/modeling-practice/declared_bounds_bigm](models/authors/glebbelov/modeling-practice/declared_bounds_bigm.py) | Facility location: big-M constants from declared bounds | `authors/glebbelov/modeling-practice/declared_bounds_bigm.ipynb` | published |
| [authors/glebbelov/modeling-practice/model_as_evaluator](models/authors/glebbelov/modeling-practice/model_as_evaluator.py) | Facility location with congestion: local search that evaluates every network with an NLP | `authors/glebbelov/modeling-practice/model_as_evaluator.ipynb` | published |
| [authors/glebbelov/modeling-practice/mp2nl_logic_and_complementarity](models/authors/glebbelov/modeling-practice/mp2nl_logic_and_complementarity.py) | Small model with a counting constraint and complementarity | `authors/glebbelov/modeling-practice/mp2nl_logic_and_complementarity.ipynb` | executed |
| [authors/glebbelov/modeling-practice/perspective_unit_commitment](models/authors/glebbelov/modeling-practice/perspective_unit_commitment.py) | Unit commitment with and without perspective cuts | `authors/glebbelov/modeling-practice/perspective_unit_commitment.ipynb` | published |
| [authors/glebbelov/modeling-tips/tip6_robust_linear_programming](models/authors/glebbelov/modeling-tips/tip6_robust_linear_programming.py) | Diet problem with ellipsoidal cost uncertainty | `authors/glebbelov/modeling-tips/tip6_robust_linear_programming.ipynb` | executed |
| [authors/glebbelov/modeling-tips/tip8_aircrew_trainees_seniority](models/authors/glebbelov/modeling-tips/tip8_aircrew_trainees_seniority.py) | Aircrew trainee scheduling with ranked objectives | `authors/glebbelov/modeling-tips/tip8_aircrew_trainees_seniority.ipynb` | published |
| [authors/glebbelov/nonlinear/min_pairwise_distance_ratio/min_pairw_dist_ratio](models/authors/glebbelov/nonlinear/min_pairwise_distance_ratio/min_pairw_dist_ratio.py) | Ratio of the pairwise distances of 12 points in space | `authors/glebbelov/nonlinear/min_pairwise_distance_ratio/min_pairw_dist_ratio.ipynb` | published |
| [authors/glebbelov/nonlinear/pooling/pooling](models/authors/glebbelov/nonlinear/pooling/pooling.py) | Pooling problem in the q-formulation, with linear and exponential costs | `authors/glebbelov/nonlinear/pooling/pooling.ipynb` | published |
| [authors/glebbelov/portfolio/portfolio_factor_model](models/authors/glebbelov/portfolio/portfolio_factor_model.py) | Portfolio with a factor risk model (authors/glebbelov/portfolio/portfolio_factor_model.ipynb). | `authors/glebbelov/portfolio/portfolio_factor_model.ipynb` | published |
| [authors/glebbelov/scheduling/color_change/color_change_scheduling](models/authors/glebbelov/scheduling/color_change/color_change_scheduling.py) | Paintshop scheduling with colour changes (authors/glebbelov/scheduling/color_change/color_change_scheduling.ipynb). | `authors/glebbelov/scheduling/color_change/color_change_scheduling.ipynb` | published |
| [authors/glebbelov/scheduling/party1/party1](models/authors/glebbelov/scheduling/party1/party1.py) | Progressive party problem, a feasibility problem (authors/glebbelov/scheduling/party1/party1.ipynb). | `authors/glebbelov/scheduling/party1/party1.ipynb` | published |
| [authors/glebbelov/solver-features/diverse_alternatives_mga](models/authors/glebbelov/solver-features/diverse_alternatives_mga.py) | Near-optimal but different unit commitments (authors/glebbelov/solver-features/diverse_alternatives_mga.ipynb). | `authors/glebbelov/solver-features/diverse_alternatives_mga.ipynb` | published |
| [authors/glebbelov/solver-features/hierarchy_tolerances_pareto](models/authors/glebbelov/solver-features/hierarchy_tolerances_pareto.py) | Cost, emissions and starts of a unit commitment in lexicographic order | `authors/glebbelov/solver-features/hierarchy_tolerances_pareto.ipynb` | executed |
| [authors/glebbelov/solver-features/iis_unit_commitment](models/authors/glebbelov/solver-features/iis_unit_commitment.py) | Infeasible unit commitment and its conflict (authors/glebbelov/solver-features/iis_unit_commitment.ipynb). | `authors/glebbelov/solver-features/iis_unit_commitment.ipynb` | executed |
| [authors/glebbelov/solver-features/priced_relaxation](models/authors/glebbelov/solver-features/priced_relaxation.py) | Priced violations of an infeasible unit commitment (authors/glebbelov/solver-features/priced_relaxation.ipynb). | `authors/glebbelov/solver-features/priced_relaxation.ipynb` | executed |
| [authors/gomfy/ampl-lecture/intro_to_linear_programming](models/authors/gomfy/ampl-lecture/intro_to_linear_programming.py) | Lemonade and mulled wine stands (authors/gomfy/ampl-lecture/intro_to_linear_programming.ipynb). | `authors/gomfy/ampl-lecture/intro_to_linear_programming.ipynb` | executed |
| [authors/gomfy/ampl-lecture/intro_to_optimization](models/authors/gomfy/ampl-lecture/intro_to_optimization.py) | Three functions of one variable (authors/gomfy/ampl-lecture/intro_to_optimization.ipynb). | `authors/gomfy/ampl-lecture/intro_to_optimization.ipynb` | executed |
| [authors/gomfy/ampl-lecture/network](models/authors/gomfy/ampl-lecture/network.py) | Maximum flow and shortest path in a small network (authors/gomfy/ampl-lecture/network.ipynb). | `authors/gomfy/ampl-lecture/network.ipynb` | executed |
| [authors/gomfy/ampl-lecture/plot_feasible_region](models/authors/gomfy/ampl-lecture/plot_feasible_region.py) | Continuous lemonade stand (authors/gomfy/ampl-lecture/plot_feasible_region.ipynb). | `authors/gomfy/ampl-lecture/plot_feasible_region.ipynb` | executed |
| [authors/gomfy/ampl-lecture/production_model](models/authors/gomfy/ampl-lecture/production_model.py) | Generic production model for two stands and two seasons (authors/gomfy/ampl-lecture/production_model.ipynb). | `authors/gomfy/ampl-lecture/production_model.ipynb` | executed |
| [authors/gomfy/dev/benders_stoch_floc_3](models/authors/gomfy/dev/benders_stoch_floc_3.py) | Stochastic facility location by Benders decomposition (authors/gomfy/dev/3_benders_stoch_floc.ipynb). | `authors/gomfy/dev/3_benders_stoch_floc.ipynb` | executed |
| [authors/gomfy/dev/debug_infeas](models/authors/gomfy/dev/debug_infeas.py) | Debugging an infeasible portfolio trade (authors/gomfy/dev/debug_infeas.ipynb). | `authors/gomfy/dev/debug_infeas.ipynb` | executed |
| [authors/gomfy/dev/floc_1](models/authors/gomfy/dev/floc_1.py) | Capacitated facility location for three demand levels (authors/gomfy/dev/1_floc.ipynb). | `authors/gomfy/dev/1_floc.ipynb` | executed |
| [authors/gomfy/dev/stoch_floc_2](models/authors/gomfy/dev/stoch_floc_2.py) | Stochastic facility location, extensive form (authors/gomfy/dev/2_stoch_floc.ipynb). | `authors/gomfy/dev/2_stoch_floc.ipynb` | executed |
| [authors/gomfy/energy/capacity_expansion](models/authors/gomfy/energy/capacity_expansion.py) | Capacity expansion of power generation in three stages (authors/gomfy/energy/capacity_expansion.ipynb). | `authors/gomfy/energy/capacity_expansion.ipynb` | executed |
| [authors/gomfy/energy/unit_commitment](models/authors/gomfy/energy/unit_commitment.py) | Unit commitment with identical generators per type (authors/gomfy/energy/unit_commitment.ipynb). | `authors/gomfy/energy/unit_commitment.ipynb` | executed |
| [authors/gomfy/miscellaneous/pricing_and_target_market](models/authors/gomfy/miscellaneous/pricing_and_target_market.py) | Fixed fee and unit price for three client types (authors/gomfy/miscellaneous/pricing_and_target_market.ipynb). | `authors/gomfy/miscellaneous/pricing_and_target_market.ipynb` | executed |
| [authors/jpbohorquez/bess/bess](models/authors/jpbohorquez/bess/bess.py) | Battery and solar panels of a factory, three market cases (authors/jpbohorquez/bess/bess.ipynb). | `authors/jpbohorquez/bess/bess.ipynb` | executed |
| [authors/jpbohorquez/generation_portfolio/generation_portfolio](models/authors/jpbohorquez/generation_portfolio/generation_portfolio.py) | Yearly plan of power plants (authors/jpbohorquez/generation_portfolio/generation_portfolio.ipynb). | `authors/jpbohorquez/generation_portfolio/generation_portfolio.ipynb` | executed |
| [authors/jpbohorquez/uc-colombia/unit_commitment_colombia](models/authors/jpbohorquez/uc-colombia/unit_commitment_colombia.py) | Colombian unit commitment with reserve (authors/jpbohorquez/uc-colombia/unit_commitment_colombia.ipynb). | `authors/jpbohorquez/uc-colombia/unit_commitment_colombia.ipynb` | executed |
| [authors/juanjesuslosada/miscellaneous/nonogram](models/authors/juanjesuslosada/miscellaneous/nonogram.py) | Nonogram puzzle as an integer feasibility problem (authors/juanjesuslosada/miscellaneous/nonogram.ipynb). | `authors/juanjesuslosada/miscellaneous/nonogram.ipynb` | published |
| [authors/lentz/api/expand_show](models/authors/lentz/api/expand_show.py) | Diet problem with a look at the generated equations (authors/lentz/api/expand_show.ipynb). | `authors/lentz/api/expand_show.ipynb` | executed |
| [authors/lentz/gcg/bpp](models/authors/lentz/gcg/bpp.py) | Bin packing with 50 items (authors/lentz/gcg/bpp.ipynb). | `authors/lentz/gcg/bpp.ipynb` | published |
| [authors/lentz/gcg/cpmp](models/authors/lentz/gcg/cpmp.py) | Capacitated p-median problem (authors/lentz/gcg/cpmp.ipynb). | `authors/lentz/gcg/cpmp.ipynb` | executed |
| [authors/lentz/multiobj/knapsack](models/authors/lentz/multiobj/knapsack.py) | Knapsack with two lexicographic objectives (authors/lentz/multiobj/knapsack.ipynb). | `authors/lentz/multiobj/knapsack.ipynb` | executed |
| [authors/lentz/telecom/diverse_routing](models/authors/lentz/telecom/diverse_routing.py) | Risk-diverse routing of circuits in a multi-layer optical network (authors/lentz/telecom/diverse_routing.ipynb). | `authors/lentz/telecom/diverse_routing.ipynb` | executed |
| [authors/mapgccv/callbacks/tsp_simple_cuts_generic](models/authors/mapgccv/callbacks/tsp_simple_cuts_generic.py) | Travelling salesman problem with subtour elimination (authors/mapgccv/callbacks/tsp_simple_cuts_generic.ipynb). | `authors/mapgccv/callbacks/tsp_simple_cuts_generic.ipynb` | executed |
| [authors/mapgccv/finance/efficient_frontier](models/authors/mapgccv/finance/efficient_frontier.py) | Efficient frontier of a mean-variance portfolio (authors/mapgccv/finance/efficient_frontier.ipynb). | `authors/mapgccv/finance/efficient_frontier.ipynb` | executed |
| [authors/mapgccv/miscellaneous/Dynamic_routing_example](models/authors/mapgccv/miscellaneous/Dynamic_routing_example.py) | Round trip through nine airports with subtour cuts (authors/mapgccv/miscellaneous/Dynamic_routing_example.ipynb). | `authors/mapgccv/miscellaneous/Dynamic_routing_example.ipynb` | executed |
| [authors/mapgccv/miscellaneous/sudoku](models/authors/mapgccv/miscellaneous/sudoku.py) | Sudoku in a constraint programming and a MIP formulation (authors/mapgccv/miscellaneous/sudoku.ipynb). | `authors/mapgccv/miscellaneous/sudoku.ipynb` | executed |
| [authors/marcos-dv/educational/Employee_Scheduling](models/authors/marcos-dv/educational/Employee_Scheduling.py) | Weekly staffing with five-day shifts (authors/marcos-dv/educational/Employee_Scheduling.ipynb). | `authors/marcos-dv/educational/Employee_Scheduling.ipynb` | executed |
| [authors/marcos-dv/educational/NFL_Team_Rating](models/authors/marcos-dv/educational/NFL_Team_Rating.py) | Least squares rating of the 32 NFL teams (authors/marcos-dv/educational/NFL_Team_Rating.ipynb). | `authors/marcos-dv/educational/NFL_Team_Rating.ipynb` | executed |
| [authors/marcos-dv/educational/refinery-production](models/authors/marcos-dv/educational/refinery-production.py) | Refinery production with shadow prices (authors/marcos-dv/educational/refinery-production.ipynb). | `authors/marcos-dv/educational/refinery-production.ipynb` | executed |
| [authors/marcos-dv/energy/ampl_power](models/authors/marcos-dv/energy/ampl_power.py) | Optimal power flow of the MATPOWER case9 in three forms (authors/marcos-dv/energy/ampl_power.ipynb). | `authors/marcos-dv/energy/ampl_power.ipynb` | executed |
| [authors/marcos-dv/energy/unit_commitment_minlp_mp2nl](models/authors/marcos-dv/energy/unit_commitment_minlp_mp2nl.py) | Unit commitment for cost, then emissions (authors/marcos-dv/energy/unit_commitment_minlp_mp2nl.ipynb). | `authors/marcos-dv/energy/unit_commitment_minlp_mp2nl.ipynb` | executed |
| [authors/marcos-dv/finance/finance_opt_example_3_1](models/authors/marcos-dv/finance/finance_opt_example_3_1.py) | Bond dedication for six years of liabilities (authors/marcos-dv/finance/finance_opt_example_3_1.ipynb). | `authors/marcos-dv/finance/finance_opt_example_3_1.ipynb` | executed |
| [authors/marcos-dv/geometry/largest_small_polygon](models/authors/marcos-dv/geometry/largest_small_polygon.py) | Largest small polygon in polar and cartesian coordinates (authors/marcos-dv/geometry/largest_small_polygon.ipynb). | `authors/marcos-dv/geometry/largest_small_polygon.ipynb` | executed |
| [authors/marcos-dv/hashcode/practice_problem](models/authors/marcos-dv/hashcode/practice_problem.py) | Pizza ingredients of the Google Hash Code 2022 practice problem (authors/marcos-dv/hashcode/practice_problem.ipynb). | `authors/marcos-dv/hashcode/practice_problem.ipynb` | executed |
| [authors/marcos-dv/location/p_median](models/authors/marcos-dv/location/p_median.py) | P-median problem on two random instances (authors/marcos-dv/location/p_median.ipynb). | `authors/marcos-dv/location/p_median.ipynb` | executed |
| [authors/marcos-dv/miscellaneous/emulate_multiobjective](models/authors/marcos-dv/miscellaneous/emulate_multiobjective.py) | Cost, then emissions of a unit commitment (authors/marcos-dv/miscellaneous/emulate_multiobjective.ipynb). | `authors/marcos-dv/miscellaneous/emulate_multiobjective.ipynb` | executed |
| [authors/marcos-dv/miscellaneous/hospitals_residents](models/authors/marcos-dv/miscellaneous/hospitals_residents.py) | Largest stable matching with ties (authors/marcos-dv/miscellaneous/hospitals_residents.ipynb). | `authors/marcos-dv/miscellaneous/hospitals_residents.ipynb` | executed |
| [authors/marcos-dv/miscellaneous/predict_avocado](models/authors/marcos-dv/miscellaneous/predict_avocado.py) | Price and supply of avocados with a fitted demand function (authors/marcos-dv/miscellaneous/predict_avocado.ipynb). | `authors/marcos-dv/miscellaneous/predict_avocado.ipynb` | executed |
| [authors/marcos-dv/miscellaneous/predict_demand_simple](models/authors/marcos-dv/miscellaneous/predict_demand_simple.py) | Production for a demand predicted by linear regression (authors/marcos-dv/miscellaneous/predict_demand_simple.ipynb). | `authors/marcos-dv/miscellaneous/predict_demand_simple.ipynb` | executed |
| [authors/marcos-dv/miscellaneous/snapshot](models/authors/marcos-dv/miscellaneous/snapshot.py) | Warm start of a unit commitment from a stored solution (authors/marcos-dv/miscellaneous/snapshot.ipynb). | `authors/marcos-dv/miscellaneous/snapshot.ipynb` | executed |
| [authors/marcos-dv/puzzles/magic_sequences](models/authors/marcos-dv/puzzles/magic_sequences.py) | Magic sequences: number i occurs s[i] times (authors/marcos-dv/puzzles/magic_sequences.ipynb). | `authors/marcos-dv/puzzles/magic_sequences.ipynb` | published |
| [authors/marcos-dv/puzzles/sudoku_gen](models/authors/marcos-dv/puzzles/sudoku_gen.py) | Generate a sudoku with a unique solution (authors/marcos-dv/puzzles/sudoku_gen.ipynb). | `authors/marcos-dv/puzzles/sudoku_gen.ipynb` | executed |
| [authors/marcos-dv/routing/vrp_fptw](models/authors/marcos-dv/routing/vrp_fptw.py) | Vehicle routing with fair profits and time windows (authors/marcos-dv/routing/vrp_fptw.ipynb). | `authors/marcos-dv/routing/vrp_fptw.ipynb` | executed |
| [authors/marcos-dv/scheduling/containers_scheduling](models/authors/marcos-dv/scheduling/containers_scheduling.py) | Stacked containers moved by cranes (authors/marcos-dv/scheduling/containers_scheduling.ipynb). | `authors/marcos-dv/scheduling/containers_scheduling.ipynb` | published |
| [authors/marcos-dv/scheduling/labs_scheduling](models/authors/marcos-dv/scheduling/labs_scheduling.py) | Requests for laboratories in several departments (authors/marcos-dv/scheduling/labs_scheduling.ipynb). | `authors/marcos-dv/scheduling/labs_scheduling.ipynb` | executed |
| [authors/marcos-dv/supply_chain/supply_chain_simple_routes](models/authors/marcos-dv/supply_chain/supply_chain_simple_routes.py) | Multi-product transport with route costs (authors/marcos-dv/supply_chain/supply_chain_simple_routes.ipynb). | `authors/marcos-dv/supply_chain/supply_chain_simple_routes.ipynb` | executed |
| [authors/marcos-dv/supply_chain/warehouse_location](models/authors/marcos-dv/supply_chain/warehouse_location.py) | Storage centers between farms and a plant (authors/marcos-dv/supply_chain/warehouse_location.ipynb). | `authors/marcos-dv/supply_chain/warehouse_location.ipynb` | executed |
| [authors/marcos-dv/tutorials/PATH_solver_example](models/authors/marcos-dv/tutorials/PATH_solver_example.py) | Activity analysis as LP and as complementarity problem (authors/marcos-dv/tutorials/PATH_solver_example.ipynb). | `authors/marcos-dv/tutorials/PATH_solver_example.ipynb` | executed |
| [authors/marcos-dv/tutorials/diagnose_infeasibility](models/authors/marcos-dv/tutorials/diagnose_infeasibility.py) | Find an irreducible infeasible subset of a diet problem (authors/marcos-dv/tutorials/diagnose_infeasibility.ipynb). | `authors/marcos-dv/tutorials/diagnose_infeasibility.ipynb` | published |
| [authors/marcos-dv/tutorials/identify_active_constraints](models/authors/marcos-dv/tutorials/identify_active_constraints.py) | Product mix without and with its resource limits (authors/marcos-dv/tutorials/identify_active_constraints.ipynb). | `authors/marcos-dv/tutorials/identify_active_constraints.ipynb` | executed |
| [authors/marcos-dv/tutorials/solution_pool](models/authors/marcos-dv/tutorials/solution_pool.py) | The five best solutions of a selection problem (authors/marcos-dv/tutorials/solution_pool.ipynb). | `authors/marcos-dv/tutorials/solution_pool.ipynb` | derived |
| [authors/mikhail/Advertisement/Advertising_campaign_colab](models/authors/mikhail/Advertisement/Advertising_campaign_colab.py) | Budget of an advertising campaign (authors/mikhail/Advertisement/Advertising_campaign_colab.ipynb). | `authors/mikhail/Advertisement/Advertising_campaign_colab.ipynb` | executed |
| [authors/mikhail/Advertisement/TV_Advertisement_campaign_GRP_TRP](models/authors/mikhail/Advertisement/TV_Advertisement_campaign_GRP_TRP.py) | TV campaign bought from two contractors (authors/mikhail/Advertisement/TV_Advertisement_campaign_GRP_TRP.ipynb). | `authors/mikhail/Advertisement/TV_Advertisement_campaign_GRP_TRP.ipynb` | executed |
| [authors/mikhail/Building_developer/building_developer](models/authors/mikhail/Building_developer/building_developer.py) | Prices, advertising and deposits of a developer (authors/mikhail/Building_developer/building_developer.ipynb). | `authors/mikhail/Building_developer/building_developer.ipynb` | published |
| [authors/mikhail/Concrete_plant/Conveyor_curing](models/authors/mikhail/Concrete_plant/Conveyor_curing.py) | Moulding patterns and steam chamber of a concrete plant (authors/mikhail/Concrete_plant/Conveyor_curing.ipynb). | `authors/mikhail/Concrete_plant/Conveyor_curing.ipynb` | executed |
| [authors/mikhail/Demand_elasticity/demand_elasticity](models/authors/mikhail/Demand_elasticity/demand_elasticity.py) | Best price on a demand curve, three formulations (authors/mikhail/Demand_elasticity/demand_elasticity.ipynb). | `authors/mikhail/Demand_elasticity/demand_elasticity.ipynb` | executed |
| [authors/mikhail/Inverse_cost/Inverse_cost](models/authors/mikhail/Inverse_cost/Inverse_cost.py) | Assignment of tasks whose cost falls with the load of a worker (authors/mikhail/Inverse_cost/Inverse_cost.ipynb). | `authors/mikhail/Inverse_cost/Inverse_cost.ipynb` | executed |
| [authors/mikhail/Medicine/Dual-Donor_Organ_Exchange](models/authors/mikhail/Medicine/Dual-Donor_Organ_Exchange.py) | Organ exchange with two donors per transplant (authors/mikhail/Medicine/Dual-Donor_Organ_Exchange.ipynb). | `authors/mikhail/Medicine/Dual-Donor_Organ_Exchange.ipynb` | executed |
| [authors/mikhail/Petroleum_refining/oil_refining](models/authors/mikhail/Petroleum_refining/oil_refining.py) | Production plan of an oil refinery over a year (authors/mikhail/Petroleum_refining/oil_refining.ipynb). | `authors/mikhail/Petroleum_refining/oil_refining.ipynb` | executed |
| [authors/mikhail/Petroleum_refining/oil_refining_ampl_only](models/authors/mikhail/Petroleum_refining/oil_refining_ampl_only.py) | Production plan of an oil refinery, other data (authors/mikhail/Petroleum_refining/oil_refining_ampl_only.ipynb). | `authors/mikhail/Petroleum_refining/oil_refining_ampl_only.ipynb` | executed |
| [authors/mikhail/Project_management/Investment_project](models/authors/mikhail/Project_management/Investment_project.py) | Construction project with paid acceleration (authors/mikhail/Project_management/Investment_project.ipynb). | `authors/mikhail/Project_management/Investment_project.ipynb` | executed |
| [authors/mikhail/Retail/supplier_payment_schemes](models/authors/mikhail/Retail/supplier_payment_schemes.py) | Purchases of a retail chain with three payment schemes (authors/mikhail/Retail/supplier_payment_schemes.ipynb). | `authors/mikhail/Retail/supplier_payment_schemes.ipynb` | executed |
| [authors/mikhail/StaffChain/staff_schedule](models/authors/mikhail/StaffChain/staff_schedule.py) | Shifts of the employees of a pharmacy chain (authors/mikhail/StaffChain/staff_schedule.ipynb). | `authors/mikhail/StaffChain/staff_schedule.ipynb` | executed |
| [authors/mikhail/Utilities_networks/Smart_pipeline_diagnostics](models/authors/mikhail/Utilities_networks/Smart_pipeline_diagnostics.py) | Equipment for the inspection of pipelines (authors/mikhail/Utilities_networks/Smart_pipeline_diagnostics.ipynb). | `authors/mikhail/Utilities_networks/Smart_pipeline_diagnostics.ipynb` | executed |
| [authors/mukeshwaran/Notebook_1_Portfolio_Optimization_Commodities](models/authors/mukeshwaran/Notebook_1_Portfolio_Optimization_Commodities.py) | Portfolio of commodities and an index (authors/mukeshwaran/Notebook_1_Portfolio_Optimization_Commodities.ipynb). | `authors/mukeshwaran/Notebook_1_Portfolio_Optimization_Commodities.ipynb` | executed |
| [authors/mukeshwaran/Notebook_2_Pairs_Trading_Strategy_Optimization](models/authors/mukeshwaran/Notebook_2_Pairs_Trading_Strategy_Optimization.py) | Thresholds of pairs trading (authors/mukeshwaran/Notebook_2_Pairs_Trading_Strategy_Optimization.ipynb). | `authors/mukeshwaran/Notebook_2_Pairs_Trading_Strategy_Optimization.ipynb` | derived |
| [authors/mukeshwaran/Notebook_3_Porfolio_Optimization_Sector_ETF](models/authors/mukeshwaran/Notebook_3_Porfolio_Optimization_Sector_ETF.py) | Mean-variance portfolios of ETFs (authors/mukeshwaran/Notebook_3_Porfolio_Optimization_Sector_ETF.ipynb). | `authors/mukeshwaran/Notebook_3_Porfolio_Optimization_Sector_ETF.ipynb` | executed |
| [authors/mukeshwaran/Notebook_4_Porfolio_Optimization_Risk_Strategies](models/authors/mukeshwaran/Notebook_4_Porfolio_Optimization_Risk_Strategies.py) | Semivariance, CVaR and CDaR portfolios (authors/mukeshwaran/Notebook_4_Porfolio_Optimization_Risk_Strategies.ipynb). | `authors/mukeshwaran/Notebook_4_Porfolio_Optimization_Risk_Strategies.ipynb` | executed |
| [authors/nfbvs/multiprocessing/multiproc](models/authors/nfbvs/multiprocessing/multiproc.py) | Newsvendor with a mix of CVaR and mean profit for several parameters (authors/nfbvs/multiprocessing/multiproc.ipynb). | `authors/nfbvs/multiprocessing/multiproc.ipynb` | published |
| [authors/nfbvs/newsvendor/newsvendor](models/authors/nfbvs/newsvendor/newsvendor.py) | Newsvendor with sampled demand and five risk measures (authors/nfbvs/newsvendor/newsvendor.ipynb). | `authors/nfbvs/newsvendor/newsvendor.ipynb` | executed |
| [authors/nfbvs/opf/opf0](models/authors/nfbvs/opf/opf0.py) | Bus admittance matrix of a 5-bus network (authors/nfbvs/opf/opf0.ipynb). | `authors/nfbvs/opf/opf0.ipynb` | executed |
| [authors/nfbvs/opf/opf1](models/authors/nfbvs/opf/opf1.py) | Conventional power flow on a 5-bus network (authors/nfbvs/opf/opf1.ipynb). | `authors/nfbvs/opf/opf1.ipynb` | executed |
| [authors/nfbvs/opf/opf2](models/authors/nfbvs/opf/opf2.py) | AC optimal power flow, bus injection model (authors/nfbvs/opf/opf2.ipynb). | `authors/nfbvs/opf/opf2.ipynb` | executed |
| [authors/nfbvs/opf/opf3](models/authors/nfbvs/opf/opf3.py) | DC optimal power flow, the linear approximation of the AC model (authors/nfbvs/opf/opf3.ipynb). | `authors/nfbvs/opf/opf3.ipynb` | executed |
| [authors/nfbvs/opf/opf4](models/authors/nfbvs/opf/opf4.py) | AC optimal power flow with controllable transformers (authors/nfbvs/opf/opf4.ipynb). | `authors/nfbvs/opf/opf4.ipynb` | executed |
| [authors/nfbvs/pglib_uc/pglib_uc](models/authors/nfbvs/pglib_uc/pglib_uc.py) | Unit commitment model of the Power Grid Library (authors/nfbvs/pglib_uc/pglib_uc.ipynb). | `authors/nfbvs/pglib_uc/pglib_uc.ipynb` | executed |
| [template/minimal](models/template/minimal.py) | Power plant dispatch with reserve and ramp limits (template/minimal.ipynb). | `template/minimal.ipynb` | executed |

## Not translated

Notebooks without a file of their own, because their model and data are already covered:

- `ampl-book/production_model.ipynb`: same model and data as `ampl-book/prod.ipynb`.
- `template/colab.ipynb`: notebook template with the toy model of `template/minimal.ipynb`.
- `authors/fdabrandao/quick-start/pandasdiet.ipynb`: same diet problem as `quick-start/nativediet.ipynb`; shows how to pass pandas data.
- `authors/fdabrandao/examples/quickstart.ipynb`: same diet problem as `quick-start/nativediet.ipynb`; tour of the amplpy API.
- `authors/fdabrandao/gspread/gspread.ipynb`: diet problem of `ampl-book/diet.ipynb`, read from a Google sheet (needs a login).
- `authors/gomfy/dev/4_benders_in_python_stoch_floc.ipynb`, `5_benders_parallel_stoch_floc.ipynb`, `6_benders_ampls_stoch_floc.ipynb`: same Benders decomposition and data as `dev/3_benders_stoch_floc.ipynb`; they show control from Python, threads and solver callbacks.
- `authors/lentz/api/error_handler.ipynb`, `options.ipynb`, `output_handler.ipynb`: features of the amplpy API, shown on the diet problem of `lentz/api/expand_show.ipynb`.
- `authors/nfbvs/amplxl/amplxl.ipynb`: the same diet problem, read from a spreadsheet.
- `authors/mikhail/Petroleum_refining/oil_refining_powerbi.ipynb`: same model, data and optimal value as `oil_refining.ipynb`; reads the data through a Power BI login.

Parts of translated notebooks that are left out or reduced:

- `authors/fdabrandao/military/electric_grid_with_redundancy.ipynb`: second model (failure of any two nodes, 21390 variables). Same form as the first; upstream stops with a gap of 21 %.
- `authors/glebbelov/nonlinear/pooling/pooling.ipynb`: variants with setup costs and minimum flows. Upstream only has Knitro solutions without a bound; SCIP found no feasible solution of the variant with both in 70 s.
- `authors/glebbelov/modeling-tips/tip8_aircrew_trainees_seniority.ipynb`: the older model with seniority constraints that the notebook uses for comparison.
- `authors/glebbelov/portfolio/portfolio_factor_model.ipynb`: the 15 larger benchmark instances and the cardinality constraint on the largest one.
- `authors/glebbelov/modeling-practice/perspective_unit_commitment.ipynb`: two of the four formulations, which only differ in AMPL syntax and have the same bounds.
- `authors/glebbelov/conic/logistic_regression.ipynb`: first data set (microchips; licence unclear) and regularisation 0.
- `authors/glebbelov/solver-features/*`: solution pool, solver-generated IIS (the reported IIS is checked instead), native multi-objective modes.
- `authors/jpbohorquez/uc-colombia/unit_commitment_colombia.ipynb`: the first formulation, in which plants without ramp data cannot change their output while they are on.
- `authors/jpbohorquez/generation_portfolio/generation_portfolio.ipynb`: scenarios S2 to S5 (same model, other data).
- `authors/jpbohorquez/bess/bess.ipynb`: cases 1 and 3 are solved for the first five days only; for the year the notebook stops at gaps of 0.2 % and 9 %.
- `authors/marcos-dv/energy/unit_commitment_minlp_mp2nl.ipynb`, `miscellaneous/emulate_multiobjective.ipynb`, `miscellaneous/snapshot.ipynb`: solved for the first 12, 8 and 3 hours by default.
- `authors/marcos-dv/hashcode/practice_problem.ipynb`: inputs d and e (the notebook reports hours).
- `authors/marcos-dv/scheduling/containers_scheduling.ipynb`: second instance (the notebook only reaches its time limit).
- `authors/mikhail/Concrete_plant/Conveyor_curing.ipynb`: the second model is solved for the first weeks.
- `authors/mikhail/StaffChain/staff_schedule.ipynb`: solved for 2 pharmacies, 4 employees and 7 days; the notebook stops at a gap of 11.6 % for 8 pharmacies, 28 employees and 31 days.
- `authors/nfbvs/newsvendor/newsvendor.ipynb`: the value-at-risk model is solved with 200 samples; with 10000 the notebook stops at a gap of 1051 %.
- `authors/nfbvs/pglib_uc/pglib_uc.ipynb`: `solve()` runs a small instance, `solve(full=True)` the one of the notebook.
- Solver logs, timings, plots, solver callbacks and parameter tuning.

## Notes

- `f1_scheduling_routing` and `electric_grid_with_redundancy` stop at a time limit upstream. The GAMSPy models prove optimality with better values: 54692.78 km (upstream 66485.11) and 4495.01 (upstream 4669.50). The references were computed separately (`oracle/a_derived.py`).
- `amplpyfinance_vs_amplpy` uses the synthetic prices of the notebook, not market data.
- The MineLib instance newman1 (Espinoza, Goycoolea, Moreno, Newman, 2012) is not part of this repository, because its terms are not stated upstream. `MineLib_AMPL` downloads it from the upstream repository to `data/cache` on first use. `data/banknotes_train.csv` is a sample of the Banknote Authentication data (V. Lohweg, UCI, CC BY 4.0).
- Synthetic data instead of the data of the notebook: `mapgccv/finance/efficient_frontier` (online spreadsheet), the four `mukeshwaran` notebooks (their own synthetic replacement for Yahoo Finance prices), `marcos-dv/routing/vrp_fptw` (instance without a licence).
- `data/nfbvs/rts_gmlc_2020-02-09.json` is an unchanged file of the [Power Grid Library for unit commitment](https://github.com/power-grid-lib/pglib-uc), CC BY 4.0; the small instance next to it is cut from it.
- The other data files hold the numbers that the notebooks contain or read from the original repository, which states no separate
  terms for them.

## Differences found in the original notebooks

The translations follow the code of the notebooks unless stated otherwise.

- `authors/gomfy/dev/1_floc.ipynb`: `floc_low.dat` repeats the medium demand, so both scenarios have the same cost.
- `authors/glebbelov/conic/logistic_regression.ipynb`: the text describes lifted features as monomials, the code adds the two powers.
- `authors/glebbelov/miscellaneous/nqueens.ipynb`: solution values are truncated with `int()`; with the current HiGHS a value just below an integer puts a queen in the wrong row.
- `ampl-lecture/nltrans_lecture.ipynb`: assertions expect the failures of an older Ipopt and do not hold with the current one.
- `authors/marcos-dv/energy/unit_commitment_minlp_mp2nl.ipynb`: Knitro returns a local solution of cost 225702 for the 72 hours; the GAMSPy model finds 194114 (bound 193946). The text allows 5 % extra cost, the code 10 %.
- `authors/marcos-dv/tutorials/PATH_solver_example.ipynb`: the saved result of the LP is not optimal, because PATH ignores the objective.
- `authors/marcos-dv/scheduling/labs_scheduling.ipynb`: the saved result of the second order has 8 extra usages; the optimum is 7.
- `authors/lentz/telecom/diverse_routing.ipynb`: with the default gap HiGHS can stop at a solution that is not optimal for W = 5000.
- `authors/mukeshwaran/Notebook_1_Portfolio_Optimization_Commodities.ipynb`: the "risk parity" model minimizes a scaled variance.
- `authors/mukeshwaran/Notebook_4_Porfolio_Optimization_Risk_Strategies.ipynb`: the "semivariance" is a linear shortfall, and an annual return is compared with a daily target.
- `authors/mikhail/Advertisement/Advertising_campaign_colab.ipynb`: the first objective sums over the segments without their shares (five times the number of people).
- `authors/mikhail/Advertisement/TV_Advertisement_campaign_GRP_TRP.ipynb`: the discounts are never used.
- `authors/mikhail/Building_developer/building_developer.ipynb`: by operator precedence, changes of a deposit with compounding do not change its interest.
- `authors/mikhail/Concrete_plant/Conveyor_curing.ipynb`: the pricing problem uses only the dual value of the last week, so column generation stops early (198 pallets; the port finds 189). The limit "Pallet per week" is compared with a number of items.
- `authors/mikhail/Petroleum_refining/oil_refining_ampl_only.ipynb`: `FuelOilRatio` multiplies by the ratio where the text and the other notebooks divide.
- `authors/mikhail/Project_management/Investment_project.ipynb`: the saved objective (10703800) does not belong to the current `tasks.csv` (10560489.31).
- `authors/mikhail/Utilities_networks/Smart_pipeline_diagnostics.ipynb`: the model has two objectives and only the first is solved.
- `authors/jpbohorquez/bess/bess.ipynb`: text and code differ in the limits of the regulation capacity (position of the square root of the efficiency).

## License

MIT, as the original. The copyright notice is kept in [LICENSE](LICENSE). The models were rewritten for GAMSPy.
