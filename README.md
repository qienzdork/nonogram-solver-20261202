![competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/qienzdork/nonogram-solver-20261202/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/qienzdork/nonogram-solver-20261202/reward.svg)

# Nonogram Solver

A deterministic nonogram solver in a single TypeScript file (`main.ts`, Node 22,
no dependencies). Each run answers a set of 10 puzzles from `/input/<id>/puzzle.txt`
by writing `/output/<id>/solution.txt`.

Method: exact line solving by forward/backward dynamic programming over each
row and column (all placements consistent with the known cells, intersected to
find forced cells), propagated to a fixed point over the whole grid; then
single-cell probing (try a value, propagate, fix the other on contradiction);
then deterministic backtracking search over the most constrained line. Work is
budgeted by operation counts scaled to grid size, never by the wall clock, so
two executions produce byte-identical output.
