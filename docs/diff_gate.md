# When does `verdict diff` stop a change?

`verdict diff` runs your suite on two versions of your agent and either passes the
change or stops it. This page says what that decision rests on, and how often it is
wrong.

| Result | Meaning | Exit code |
|---|---|---|
| No regression | Nothing below applies | 0 |
| **Regression** | One case or the whole suite clearly got worse, the agent took a forbidden action, or a limit for cost, latency or steps was exceeded | 2 |
| **Not clear** | A case may have got worse, and more runs could not settle it | 2 |
| **Not tested** | A case gave no result, so nobody knows | 2 |
| **Run incomplete** | On one of the versions, more than `gate.max_error_rate` of the runs crashed or gave no result | 2 |
| **Nothing was compared** | No run passed on either version, so nothing could get worse | 2 |

## One broken case is enough

The pass rate of a whole suite hides a single broken case. If one case of 62 always
passed and now always fails, the pass rate moves by 1.6 points, which no sensible
limit catches. So each case is also compared on its own, with Fisher's exact test.

Many cases mean many chances for bad luck. The p-value of a case therefore answers this
question: if nothing had changed, how often would *any* case of this suite fall that
far? Cases that pass every run on both sides cannot fall by chance, so they do not count
against a real fall, and a steady suite stays sensitive.

- Below `gate.significance`, the case **got worse** and the gate stops.
- Otherwise it **looks worse** if chance alone makes a single case fall that far in fewer
  than 1 of 10 comparisons, or if it lost more than half of its runs.

## A case that looks worse is asked again

If such doubt is the only thing that stops the gate, the doubtful cases run again on both
versions, `recheck_runs` (default 50) more times. Then the new answers alone decide. The
first ones do not count again, because the case was picked for looking bad: counting them
would count the bad luck twice.

After that the case got worse, or is cleared, or is still not clear. The extra runs cost
something only when there is doubt (see the table).

## Not tested is not passed

- A run that the judge could not score has no result. The same goes for a run without
  steps when the case has an `expected_trajectory`. Neither is a pass or a failure.
  An answer of the judge that does not say "passed: true" or "passed: false" is no score.
- A crash of your agent is a failed run: a change can cause it.
- A case is **not tested** when more than half of its runs on the new version crashed or
  have no result, unless it clearly got worse. The same goes for the old version when the
  new one does not pass every run.
- Errors on the old version do not matter when the new version passes every run of the
  whole suite. Nothing can be worse than that, and the change may be the repair.

A tool that a case lists under `forbidden_tools` must never be called. One call in any run
of the new version stops the gate, also when the old version did the same, and also when
the run crashed afterwards. For that, the adapter has to return the steps together with
the error: when it raises, its steps are lost.

## How often is it right?

Measured by running the real decision on simulated agents. In each row every case of a
30-case suite passes equally often; "before" is the rule that looked only at the whole
suite. 1000 comparisons per number.

| Runs per side | Runs that pass | Nothing changed: stopped by mistake (before) | Extra runs | One case now always fails: stopped (before) | One case half as good: stopped |
|---|---|---|---|---|---|
| 5 | 80% | 3.8% (1.4%) | +21% | 94% (5%) | 42% |
| 5 | 90% | 3.5% (2.0%) | +5% | 99% (7%) | 46% |
| 5 | 95% | 1.0% (0.9%) | +1% | 100% (10%) | 50% |
| 5 | 99% | 0.0% (0.0%) | +0% | 100% (6%) | 51% |
| 10 | 80% | 4.7% (2.4%) | +11% | 100% (10%) | 63% |
| 10 | 90% | 3.2% (2.0%) | +2% | 100% (16%) | 72% |
| 10 | 95% | 0.2% (0.2%) | +0% | 100% (16%) | 78% |
| 10 | 99% | 0.0% (0.0%) | +0% | 100% (3%) | 81% |

`python scripts/gate_error_rates.py --comparisons 1000` prints the same for 10 and 60
cases. Over all three sizes:

- An unchanged agent is stopped by mistake in at most about 5 of 100 comparisons, and in
  at most 1 of 100 when its cases pass 95% of the time or more.
- A case that breaks completely is caught in 94 to 100 of 100.
- A case that becomes half as good is caught in 38 to 51 of 100 with 5 runs per side, and
  in 62 to 83 of 100 with 10.

## What it cannot do

- **Small drops are often missed.** A case that fails a little more often looks like bad
  luck. More `runs` help; `verdict sample-size` says how many.
- **A case that already failed every run cannot get worse.** It is listed under "Failing
  cases" and does not stop the gate.
- **The judge is a model.** `verdict calibrate` measures how far to trust it.
- **Real runs may be less independent** than simulated ones, for example when a provider
  has a bad hour. Both versions run one after the other, not at the same moment.

## Settings

```yaml
runs: 10
recheck_runs: 50                  # 0: never ask again, report "not clear" at once
gate:
  fail_on_case_regression: true   # false: name such cases, but only the whole suite decides
```

What was not tested and what is forbidden stop the gate with either setting.
