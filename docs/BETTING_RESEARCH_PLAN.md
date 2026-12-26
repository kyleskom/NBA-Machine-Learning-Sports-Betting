# NBA forecasting and paper betting research plan

**Decision for the next sprint** — Keep the current paper-only policy as the control. Start recording synchronized prices and availability changes first. Test whether a price at one book is unusually good relative to other books at that moment. Then measure whether knowing who is available and who takes their minutes improves those forecasts.

**What success means** — Find more independent, executable opportunities with positive net returns after costs. Report wins, action rate and hit rate alongside dollars or units earned per unit risked, drawdown and uncertainty. Keep the option of passing the whole slate. A strategy can win most games and lose money.

Baseline for this plan is commit `b64c60f8` from [PR 527](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting/pull/527). The retrospective tests below use that baseline. PR 527 now adds opt-in collection for 01 and 02. The deployed weights, 2% rule and real-money PASS remain unchanged. See the [collection and replay guide](CAPTURE.md).

## 1. Why there was only one bet

[The model](../src/forecast/model.py) starts from both implied moneyline probabilities at one book, normalized to sum to one. It then learns a correction in log odds. [Validation](../Models/evaluation.json) chose the strongest tested penalty, 5,000. This shrank the correction toward zero. [The policy](../src/forecast/train.py) prices both sides against that same book, takes only the higher expected return and requires 2% per unit risked. That is a return threshold, not a two-point difference in win probability. Totals do not enter that bet count.

On the 1,306 games in 2025–26, the median absolute change from the no-vig market probability was **0.27 percentage points**. The median expected return using the market estimate at the book's prices was **−3.92%**. After adjustment the better side still had median expected return of **−3.28%**. Only 19 games cleared zero. All 19 were visiting underdogs priced between +295 and +3000. This concentration deserves a calibration check.

At Sacramento at Houston on December 3, 2025, +830 paid 9.30 units including the stake. Sacramento's no-vig estimate was 10.33%, break-even was 10.75%, and the 2% rule required 10.97%. The model estimated 11.03%, or **+2.55% expected return**. Sacramento lost. Refit without offensive rebounds and that return becomes −1.48%. Remove only rest days and it becomes +1.96%. This was a marginal decision.

### Replay A — change only the required return

| Minimum expected return | Bets | Wins | Net units |
|---|---:|---:|---:|
| 2.0% | 1 | 0 | −1.00 |
| 1.5% | 2 | 0 | −2.00 |
| 1.0% | 5 | 1 | +0.40 |
| 0.5% | 11 | 1 | −5.60 |
| 0.0% | 19 | 1 | −13.60 |

The same +440 winner accounts for the only win at all four lower thresholds. Five bets cannot justify selecting 1% as the new cutoff.

### Replay B — hold the 2% rule fixed and let team features move the forecast further

| Penalty | Log loss ↓ | Bets | Wins | Net units | Maximum drawdown |
|---|---:|---:|---:|---:|---:|
| 5,000, current | 0.57665 | 1 | 0 | −1.00 | 1.00 |
| 500 | 0.57710 | 56 | 14 | +2.27 | 14.00 |
| 20 | 0.57709 | 70 | 19 | +2.95 | 18.65 |

The market alone scored 0.57626. The less constrained models found more bets but produced slightly worse probabilities. At penalty 20 the estimated 95% ROI interval from 5,000 resamples of active game dates spans **−36.5% to +51.1%**. Remove its single largest win and +2.95 units becomes **−1.65**. The same setting lost 4.76 units in 2022–23. Treat it as a frozen paper challenger. Do not select a penalty based on the most favorable replay.

## 2. What the feature tests showed

Run `python scripts/feature_heatmap.py` to rebuild the [feature study](../scripts/feature_heatmap.py) from the local pregame and odds databases. Open `Data/Backtests/feature-importance/heatmap.html` offline. The folder also contains pooled and seasonal CSVs, plus each original signal’s expected return after dropping each input. The model and training tables are untouched.

For each season starting in 2022 through 2025, fit on all earlier dates and score that season. Refit after removing one input, keeping the penalty and sample fixed. A positive change in log loss after removal means the input helped. Also measure how far probabilities move. These two rankings answer different questions. Correlated inputs can replace one another. Keep the no-vig baseline fixed when testing moneyline adjustments. Removing the linear market adjustment still leaves the baseline and nonlinear term.

- **The market is the main source of predictive power.** In 2025–26 the team-only benchmark scored 0.60244 log loss, the market 0.57626 and the combined model 0.57665. The team-only model got 68.99% of winners right and lost 106.06 units on 1,001 simulated bets.
- **Offensive rebounds moved moneyline probabilities the most** among the adjustments, by 0.164 percentage points on average over 5,156 games. They helped in the first three seasons and hurt in 2025–26. Every moneyline feature's pooled interval included zero. Recheck opportunity-adjusted rebounding and stability before relying on that signal.
- **Favorite strength helped totals in all four seasons** over 5,119 non-push games. The posted line moved probabilities the most. The direct line term and scoring relative to the line share information. The archived 2025–26 sample has no over/under payout prices, so this does not establish a totals betting return.
- **Uncertainty matters.** Pooled feature intervals use 3,000 paired resamples of game dates with predictions fixed. They omit training uncertainty and multiple-testing adjustments. The first three seasons also informed the original penalty choice. The final season has been inspected repeatedly. Reserve future dates for confirmation.

### Additional experiments run for this plan

Added one group at a time to the same rolling fits. Results below are the number of seasons with lower log loss out of four. These are exploratory screens. History-based features use only the earlier eligible games in the archive, which omits some games.

| Input group | Moneyline | Totals | Next action |
|---|---:|---:|---|
| Opponent-adjusted Elo rating | 3/4 | — | Retest with a complete results stream. Average improvement was just 0.0000043 log loss. |
| Rebounds per missed field goal and defensive boards per possession | 3/4 | 2/4 | Replace proxies with matched opponent rebound opportunities and test against the existing feature. |
| Last 10 margins and results versus market expectations | 2/4 | — | Split margin from surprise. The group lost 11.6 units on 40 picks across all four seasons. |
| Recent combined scoring and deviations from totals | — | 1/4 | Defer unadjusted streaks. Revisit after opponent and pace adjustment. |
| Shooting mix, two-point and free-throw efficiency or shot-mix interaction | 1/4 | 2/4 | Separate shot location from conversion rates and shrink small samples. |
| Assists per make, steal and block rates | 0/4 | 2/4 | Defer raw team aggregates. Test role changes instead. |
| Book margin, with side and slope terms for winners | 2/4 | 1/4 | Use first as a market-quality diagnostic. |
| Early-season sample size and interactions | 0/4 | 0/4 | Replace with roster continuity and season priors. |
| May/June indicator and favorite interaction for winners | 2/4 | 1/4 | Use actual competition phase and series context. |
| Posted total and favorite interaction | 1/4 | — | Defer until synchronized spread and moneyline quotes are available. |
| Team scoring and conceded points per estimated possession | — | 2/4 | Improve with opponent-adjusted attack and defense. |

## 3. Build sequence

PR 527 implements the first collection and replay tools for 01 and 02 in parallel. The coverage pilot and downstream experiments are still open. Keep all new collectors optional and separate from live decisions. Use built-in sources only. Preserve raw evidence, report gaps and stop a dependent experiment when its inputs are unavailable.

### 01 · Capture every price we can actually compare

**Why first.** The current [odds importer](../src/Process-Data/Get_Odds_Data.py) retains a single historical price pair per game. Running it for another book does not create a second history. The [paper ledger](../src/forecast/paper.py) retains only the first observation for each book, game and model. Neither supports replaying a line move. All 1,306 prior-season price pairs lack book identifiers in the evaluation output.

- Extend the [built-in provider](../src/DataProviders/SbrOddsProvider.py) to fan one response out across supported books. Store a separate append-only observations database outside version control. Never replace game finals with price snapshots.
- Create `events(game_id, season, phase, home_id, away_id, venue_id, scheduled_tip_utc, status)`, retaining schedule revisions. Map provider IDs, preserve home/away order, and explicitly link postponements.
- Create `quotes(game_id, book, market, period, side, line, american_price, provider_time, received_at, source_hash, status)`. Capture both sides of moneylines, spread and total lines **and** both prices. Keep missing provider time null. Retain raw responses where permitted, request outcome and parser version. Separate empty slates from provider failures.
- Proposed sampling windows are 24 hours, 6 hours, 90, 30, 10 and 2 minutes before tip, plus the first observable quote after a status change when supported. Batch by slate and respect feed limits. Log actual availability and never carry a suspended or stale quote forward. The last usable pre-tip quote is a closing benchmark only.
- Record every game and decision, including passes with reason codes. Keep quote history separate from the single hypothetical ticket per game, market and policy. Log selected and alternative book prices, quote age, model and policy versions, status of lineups, assumed delay, rechecked price and final or void.

**Acceptance.** Replay a slate at two cutoffs with one price change, late news, a duplicate response, a suspended market and a rescheduled game. Repeating ingestion cannot create duplicate bets. Future changes cannot alter earlier outputs. A daily coverage report reconciles scheduled games, final scores, two-sided quotes, distinct books and complete decision windows. For a first feasibility pilot, target at least three eligible simultaneous books for 80% of scheduled games at 30 minutes over 14 slates. If unsupported, publish the shortfall and keep the single-book control.

### 02 · Recover point-in-time player information

The deployed models use no player table. The earlier `2026/major` branch has reusable code in `src/Players/{identity,ingest,store,reports,features}.py`. Its local LFS archive contains 467,372 player-game rows over 18,109 games, all labeled ESPN. **Keep that archive out of training under the built-in-only constraint.** Its injury snapshots cover only nine game dates and lineups and rosters only three each. Do not substitute postgame starters or DNP flags for pregame information.

- Port the existing NBA game-log, report and lineup adapters in isolation with fixtures. Verify the current response shape before enabling them. Keep external archive fallback disabled. Record unsupported dates. Check the [official NBA injury report](https://www.nba.com/players/injury-report) for format changes.
- Add stable player and team IDs, source crosswalks, effective roster intervals, trades, two-way assignments, availability and report revisions. Preserve separate published, fetched and effective times. Historical publications recovered later belong in a separately labeled research view. Live replay requires receipt before the decision, publication before it when available, and decision before tip.
- Collect minutes, starts, active/DNP reason, points, shot attempts and makes by type, free throws, assists, turnovers, both rebound types, steals, blocks, fouls, plus/minus, opponent, location, overtime and final status. Separate playing zero minutes from missing data. Use games where all required fields are verified. Never infer status from a missing row.
- Capture status transitions, reason, explicit minutes limits, projected versus confirmed starters and team-level completeness. Keep missing reports unknown. Never assume a questionable player plays half a game.

**Acceptance.** Check one row per player and game, two teams, team scoring reconciliation, 240 regulation player-minutes per team plus 25 per overtime within feed rounding, and starter counts when available. Quarantine unmatched IDs and invalid rotations. A same-game box-score mutation or a late report must leave earlier features unchanged.

### 03 · Compare prices independently of the target sportsbook

Build `src/forecast/consensus.py` and a time-bounded replay command. For each eligible target book and decision time, remove the margin from each other book separately and take the median fair probability from at least two independent, fresh peers. Exclude the target from its own reference. Match market, period, line and settlement rules exactly. Compare multiplicative margin removal with a separately validated alternative in extreme price bands.

Score four controls on the same games and timestamps. Use the original same-book model, peer consensus alone, peer consensus plus existing features, and a frozen lower-penalty challenger. Separate the value of a better price from a changed probability by holding each fixed in turn. Do not pool duplicate picks across books or time windows.

**Example.** At a fixed 55% win estimate, −125 gives −1.0% expected return and −110 gives +5.0%. Only count the improvement if that price was observable at decision time and remained available at the simulated fill. A hypothetical best price from later in the day cannot be used.

**Acceptance.** A target-only price change leaves its peer forecast fixed. A single outlying or stale book cannot drive a decision. Recheck at the next observation after a predeclared delay. Track how many signals disappeared and how much the price deteriorated. Record closing-line value as filled decimal payout × closing peer fair probability − 1 for the identical side and terms. Treat it as a diagnostic, never as realized profit.

### 04 · Estimate who plays, minutes and replacement quality

| Deliverable | Inputs and construction | Test |
|---|---|---|
| Probability of playing | Status, time to tip, changes in designation, recent absence length, prior workload and roster eligibility | Brier score and calibration by designation and time window against observed play rates |
| Minutes if active | Prior 5/10/20 games, starts, bench role, return from absence, recent trades, rest, rotation depth and verified restrictions | Minutes MAE versus recent active-game median. Evaluate injured, traded and bench players separately. |
| Coherent rotations | Draw active, limited and out scenarios. Allocate exactly 240 regulation minutes using realistic caps and replacement roles. Model linked absences together. | Projected minutes sum, starter changes, top-eight minutes error and unmet replacement minutes |
| Player value | Start with shrunk per-possession production, efficiency, usage proxy and creation. If verified substitution data exists, fit ridge-adjusted offensive and defensive impact on lineup stints with opponent controls. | Evaluate on future stints or games. Compare with a simple missing-minutes baseline. |
| Change in team strength | Compare today's minute-weighted rotation to the rotation already embedded in recent form. Reassign a missing starter's minutes to actual backups. Include uncertainty across scenarios. | Same core model with and without the change, scored on identical games and at identical prices |

**First player hypothesis.** A late change in availability may matter most when a high-impact player has a weak replacement and only part of the market has adjusted. Track the change in projected margin since the last report and the concurrent change in peer probability. Compare before and after the announcement. An older NBA study found that opening-line biases associated with absences dissipated by the close in its sample. This motivates timing tests and does not establish an edge today. [Player absence and betting lines in the NBA](https://www.sciencedirect.com/science/article/pii/S1544612315000227).

### 05 · Test the next feature families in this order

| Priority | Feature family | Build from | Hypothesis and control |
|---|---|---|---|
| A | Dynamic opponent strength | Complete game log independent of book coverage. Update Elo and separate attack, defense and pace ratings after finals, with season regression and schedule adjustment. | Compare to cumulative stats and simple Elo. Require stability across early season and playoffs. |
| A | Fatigue and travel | Previous venue, local time, elapsed hours, distance, time zones, home/road sequence, three games in four nights, overtime, recent minutes of projected rotation. | Compare to rest days and back-to-backs. Treat travel as estimated and quarantine neutral-site ambiguities. |
| A | Possession and rebounding matchups | Verified team and opponent rebounds, misses, second-chance scoring and available lineups. Match offensive rebound share to opposing defensive strength. | Compare with current offensive rebounds per estimated possession. Check longshot calibration and sensitivity to this feature. |
| A | Market state | Cross-book disagreement, price dispersion, margin, time since move, direction and size of moves, spread vs. moneyline consistency, news since last move. | Compare peer-only vs. peer plus market state. Require pre-tip receipt and a realistic fill. |
| B | Shot quality and variance | Where available, rim, corner three and midrange attempts, expected conversion, opponent shot allowance, free-throw and foul rates. | Split shooting luck from sustainable shot quality. Model variance for totals and underdogs. |
| B | Rotation continuity | Share of minutes returning, shared minutes of projected starters and bench units, lineup changes, new teammate overlap and creator depth. | Test against simple returning minutes. Shrink small lineup samples heavily. |
| B | Competition context | Season type, play-in, series game, last meeting within a series, standings as of decision, schedule density and neutral venue. | Replace month flags. Never use final seeding, eventual elimination or end-of-season records. |
| C | Possession-level style | Transition frequency, live-ball turnovers, half-court efficiency, offensive rebound concessions, late fouling and verified substitutions. | Defer until play-by-play reconciles to final scores and minutes. Test individual interactions before a larger model. |

Travel direction and sequence warrant testing based on [NBA back-to-back research](https://pubmed.ncbi.nlm.nih.gov/34170248/). Published associations do not imply betting profit. Use the [NBA statistics glossary](https://www.nba.com/stats/help/glossary) to distinguish possession proxies from opportunity-based rates. The current spread archive changes sign conventions across seasons and contains nonnumeric and implausible values. Validate by season before fitting spread or cross-market models. Do not infer missing signs from results.

### 06 · Compare models and markets only after the data contracts pass

1. Keep no-vig, existing forecast and team-only logistic baselines. Test market corrections using ridge logistic regression and a shallow boosted-tree alternative. Include nonlinear favorite calibration and a joint removal test for correlated features.
2. Predict point margin and total jointly with conditional uncertainty. Begin with a simple margin residual and empirical residual distribution. Compare quantile or distributional models for pace and scoring. Evaluate moneyline probabilities, spread cover probabilities and totals with explicit pushes and overtime rules.
3. Blend only predictions generated out of fold. Reserve later disjoint dates for calibration. Consider a neural rotation encoder only after it beats the simple minutes-weighted model on the same inputs.
4. Test spreads and totals in separate paper ledgers only where both prices and exact lines exist. A push returns the stake. Defer player props until the supported feed supplies timed, matched offers and void rules.

## 4. Decision protocol and release criteria

These are proposed engineering gates. They are not empirical guarantees or a recommendation to stake money.

- **Freeze before each test.** Register model hash, training cutoff, eligible books, markets, timestamp windows, pricing method, cost and delay assumptions, probability bands, decision rule and review date. Keep feature selection, calibration and policy tuning inside earlier folds. Group by game and game day. Compare identical coverage and report exclusions separately.
- **Evaluate the full decision process.** Count scheduled → priced → multi-book → fresh → qualifying → still available → settled. Show independent games, bets, wins, units, ROI, drawdown, price improvement and closing-line value. Report paired log loss and Brier score, calibration by price band and home/away splits. Include no-bet and same-book baselines.
- **Stress-test profits.** Reprice delayed fills, remove the largest winner, drop one book or month at a time and split favorites, underdogs and extreme longshots. Bootstrap dates or weeks together, including simultaneous exposures. Require enough independent time blocks and show uncertainty. Multiple scans of one game are one opportunity under a policy.
- **Run prospective paper tests.** Start with one unit per independent game, no compounding, no automated wagering. Use the first 14 slates to verify feed coverage, then freeze a 30-slate operational pilot. Report at the scheduled checkpoint regardless of results. Estimate the further sample needed from observed variance and a prespecified minimum economically useful return. A calendar deadline or a handful of wins cannot establish profitability.
- **Promotion requires evidence.** Require clean time-cutoff tests, sustainable availability, stable calibration on selected prices, positive net return after simulated execution with a predeclared confidence bound above zero, favorable closing-price comparisons, and robustness across periods and books. If evidence is inconclusive, stay in paper mode. Retire policies that depend on one outlier. Review loss limits, aggregate exposure and rollback separately before any future live decision.

## 5. Implementation status and next review

- **01 implemented for collection.** The [multi-book archive](../src/markets) and [joint capture command](../src/forecast/capture.py) retain the returned scoreboard, scheduled and missing games, quote history, per-window coverage and one delayed paper ticket per game and policy. Provider timestamps and suspensions remain unverified when the scraper omits them. The [scheduler](../src/forecast/scheduler.py) automates all six windows, news checks, delayed price checks and finals. The [fixed pilot](../src/forecast/pilot.py) includes unobserved dates in the denominator. The first local cohort runs December 26, 2026 through January 8, 2027. Its initial schedule has 112 games, so at least 90 need three eligible books at 30 minutes. Seven 24-hour cutoffs had already passed at registration. The coverage gate is still open.
- **02 implemented for collection.** The [NBA adapters](../src/Players) preserve report revisions, projected and confirmed lineups, partial rosters and separately validated player history. Missing player identifiers, incomplete rosters, unavailable transactions, starter labels and DNP reasons still need measurement. No player inputs have been promoted.
- **Next review.** Collect 14 prospective slates and report missingness by book, time and team, including days without responses. Inspect quote changes around status revisions and count signals surviving a delayed recheck. If coverage is sufficient, start 03 with a target-excluded consensus. Continue 04 only with pregame evidence and verified earlier player logs.
