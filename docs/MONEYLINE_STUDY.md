# Player and schedule moneyline study

## Decision recorded before running the new evaluation

Development covers the four seasons starting in 2021 through 2024. The first pass used expanding logistic fits anchored to the market, point-margin corrections and feature-group removal. The second tried shallow boosted trees, an equal blend and a smaller logistic specification after examining development results. Candidate policies compared 2% and 5% expected return thresholds with no odds cap or a +400 maximum. The search makes development performance optimistic.

The primary candidate for the later dates is **Compact**, a home-win logistic correction to no-vig market log odds with penalty 500. Relative to the combined feature list, remove the book-margin and rotation-continuity groups. This candidate made the most development units among the model and policy combinations and had positive stressed results in each of four development blocks. The extra stability is a reason to test it. It cannot establish future profitability.

Use one unit per game, the higher of the two expected moneyline returns, a minimum expected return of 2% at the posted price, and a maximum winning payout of four units excluding stake. Apply a 1% reduction to winning profit as a sensitivity test. Keep losses at one unit. Exclude no teams, days or seasons based on results. Track the no-vig market and existing 2% uncapped control. Publish other candidates as comparisons without selecting a replacement using the later results.

Evaluate 2025–26, then 2026–27 to the end of the available dataset. Refit at each October boundary using only earlier dates. Use the pooled stressed return, season breakdowns, bets, drawdown, loss of the biggest winner, log loss and game-date resampling. These two blocks were previously inspected for other research. Their prices have no verified pregame timing. Treat them as retrospective tests. No deployed model changes or real-money actions.

## Results through December 25, 2026

**Keep the three-way blend as a local research candidate.** It earned 9.86 simulated units on 212 bets across 1,380 later games. The primary Compact candidate lost 10.24 units. The blend was one of several comparisons and the later games have been inspected repeatedly. The prices lack verified pregame timestamps. These tests cannot establish an executable advantage.

### What changed between runs

The first pass used the archived rest fields. Compact earned 92.48 units in development and lost 13.26 later. The blend earned 5.87 later. An audit then found both teams marked as playing on consecutive days in 66.4% of the 2023–24 sample. Rebuilding intervals from distinct prior appearances in verified NBA boxes and the historical game and odds tables reduced this to 4.5%. At least one capped rest input changed for 13,244 games. The study uses up to seven calendar days and caps model inputs at four. The tables below use this correction, including for the refitted control. Both versions remain reproducible. Later results informed neither the rest calculation nor the hyperparameter rankings.

The built-in NBA importer added 354,881 earlier player rows. The local archive now has 393,357 player-game rows, 1,845 players and 18,516 verified games since October 30, 2012. Twelve games remain quarantined. There are 17,854 eligible games with paired moneylines, including 16,936 with usable projections for both rotations. Ten score or margin discrepancies were corrected in memory using verified player point sums. None changed the winner. Historical team snapshots can lag, and the full repository audit still flags malformed old odds, team snapshots and same-day inputs in older derived tables. No game flagged by the targeted audit matched an eligible game key. Every selected snapshot strictly predates its game.

A season block runs from October 1 through September 30, even in the disrupted 2020 calendar. The 2016–20 blocks are an earlier stress check. Development used 5,153 games in the 2021–24 blocks. The later sample includes 1,306 games in 2025–26 and only 74 from December 15–25, 2026. The built-in odds source did not recover the earlier part of 2026–27. The current season has 454 official player-log games. Those extra games help construct histories but supply no missing prices.

### Moneyline results

All returns below include the 1% haircut on winning profit. The original control uses the 2% threshold without a cap. The other strategies use the +400 cap. The three-way blend averages the probabilities of Situation, Combined and Compact with penalty 500. Situation uses team, market, schedule, travel, opponent-adjusted margin and matchup inputs. Combined adds pricing, variance, recent results and rotation inputs. The separate four-family blend averages the winners from the hyperparameter search.

| Later comparison | Bets | Wins | Units | ROI | Log loss ↓ |
|---|---:|---:|---:|---:|---:|
| No-vig market | 0 | 0 | 0.00 | — | 0.57825 |
| Control | 1 | 0 | −1.00 | −100% | 0.57853 |
| Compact, original selection | 262 | 92 | −10.24 | −3.91% | 0.57889 |
| Three-way blend | 212 | 79 | +9.86 | +4.65% | 0.57875 |
| Adaptive annual selection | 251 | 89 | −7.20 | −2.87% | 0.57900 |
| Neural network, nn-n32x12 | 115 | 35 | −2.52 | −2.19% | 0.57884 |
| XGBoost, xgb-4 | 214 | 66 | −10.27 | −4.80% | 0.57974 |
| ExtraTrees, extra-4 | 30 | 8 | +3.66 | +12.20% | 0.57899 |
| Logistic ridge, penalty 2,000 | 143 | 50 | +5.98 | +4.18% | 0.57870 |
| Four-family blend | 79 | 21 | −4.95 | −6.26% | 0.57893 |

The three-way blend earned 14.24 on 204 bets in 2025–26, then lost 4.38 on eight bets in the December sample. The later 95% ROI interval spans **−14.61% to +24.36%**. Maximum drawdown was 21.62 units. Removing the best win leaves +5.90 units. With the same decisions and a 5% payout haircut the result is +4.09 units, falling to −3.12 at 10%. The no-vig market still scored better on log loss. ExtraTrees would lose 0.30 units without its best win.

Across all 11 blocks, including development, the three-way blend earned 109.37 units on 2,223 bets, with six positive blocks, 48.20 units of drawdown and an ROI interval of −1.24% to +11.30%. The best block contributed 67.06 units. Earlier, development and later returns were +17.37, +82.13 and +9.86. This longer record includes selection data. ROI intervals resample active game dates 5,000 times, holding predictions fixed. Drawdowns use date then team order within each date. These intervals omit retraining, selection and correlations across dates.

### Neural, tree and linear searches

Each market had 22 configurations, four expanding development folds and two later refits per family winner. That is 192 fits across the two searches before diagnostics. Every fit uses only prior blocks, with no early stopping on evaluation games. The search uses 47 moneyline and 39 totals inputs. The neural and boosted models learn a correction to the market logit for sides and a zero logit for totals. ExtraTrees fits probability residuals with shrinkage.

- Six Keras networks varied width, depth, L2, dropout, learning rate and epochs. The moneyline winner used 32 and 12 hidden units, 25% dropout, L2 of 0.002, learning rate 0.003 and 24 full-batch updates. It earned 49.13 development units.
- Eight XGBoost settings varied depth, learning rate, rounds, minimum child weight, regularization, row and feature sampling. The moneyline winner used depth 2, 75 rounds, learning rate 0.05, minimum child weight 50, L2 of 50 and 80% row and column sampling. It earned 34.74 development units.
- Four ExtraTrees configurations and four logistic ridge penalties provided comparisons. Within each family, rank moneyline configurations with at least 100 development bets and log loss within 0.002 of the market or better by units excluding their best year. Break ties by log loss and key. Fall back to minimum log loss if none qualify. This rule can still select a losing candidate. The separate adaptive comparison chooses among seven fixed models using the last three to four blocks, removing the best and penalizing the worst loss. It can pass an entire block.

**Totals** used 5,109 non-push development games and selected by log loss alone. On 1,380 later games XGBoost (xgb-6) scored 0.69281, versus 0.69315 for 50/50, 0.69405 for the 8-unit neural net, 0.69339 for ExtraTrees and 0.69365 for ridge. Only 74 had both over and under prices. XGBoost placed one simulated bet and lost it. The neural net placed none. No prices were imputed. Profitability for this market remains unresolved.

### Which inputs mattered

For the three-way blend, refitting without schedule density reduced later simulated return by 2.30 units per 100 **games**. Removing projected player production cost 1.21 units per 100 games. Travel detracted 0.69. Schedule density and player production also ranked first and second by improvement in log loss, with both loss intervals crossing zero. These effects depend on the other inputs, threshold and time period. They are neither additive nor adjusted for multiple comparisons. The model heat map reports each family's own results, including negative effects.

- Projected minutes and role changes follow the idea of weighting player performance by expected playing time. [Dunks & Threes methodology](https://dunksandthrees.com/about/epm) describes how availability informs that process. Here, minutes come from the last three rotations compared with up to ten older ones. Production uses season-to-date player rates shrunk toward the league and a separate noisy plus/minus proxy. No commercial EPM values, target-game rosters or inferred injury labels enter training.
- Schedule congestion and road games reflect situations tracked by [Steve Makinen at VSiN](https://vsin.com/nba/steve-makinens-nba-betting-trends-and-best-bets-for-friday-december-26/). The distance and direction proxies draw on [published NBA travel research](https://pubmed.ncbi.nlm.nih.gov/34170248/). Home cities approximate venues, with exceptions for the bubble and Tampa. Flight paths are unknown.
- Market comparisons and the need for status updates follow [Action Network's projection discussion](https://www.actionnetwork.com/nba/projections). Reporting calibration alongside accuracy follows [Walsh and Joshi](https://arxiv.org/abs/2303.06021). These sources motivated the experiments. The results here come from the local archive.

### Next test

Freeze the three-way blend and ridge comparison before collecting a new sample. Prioritize simultaneous pre-tip quotes, actual player availability, replacement minutes and confirmed starters. Evaluate the offered price against the other books' median no-vig probability, excluding the target book. Record decision and receipt times and compare with the later closing price. Keep missing statuses unknown. Test lineup adjustments against the frozen models on identical dates. No collectors were scheduled for this study.

In a separate postgame archive from the built-in scraper, 75 finals had eight paired books. The best payout beat the median on 149 of 150 sides, with a median difference of 0.039 units per winning unit risked. Twenty-one sides had at least 2% estimated return against peer prices. These closed prices could be stale or asynchronous. They contributed no picks or profits to the backtest.

## Reproduce locally

Use Python 3.11 and the full dependencies from the repository root. The existing pregame and odds databases are required. Skip the two network commands if the player archive is already populated. They use the built-in NBA importer. A partial import returns a nonzero status and retains valid games. Review any quarantine before continuing.

```bash
python -m pip install -r requirements.txt
python scripts/backfill_player_logs.py --first-year 2012 --last-year 2025
python -m src.Players.ingest --season 2026-27
```

The remaining model runs are offline. The study ends before December 26, 2026. The fixed cutoff does not prevent provider revisions on later downloads. The model heat map verifies that refits match the saved full-model forecasts before comparing feature groups.

```bash
python scripts/player_study.py
python scripts/tune_forecasts.py --task both
python scripts/model_heatmap.py --show
python -m unittest discover -s Tests -v
```

Open `Data/Backtests/player-study/heatmap.html` for the six-block moneyline comparisons and `model-heatmap.html` for later neural, XGBoost and blend results. Omit `--show` on headless systems. The first two scripts also accept `--legacy-rest` for the original inputs, defaulting to the separate `legacy-study` directory.

- `models.csv`, `development-grid.csv`, `adaptive.csv`, `decisions.csv` and `blend-stress.csv` cover the policy comparisons. The dates, price and model columns identify each simulated decision.
- `moneyline/` and `total/` contain every development configuration, yearly scores, locked selections, later probabilities, simulated decisions at available prices and the saved evaluation fits. Each model directory includes the ordered inputs and training cutoff. Keras and tree reloads are checked against in-memory probabilities.
- `inputs.json` records group membership and the moneyline input fingerprint. `rest-audit.csv` and `score-audit.csv` retain the original and reconstructed values. The two effects CSVs supply the heat-map values.
- For the separate price comparison, the built-in collector can archive one Eastern day at a time with `python -m src.markets collect --day 2026-12-25 --db Data/Backtests/research/late-prices.sqlite`. The original archive covered December 15–25. The provider may drop past boards. Run `python scripts/price_audit.py --db Data/Backtests/research/late-prices.sqlite --out Data/Backtests/player-study/dispersion.csv` on a saved archive.

All generated models, backtests and observation databases stay local. No file in the deployed model bundle is replaced.
