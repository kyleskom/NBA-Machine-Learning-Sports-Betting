# Phase 3 · New York moneyline capture

**Can we observe the same NBA game at three sportsbooks 30 minutes before tip? Can we independently confirm a DraftKings offer in New York?** These are separate measurements. The first is a coverage test. The second needs a jurisdiction, matching terms and a fresh observation. Neither establishes a fill or a return. Real-money output stays **PASS**.

The worker records full-game pregame moneylines only. It does not change the trained models, register a new model trial, issue tickets, submit bets, or settle prices. Keep the original [scheduler and pilot](CAPTURE.md) separate. Its historical receipts, the frozen 110-game model trial and the Phase 1 and 2 data are untouched.

## What we know so far

- At 2026-12-27 05:58:53 UTC, the existing local pilot covered December 26 through January 8. Of 112 scheduled games, eight had reached their 30-minute cutoff. One had an attempted capture in the window. Zero had usable moneylines and zero had three books. Only one of 14 slates had finished. The final threshold is **90 games**. Run `python -m src.forecast.scheduler status` for the original pilot on the collecting machine.
- The original receipts included untimed DraftKings pairs and open prices received after tip. They cannot be imported as verified pregame observations. The new archive starts empty. No provider keys were available for this implementation, so live response shape, coverage, latency and availability in New York remain unmeasured.
- In an **offline simulation** on the December 27 calendar, 12 games shared six distinct start times. One synthetic HTTP 503 cost two games their scheduled review. A restart did not repeat the debit and a late response did not repair the missed cutoff. Of 25 attempted board polls, 24 succeeded. Ten games had three US reference books, zero had verified NY coverage and all 12 reviews returned PASS. This is a regression test, never evidence of actual prices.

## Run locally

Use Python 3.11 from the repository root with `requirements-forecast.txt`. These commands use no keys, network or provider credits.

```bash
python -m src.markets.ny_worker budget
python -m src.markets.ny_worker board
python -m src.markets.ny_worker coverage --day 2026-12-27
python -m src.markets.ny_worker coverage --day 2026-12-26 --fourteen-slates
python -m src.markets.ny_worker board --day 2026-12-27 --as-of 2026-12-27T23:30:00Z
python -m flask --app Flask.app run --host 127.0.0.1
```

Open [the local board](http://127.0.0.1:5000/ny) directly. Refresh reads SQLite only. The ordinary forecast page uses its existing providers. The private route checks the client and host and rejects forwarded requests. Keep it off public proxies. These checks do not authenticate a proxy that rewrites the client, host and forwarding headers.

### Optional free collection

Use a dedicated **free** account per selected provider, with no paid subscription or automatic upgrade. Put the free key in the worker's environment as `PROPLINE_API_KEY` or `THE_ODDS_API_KEY`. Do not put keys in arguments, Git or logs. The first request depends on the operator's free-account confirmation. Response headers can only verify the apparent quota after that request. Keys are never needed for the offline commands.

```bash
# One whole-board request to test a dedicated free key
python -m src.markets.ny_worker poll --provider propline --free-only

# Foreground monitoring with both free services. Stop with Ctrl+C.
python -m src.markets.ny_worker run --provider propline --provider the_odds_api --free-only --mixed
```

Each provider is optional. DraftKings is the only account enabled by default. Append e.g. `--enable FanDuel` only for a book you can actually use. This affects new receipts only and cannot promote a US reference to NY. Missing credentials or permissions cause local gaps. No job is installed and there are no automatic retries, redirects, scrape fallbacks, paid endpoints or external alerts.

A missing or inconsistent free quota on HTTP 200 or an authentication rejection blocks the provider across restarts. Check the provider dashboard, correct the key and confirm it is still free before clearing that stop.

```bash
python -m src.markets.ny_worker unblock --provider propline --free-only
```

This command never resets credits. A 429 closes the current budget period. A reserved attempt survives a crash. A larger charge or wire response than reserved stops further calls for that period. Failed, empty and cached boards remain visible gaps. The one-off command exits nonzero for a failed poll. A second request in the same provider/minute slot is skipped.

## Book coverage and provenance

These are candidates on the configured free requests. Availability varies by game. See the [PropLine books and fields](https://prop-line.com/docs), [The Odds API bookmaker list](https://the-odds-api.com/sports-odds-data/bookmaker-apis.html) and [current odds guide](https://the-odds-api.com/liveapi/guides/v4/).

| Sportsbook | PropLine | The Odds API | Role |
|---|---|---|---|
| DraftKings | US | US | Target, displayed first |
| FanDuel | US | US | Comparison |
| BetMGM | NJ, reject | US | Comparison |
| Caesars | Excluded | Excluded | Listed for visibility, no free quotes here |
| Fanatics | US | Excluded | Comparison |
| BetRivers | US | US | Comparison |
| theScore Bet | Ontario, reject | US via `espnbet` | Comparison |
| Bally Bet | US | US | Comparison |

**Neither configured adapter establishes a New York offer or its complete settlement terms.** The worker preserves provider book and selection identifiers where available. It never translates a brand name, generic US region or account setting into proof of NY pricing. The Odds API can return a price without an explicit open status. Such displays carry `status_unverified` and do not count toward the three-book target. PropLine needs a pregame signal, an unsuspended market and both selections present in the latest delivery. A missing field can therefore reduce measured coverage.

New requests are limited to sources marked free for archiving and paper use in the [source register](data-sources.json). Recheck the [PropLine terms](https://prop-line.com/terms) and [The Odds API terms](https://the-odds-api.com/terms-and-conditions.html) before expanding use. Keep receipts, output and local displays private. The bundled season CSV supplies team names, fixture IDs and planned times for a local diagnostic. Its provenance remains unverified. Ignore score columns and keep the calendar out of training and return claims.

## Timing and cost

The first receipt freezes each Eastern slate. Record the start date before evaluating 14 slates. Use that same date for every report, including after outages. Scheduled polls start in the minute before the cutoff at T−30 and T−2. Only receipts available by the cutoff count. Concurrent games share a board. An unresolved team, changed tip, reversed sides or ambiguous game stays in the denominator.

From 9 a.m. Eastern until the last tip, PropLine polls each minute. The recommended `--mixed` option uses five-minute intervals except within 90 minutes of a tip. The Odds API also schedules 10 a.m. and 3 p.m. Eastern snapshots. The budgeting replay uses the January 2027 calendar with 236 games and 162 distinct tips. Quotas apply to UTC days and an assumed UTC billing month. Lower provider balances always constrain local estimates.

| PropLine schedule | January requests | Peak per UTC day | Days over 1,000 |
|---|---:|---:|---:|
| Every minute | 23,760 | 840 | 0 |
| Mixed | 12,576 | 600 | 0 |
| Every 30 seconds near tip, simulation only | 22,356 | 1,170 | 3 |

The [PropLine free limits](https://prop-line.com/pricing) are 1,000 requests and 5 GB per UTC day. Each call reserves 5 MB. The mixed peak reserves at most 3 GB before reconciliation. The worker separately bounds compressed and decoded bodies. The [Odds API free allowance](https://the-odds-api.com/) is 500 monthly credits. One moneyline market for up to ten named books costs one credit under the [quota rules](https://the-odds-api.com/liveapi/guides/v4/). January budgets 162 reviews, 162 later snapshots and 62 daytime boards, or 386 credits. Holding back 60 rechecks and 32 score credits leaves 22 for contingencies. These reserves do not trigger score requests or additional rechecks. A regular observation can itself confirm an earlier display.

## Interpret a report

- `counts.scheduled` includes missed games. `due` counts elapsed T−30 cutoffs. `three_books` requires three distinct, current, two-sided books with known open status. Two feeds carrying DraftKings count once. `required` rounds 80% up over the entire sample. `target_met` remains null until all review cutoffs have passed. A daily report describes one slate. The 14-slate report aggregates game counts without averaging daily rates or importing the legacy pilot.
- `draftkings_ny` requires a comparable NY moneyline. `target_plus_three` requires enabled DraftKings plus three distinct comparable peer brands. This excludes the target from its peers. Shared ownership or feed dependencies may still correlate prices. `rechecked` requires the same accessible DraftKings pair independently reconfirmed. `benchmark` counts comparable DraftKings observations at both cutoffs. Closing returns and peer forecasts are deferred to Phase 4.
- `us_overlap` compares both sides of fresh US displays for the same sportsbook, game and cutoff across providers. It includes uncertain status for diagnostics. `reasons` counts one selected outcome per book and game. The daily provider diagnostics distinguish polls, changes, first qualifying rechecks and same-price results, including references. Latency is request to receipt in milliseconds. The maximum absolute HTTP Date offset from the request midpoint is approximate and may include proxy or server effects.
- The maximum source age is 120 seconds. A recheck needs a later source observation at least 30 seconds after the original local display, on the same provider, event, book, sides, region, rules and period. The older leg controls when both have clocks. A suspension, outage, changed identity, contradictory NY pair or intervening price move breaks continuity. The first qualifying worse price remains recorded. No substitution of one provider's home price and another's away price is allowed.
- The worker writes JSON to the terminal for DraftKings displays, updates, withdrawals and scheduled reviews. A missed review is recorded as missed after one minute and never emitted as a fresh alert. A display is not a receipt of a bet. There is no execution or model-delivery latency measurement in this price-only stage.

Keep one private `Data/ny_prices.sqlite` per installation, including its budget history. It is ignored by Git. The `polls` table contains normalized observations, response hashes, selected headers and UTC times. `slates`, `slots`, `notices`, `blocked` and `free_reservations` preserve scheduling, stops and accounting. Do not clear the database to recover quota. A polling gap cannot be repaired by historical data.

## Checks before the next phase

```bash
python -m src.forecast.baseline check
python -m unittest discover -s Tests -v
```

1. On a dedicated free key, inspect the first board's actual quota headers, region, status and both source times. Stop on unsupported fields or changed terms. Keep the original trial running independently.
2. Choose the first full prospective slate before polling. Run the mixed schedule through 14 scheduled dates and preserve every missed fixture. Review the 14-slate totals and daily reasons, latency and matched provider disagreements.
3. If three-book coverage falls below 80%, investigate missed polls, tip changes, ambiguous teams and missing status separately. Even a pass on that target leaves NY execution unverified. Require a permitted free source that proves local rules, timestamps and availability before testing simulated returns. No profitability conclusion follows from these checks.
