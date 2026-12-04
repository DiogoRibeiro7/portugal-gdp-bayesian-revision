# Two populations, one country

**What Portugal's 2025 GDP-per-capita revision does and does not mean.**

On 22 June 2026, Statistics Portugal (INE) published its *Estimativas de População Residente*
for 2025: **11,424,031** residents, on a new fully administrative basis, with 2021–2024 revised
by the same method. A widely shared inference followed: more people dividing the same output
means GDP per capita must fall, from a preliminary **81.3%** of the EU average to **77%**.

Testing that needs one question answered first, and it is a question of fact:

> **Which population is the published GDP-per-capita index actually divided by?**

## The finding

Portugal has two official population figures for 2025, and they differ by 5.6%:

| series | 2025 | what it is |
| --- | --- | --- |
| Eurostat `demo_gind` / INE | 11,405,627 | revised demographic estimate |
| Eurostat `nama_10_pe` (POP_NC) | **10,804,160** | **national-accounts population** |

Every published per-capita national-accounts figure divides by the second. The accounts have
not been rebenchmarked onto the revision — they could not have been, since the 2025 accounts
were compiled before INE published it in June 2026.

This is recoverable from published data without assuming anything, because Eurostat publishes
GDP per capita in euro directly:

```text
population inside the index = GDP / GDP per capita in euro
                            = 306,749.6 M€ / 28,390 €
                            = 10,804,847        ← matches nama_10_pe to 0.006%
```

**So the denominator correction is owed.** Substituting the revised resident population and
holding GDP fixed takes the 2025 index from 81.4 to **77.2**. The article's arithmetic is right
and its 1.056 correction factor is close to the true ratio between the two bases.

### But holding GDP fixed is an assumption

The two bases differ *because* the accounts have not absorbed some **601,467 residents**. At
INE's observed migrant age structure (86.1% aged 15–64) and the OECD foreign-born employment
rate (76.5%), those residents imply about **396,000 workers**. A denominator-only correction
assumes measured GDP already captures all of their output. That assumption deserves a name:

> **Statistical capture** (φ) — the share of the uncounted residents' output the national
> accounts already record.

| φ | meaning | 2025 index |
| --- | --- | --- |
| 1.0 | accounts already record all of it | **77.2** ← the article's claim |
| 0.0 | accounts recorded none of it | **81.7** |
| — | published index, on the accounts population | 81.4 |

### The data cannot measure φ

This is the least comfortable finding, and it took three attempts to reach.

National-accounts employment has grown faster than the national-accounts population base
(48.1% → 50.0% of it between 2019 and 2025), which looks like the accounts absorbing uncounted
workers. Two things kill that reading:

- **The employment count shares the blind spot.** It is grossed up on the *same*
  un-rebenchmarked population. If ~600,000 residents sit outside that benchmark, their work sits
  outside the count by construction — so the ratio says nothing about what is in the blind spot.
- **Employment rates rose across Europe.** Portugal's +4.1pp since 2019 is +1.2pp against the
  EU27, +0.4pp against Spain and **−1.1pp against Ireland** — the two best comparators being
  countries that also absorbed large migration inflows. There is no consistent excess.

An earlier version of this project reported a capture range of 0.24–0.64 derived from exactly
that excess-employment calculation without controlling for the European trend. It was an
artefact and has been withdrawn; `test_the_portugal_case_shows_no_consistent_excess` pins the
correction.

### What does bear on φ: compilation practice

**For high capture** — GDP is built mainly from production-side records (VAT turnover, corporate
filings, structural business statistics) in which a firm's output appears regardless of whether
the demographic count knows its staff exist. The population benchmark is simply not in that
measurement chain, and the accounts carry a separate exhaustiveness adjustment for undeclared
work.

**For low capture** — some components *are* population-benchmarked: imputed rents, parts of
household final consumption, non-market output. Those would be understated on a base 5.6% short.

The population-benchmarked components are a minority of GDP, so on balance capture is high and
the answer sits near **77.2**, with **81.7** as the outer bound. That is a reasoned judgement
about compilation practice, not a measurement, and the project does not dress it up as one.
When the accounts are rebenchmarked, numerator and denominator will share a basis and φ will
stop mattering.

**Update, December 2026.** Social security records, which do not share the blind spot, now give
a measurement: φ ≈ **0.44** (90% interval 0.10–0.83), which puts the 2025 index near **79.6**
rather than 77.2. The interval is wide and the estimate rests on one stated assumption. See
[Measuring φ with social security records](#measuring-φ-with-social-security-records) below.

## Measuring φ with social security records

Three methods were added to attack φ with data that is not benchmarked on the population
estimate. Figures use Eurostat's December 2026 vintage, in which 2025 GDP is 308.5 bn after INE's
September revision. Run them with `python scripts/run_capture_methods.py`.

### 1. Wage drift against the declared wage per job

Employers declare every job to Social Security (and the CGA), whether or not the population
estimate knows the worker exists. INE publishes the mean declared remuneration per job from those
records. Set the national accounts' wage per counted employee (D11 / employees) against it:

```text
R = (D11 / national-accounts employees) / (12 × declared remuneration per job)
```

If a share *s* of declared employees is missing from the accounts' headcount, earning *ρ* times
the others, and the accounts' wage bill records a share *φ* of their wages, then

```text
R ∝ (1 + φ·ρ·s / (1 − s)) / (1 − (1 − ρ)·s)
```

With *φ* = 0, *R* rises only through the lower admin average (about 1.4% in 2025). With *φ* = 1
it rises by roughly *ρ·s* (about 7%). The population gap gives *s* year by year, so the size of
the rise measures *φ*.

| year | uncounted residents | *s* | *R* |
| --- | --- | --- | --- |
| 2015 | 0 | 0 | 1.115 |
| 2018 | 0 | 0 | 1.134 |
| 2019 | 0 | 0 | 1.162 |
| 2020 | 0 | 0 | 1.152 |
| 2021 | 0 | 0 | 1.176 |
| 2022 | 295,541 | 3.7% | 1.207 |
| 2023 | 488,856 | 5.8% | 1.239 |
| 2024 | 601,105 | 7.0% | 1.256 |
| 2025 | 601,467 | 6.8% | 1.248 |

*R* rose fastest in 2022–2024, while the gap opened, and stopped in 2025, when the gap stopped
growing. But it was already rising in 2015–2021, before there was any gap. Formalisation of
informal work produces exactly that (informal workers are in the accounts' headcount and wage bill
but enter the records only when declared, at low wages), and so would more jobs per worker.

| specification | φ median | 90% interval | BIC |
| --- | --- | --- | --- |
| linear trend (default) | **0.44** | 0.10–0.83 | −83.5 |
| level, no trend | 0.88 | 0.55–0.99 | −69.1 |

The level model reads the pre-existing drift as capture and fits clearly worse (ΔBIC = 14), so the
trend model is the default. `test_level_model_reads_a_pre_existing_trend_as_capture` shows the
mechanism on synthetic data with no capture at all.

What the estimate rests on, from `outputs/wage_drift_sensitivity.csv`:

- **The trend.** It is identified by the pre-gap years, two of which (2015, 2018) are derived from
  published growth rates. Fitting the trend on 2019–2021 only gives 0.71 (0.21–0.97).
- **The relative wage.** *ρ* = 0.7 gives 0.38, *ρ* = 0.9 gives 0.49.
- **Timing.** Moving the gap a year earlier fits worse (BIC −80.4) but leaves φ near 0.42, so the
  timing evidence is weak and the estimate comes mostly from the size of the post-2021 rise.
- **The admin vintage.** Rebuilding the series from the latest growth rates gives 0.49.
- **What φ is.** This is capture of the uncounted workers' *wages*. Reading it as capture of their
  output assumes the accounts record the two to the same extent. If some of those workers are
  informal, *s* is smaller than assumed and φ larger.

**Headcount cross-check.** Employees registered with Social Security grew 13.0% between 2019 and
2023 ([Banco de Portugal](https://www.bportugal.pt/sites/default/files/documents/2024-07/Apresentacao_Forum_Economia_27jun2024.pdf)),
the accounts' employee count 5.3%. That is about 326,000 employees in the records and not in the
accounts by 2023, against about 272,000 implied by the population gap. The records overstate it
somewhat (public servants hired since 2006 join Social Security instead of the closed CGA, and
formalisation adds declared jobs), so the two agree in size.

### 2. Earlier rebenchmarkings

Every time a statistics office has moved its accounts onto a revised population, the GDP revision
the population caused is an observed φ. In practice the effect is bundled with everything else in
a benchmark revision. `data/revision_episodes.csv` records the episodes checked (Spain's 2024
revision with the 2021 Census, Germany's 2014 revision with Zensus 2011, Portugal's Base 2021, the
UK's population updates) and none states the population effect on GDP separately. Spain's comes
closest, with +4.4 bn EUR from the 2021 Census inside a +1.1% level revision, but that line
bundles dwelling counts with population.

So history cannot supply a prior, and the uniform prior stays. What the prior does:

| prior | prior mean | φ median | 90% interval |
| --- | --- | --- | --- |
| uniform Beta(1,1) | 0.5 | 0.44 | 0.10–0.83 |
| centred Beta(2,2) | 0.5 | 0.46 | 0.18–0.76 |
| production-side judgement Beta(4,1) | 0.8 | 0.68 | 0.38–0.96 |

The last row encodes this README's earlier judgement. Even that prior is pulled down to 0.68.

### 3. A forecast of the March 2027 rebenchmark, written down now

INE will revise the 2021–2026 accounts onto the new population in March 2027
([INE](https://www.ine.pt/ine_novidades/semin/INEWS66/10/)). That revision measures φ directly,
so everything above can be scored against it, but only if the forecast is fixed first.
`preregistration/forecast_2027-03.json` holds four forecasts side by side, frozen on 4 December
2026 with its SHA-256 in `preregistration/SHA256SUMS`. `test_frozen_forecast_matches_its_checksum`
fails if the file is edited.

| forecast | φ | 2025 GDP (M EUR) | 2025 index |
| --- | --- | --- | --- |
| wage drift, trend (primary) | 0.44 | 318,600 (311,100–326,300) | 79.6 (77.7–81.7) |
| wage drift, level | 0.88 | 310,900 (307,100–317,300) | 77.8 (76.6–79.5) |
| pure denominator | 1 | 308,600 (305,700–311,400) | 77.1 (76.2–78.1) |
| no capture | 0 | 326,700 (321,700–332,300) | 81.7 (80.2–83.3) |

All four also forecast the quantities that do not depend on φ, as a check that the rebenchmark
happens the way the model assumes: a national-accounts population of about 11.41 million and
employment revised up by about 7%, to roughly 5.79 million. Nominal growth in 2025 stays near 5.9%
in every forecast. That matches INE's own statement, which is about growth rates and not the level:
it expects no relevant change to 2025 and 2026 *growth* because the population revision peaked in
2024 ([ECO](https://eco.sapo.pt/2026/09/23/afinal-economia-cresceu-27-em-2024/)).

`.github/workflows/score-preregistration.yml` checks Eurostat once a month. When the
national-accounts population for 2025 moves onto the demographic basis, it scores every forecast
(PIT, 90% coverage, quantile score) and commits `preregistration/score_first_vintage.json`.

## What the Bayesian model adds

Once the headline question is framed, the model becomes something that can be **scored**, since
2025 is now published:

| model | 2025 GDP median | actual | error | 90% interval width |
| --- | --- | --- | --- | --- |
| Full-history estimation window | 316.3 bn | 306.7 bn | +3.1% | ~44 bn |
| Euro-era window (1999–) | **302.3 bn** | 306.7 bn | **−1.4%** | ~19 bn |

That 2025 comparison is a **conditional nowcast, not a forecast**: the model is handed INE's
announced real growth and has to supply the deflator, so the miss is deflator error (2.4% drawn
against 3.9% realised). The unconditional evidence is the back-test below.

Portuguese nominal series break decisively at euro entry — nominal GDP growth averaged 15.5% a
year before 1985 against 3.7% from 1999, the deflator 12.0% against 2.6%. Fitting across that
break biases the deflator prediction to 6.4% (actual: 3.9%) and inflates its SD to 6.0pp, which
lets a weak regression outvote the direct real-growth signal.

**Honest limitations.** Restricting to the euro era cut mean absolute back-test error from 6.0%
to 3.9% and halved the interval width, but coverage *fell* from 80% to 67% against a 90% target.
Every miss is a regime shift — 2011–12 austerity, 2020 COVID, the 2022–23 inflation surge.
Outside those years the model runs at 80% coverage and 2.8% error. Loosening the inverse-gamma
prior on the residual variance by a factor of six leaves coverage completely unmoved, so the
limitation is reported rather than tuned away.

## The methodological trap

There is an inviting shortcut that silently destroys the central test, and it looks like rigour
while you are doing it: deriving the PPP conversion factor as `GDP / population / gdp_pc_pps`
using whichever population you had in mind, then "recovering" the population from the index.
That is circular — it returns your assumption, dressed as a measurement.

```text
assume 10,804,160  →  PPP 0.83937  →  "recovers" 10,804,160   ✓ matches the assumption
assume 11,405,627  →  PPP 0.79511  →  "recovers" 11,405,627   ✓ matches the assumption
```

The derivation must run through two independently published figures — GDP per capita in euro
and GDP per capita in PPS — so no population enters it at all. `derive_purchasing_power_parity`
takes exactly those two arguments and cannot be called any other way;
`test_ppp_is_independent_of_any_population_assumption` pins it.

A cross-check confirms which route is right: the non-circular PPP of 0.839 implies a price level
of 83.9, consistent with Eurostat's published price level index (82.5 in 2024). The circular
alternative implies 79.5, which is not.

## Layout

```text
data/
  known_observations.csv    official anchors + the article's own numbers, each with a source
  admin_remuneration.csv    INE declared remuneration per job, 2015-2025, one source per year
  revision_episodes.csv     earlier rebenchmarkings checked for a population effect on GDP
  source_catalog.json       every API used, with vintage warnings
  raw/                      cached API responses (git-ignored; regenerated on first run)
notebooks/
  01_bayesian_gdp_population_revision.ipynb
outputs/                    generated tables (git-ignored)
preregistration/
  forecast_2027-03.json     the frozen forecast of the March 2027 rebenchmark
  SHA256SUMS                its checksum, checked by the tests
src/pt_gdp_bayes/
  bayes.py                  conjugate Normal-Inverse-Gamma regression, normal-normal update
  data_sources.py           fetch-then-cache layer for World Bank, Eurostat and OECD
  reconciliation.py         index inversion, the two population bases, employment absorption
  model.py                  posteriors, back-test, outturn scoring, capture sensitivity
  admin_records.py          wage-drift test of capture against social security records
  revision_history.py       rebenchmarking record and prior sensitivity
  preregistration.py        build, freeze and score the March 2027 forecast
  pipeline.py               shared config and end-to-end run
scripts/
  run_analysis.py           the original analysis
  run_capture_methods.py    the three capture methods (--freeze writes the forecast once)
  score_preregistration.py  scores the forecast once the rebenchmarked accounts are out
tests/                      172 tests
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

python scripts/run_analysis.py            # uses data/raw/ cache; --refresh to re-download
python scripts/run_capture_methods.py     # wage drift, prior sensitivity, forecast summary
jupyter lab notebooks/01_bayesian_gdp_population_revision.ipynb
pytest tests/ -q
```

`data/raw/` is generated on first run. The first run needs network access; every run after that
is offline.

> **Note on version control.** `.gitignore` excludes `data/raw/` and `outputs/`, which the
> scripts regenerate. The hand-curated files in `data/` (official anchors and their citations) and
> the frozen forecast in `preregistration/` are tracked, and the project will not run without them.

## Data sources

| source | role |
| --- | --- |
| INE, *Estimativas de População Residente 2025* (22 Jun 2026) | revised resident population; migrant age structure (86.1% aged 15–64); foreign-resident count |
| Eurostat `nama_10_pe` | **national-accounts population** — the denominator actually inside the published index |
| Eurostat `demo_gind` | revised demographic population — the right denominator for output per person |
| Eurostat `nama_10_pc` | GDP per capita in **euro** and in PPS — the two published figures that make the recovery non-circular |
| Eurostat `nama_10_gdp`, `tec00114` | nominal GDP and the published headline index |
| Eurostat `nama_10_a10_e` | national-accounts employment, for the capture evidence |
| World Bank API | long GDP, deflator and labour history from 1960. Its population series tracks the accounts basis, so it is never used as "the population" |
| OECD International Migration Database | employment rate by place of birth |
| INE, *Remuneração bruta mensal média por trabalhador* (annual releases 2019–2025) | declared remuneration per job, from Social Security and CGA records |
| Eurostat `nama_10_gdp` (D11), `nama_10_a10_e` (SAL_DC) | national-accounts wage bill and employee count, for the wage-drift test |
| Banco de Portugal, Fórum para a Economia (June 2024) | growth of employees registered with Social Security, 2019–2023 |

## The lesson

Three passes at this question went wrong before it came out right, in three different
directions, and the failures rhyme:

1. **Correcting a per-capita statistic** without establishing which denominator was already
   inside it.
2. **A circular derivation** — computing a conversion factor from an assumed population, then
   "recovering" the population from it, which returns the assumption wearing the costume of a
   measurement.
3. **Attributing a Europe-wide employment recovery** to one country's statistical system,
   producing a confident capture range that a single comparison against Spain and Ireland
   dissolved.

Each error produced a *more* precise-looking answer than the evidence supported. Precision is
the thing to distrust first.

Reconstruct a published statistic before correcting it, and check that any signal you find is
absent from the controls. If you cannot recover a statistic's inputs from published data, you do
not yet know what you are adjusting.
