# climate-damage-panel

How much do weather extremes, compound hot and dry spells and record-breaking heat cost regional economies,
and how far can an empirical damage function be trusted? A panel of 1,661 subnational regions in 83 countries
(DOSE, 1960-2020) with daily weather from NOAA CPC (1979-2020), fixed-effects regressions with distributed lags,
and a set of robustness checks built around the problems that led to the retraction of a prominent damage
estimate in 2025.

## Why the robustness part matters

Kotz, Levermann and Wenz (Nature, 2024) estimated large income losses from climate change on the DOSE regional
data. In December 2025 the paper was retracted: the results were sensitive to Uzbekistan, whose economic data
for 1995-1999 contained errors, and spatial dependence between neighbouring regions mattered for the uncertainty
ranges ([retraction note](https://pmc.ncbi.nlm.nih.gov/articles/PMC12711553/)). DOSE V2.11 (August 2025)
corrects these data: all 14 Uzbek regions change by more than 1% in exactly 1995-1999 (70 region-years),
along with smaller changes in Spain, Kyrgyzstan, Ukraine and others. Running the same specifications on V2 and V2.11, with and without
single countries, with different trends and with spatial standard errors, shows how much of an estimate is
signal and how much is data and specification.

## Findings

- **A damage function from annual mean temperature is fragile on these data.** The effect of a 1 K warmer
  year in hot regions moves from -2.4% to +2.3% of output between defensible specifications (data version,
  region trends, years in which DOSE switches statistical source), with standard errors of 2-4%. Leaving out
  Honduras alone turns the estimated loss into a gain.
- **Heat extremes give a stable sign, but not a precise size.** Ten more hot days (above the region's 90th
  percentile of daily maxima) lower the output level by about 0.25% after four years; ten more heat days
  (above the 95th percentile) by about 0.35%. The estimate is negative in all 83 leave-one-country-out runs
  (range -0.35% to -0.18%) and under both data versions, without Uzbekistan and from 1990. It is distinguishable
  from zero with spatial (Conley) standard errors (t about 2), not with errors clustered by country (t about
  1.3-1.6), and it shrinks without region-specific trends.
- **Compound hot and dry days add a further loss of about 0.34% per ten days beyond heat and dryness on their
  own**, negative in all 83 leave-one-country-out runs, but not statistically significant. Dry days alone show
  no loss.
- **A record-breaking hot year is associated with about 1.35% lower output** (t 1.4 clustered, 1.7 Conley),
  between -1.1% and -1.5% across all robustness cases.
- **Extreme precipitation, wet days and day-to-day temperature variability show no effect** on these data.
  This differs from Kotz et al. (2021, 2022) and may reflect the gauge-based CPC data, a different sample and
  regional averaging (which smooths precipitation extremes).
- **The heat loss is concentrated in the richer half of regions** (-0.72% per ten hot days, t 2.8), while the
  poorer half shows no effect. This runs against the usual expectation and needs care: station coverage and
  data quality are weaker in poorer regions, and measurement error biases estimates towards zero.
- **Weather does not improve out-of-sample prediction of regional growth.** In leave-one-country-out
  cross-validation every weather model has a slightly higher error than a model without weather (+0.5% to
  +0.8% RMSE). Weather shocks explain a very small share of year-to-year growth, so in-sample effects should
  not be read as predictive skill.

![Lasting effects of extremes](figures/effects.png)

The figure below shows how much one country can move each estimate. The units differ (1 K against ten days),
so it compares the spread and the sign, not the size.

![Leave one country out](figures/loco.png)

## v0.2: concurrent heat and machine-learning checks

**Concurrent heat in surrounding regions** (`damage/concurrent.py`). Year fixed effects remove anything that hits
all regions at once, so concurrency is measured locally: the mean hot-day anomaly of the regions within
1,000 or 2,000 km, and the share of them in a hot year (above their own 80th percentile of hot days). Added to
the compound specification:

| Term (2,000 km; 1,000 km in brackets) | Effect, % | t, clustered | t, Conley |
|---|---|---|---|
| 10 own hot days, this year, when no neighbour is in a hot year | -0.04 (+0.02) | -0.2 | -0.3 |
| 10 own hot days, this year, when half the neighbours are in a hot year | -0.13 (-0.11) | -1.1 | -1.2 |
| 10 more hot days on average in surrounding regions (sum of lags 0-3) | -0.28 (-0.11) | -0.4 | -0.7 |
| 10 own hot days (sum of lags 0-3) | -0.19 (-0.18) | -0.8 | -1.3 |

The point estimates say that own heat costs output mainly when the surrounding regions are hot at the same
time, and that a region's own heat loss shrinks once its neighbours' heat is in the model. None of it is
statistically distinguishable from zero. Concurrency across continents, the scale of the circulation patterns
behind synchronised heatwaves, cannot be separated from year effects in this design.

**Explainable gradient boosting** (`damage/ml.py`). Residual growth (after the same fixed effects and trends)
on this year's and last year's weather, the region's mean temperature and its income; folds grouped by
country. Out of sample it predicts worse than zero (-3.2% of residual variance), the same message as the
cross-validation of the linear models. Permutation importance on the held-out countries still ranks this
year's hot days first, well ahead of every other input. Its partial dependence falls steadily with hot days
(about -1.2% of output from no extra hot days to 40 extra hot days) and is the same for poorer and richer regions: the flexible model
does not reproduce the income split of the linear estimates.

**Double machine learning** (partially linear model with gradient-boosting controls, cross-fitted by
country, errors clustered by country). Effects in the year of the event:

| Treatment | Double ML, % | t | Linear, same inputs, % |
|---|---|---|---|
| 10 hot days | -0.46 | -1.9 | -0.46 |
| 10 compound hot and dry days | -0.29 | -1.5 | -0.26 |
| Record-breaking hot year | -0.78 | -1.5 | -0.87 |
| 10 heat days (above p95, given hot days) | +0.21 | +1.0 | +0.43 |

Flexible controls leave the heat estimates where the linear model puts them, so the heat result does not hinge
on the linear form of the controls. Heat days above the 95th percentile add nothing once hot days above the
90th are controlled.

## Stage 1: annual temperature from DOSE

The damage functions most often cited use annual mean temperature only. On DOSE V2.11 (annual temperature and
precipitation supplied with the data, 37,089 region-years with weather):

Effect of a 1 K warmer climate, in % of output (growth model: per year of growth; level model: lasting effect
on the output level after four years), standard errors clustered by country:

| Specification | growth, 15 C | growth, 25 C | level, 15 C | level, 25 C |
|---|---|---|---|---|
| Main: DOSE V2.11, region and year effects, linear region trends | 0.18 (0.48) | 0.28 (0.93) | -0.57 (1.75) | -0.98 (3.52) |
| DOSE V2, before the 2025 corrections | -0.07 (0.54) | -0.24 (1.07) | -1.26 (1.98) | -2.42 (4.04) |
| Without Uzbekistan | 0.20 (0.49) | 0.32 (0.94) | -0.44 (1.75) | -0.70 (3.50) |
| No region trends | 0.11 (0.43) | 0.13 (0.84) | 0.03 (1.58) | 0.14 (3.18) |
| Quadratic region trends | 0.18 (0.49) | 0.19 (0.95) | -0.14 (1.60) | 0.14 (3.25) |
| First years of a new data source dropped | 0.32 (0.48) | 0.68 (0.87) | 0.92 (0.97) | 2.28 (2.15) |
| Growth outside the 0.5-99.5% range dropped | 0.08 (0.31) | 0.01 (0.57) | 0.13 (0.87) | 0.57 (1.75) |

- None of these estimates is distinguishable from zero, and their sign depends on choices that are all
  defensible. The data corrections alone move the level effect in hot regions from -2.4% to -1.0%.
- Leaving out one country at a time (83 runs), the level effect at 25 C ranges from -2.3% (without Thailand)
  to +1.8% (without Honduras): one country's data turn a loss into a gain.
- Years in which DOSE switches to a new statistical source (flagged in the data) carry spurious jumps in
  growth; dropping them moves the level estimates more than any other single choice.
- Annual means average away the days on which damage happens. This is the motivation for stage 2.

## Method

**Data.** DOSE V2.11 (Wenz et al. 2023, Zenodo 16313760) and V2 (Zenodo 7573249): gross regional product per
capita in local currency at 2015 prices; growth is the first difference of its logarithm, only between
consecutive years. Region boundaries: GADM 3.6 level 1 and the 73 regions DOSE defines itself (1,655 of
1,661 regions matched). Daily weather: NOAA CPC global unified gauge-based analyses on a 0.5-degree grid
(maximum and minimum temperature, precipitation), averaged over each region with overlap-area weights; cells
without data are left out. Daily mean temperature is the mean of maximum and minimum. Annual CPC temperature
agrees with DOSE's own annual temperature (39,277 region-years: correlation 0.99 in levels and 0.88 in
year-to-year anomalies; CPC is 0.5 K warmer on average). ERA5 daily statistics were the first choice; the
Copernicus queue did not move on the day of the download, and the ERA5 downloader is kept in `scripts/`.

**Indicators per region and year** (`damage/climate.py`): mean temperature; day-to-day variability (standard
deviation of daily temperature within each month, averaged over the year, Kotz et al. 2021); annual
precipitation, wet days and precipitation on days above the region's 99.9th percentile (Kotz et al. 2022);
heat days (maximum above the region's 95th percentile); hot days (above the 90th percentile), dry days (the
preceding 30 days below the region's 10th percentile of 30-day precipitation) and compound hot and dry days
(both at once); record-breaking heat (the year's hottest day hotter than every earlier year since 1979,
counted from 1989).

**Models** (`damage/models.py`, `damage/panel.py`). All regressions absorb region and year fixed effects and
region-specific linear trends (by alternating projections; checked against the full dummy regression in the
tests).
- Growth model (Burke, Hsiang and Miguel 2015): growth on temperature and precipitation and their squares.
- Level model (Kalkuhl and Wenz 2020; Kotz et al. 2021): growth on the change in temperature, that change
  times the region's mean temperature and the change in precipitation, each with lags 0-3. A permanent 1 K
  warming changes the output level by the sum of the lag coefficients at the region's climate.
- Extremes enter as counts of event days in a year with lags 0-3, added to the level model. The sum of the
  lag coefficients is the lasting effect of ten more event days on the level of output; a shock that is
  recovered within three years sums to zero. The compound specification includes hot days and dry days
  besides compound hot and dry days, so the compound coefficient measures damage beyond heat and dryness on
  their own.

**Inference and checks.** Standard errors clustered by country and Conley spatial errors (Bartlett kernel,
500 km, within year). Robustness: DOSE V2 against V2.11, without Uzbekistan, no or quadratic region trends,
first years of new data sources dropped, extreme growth values dropped, sample from 1990, leave one country
out, poorer and richer halves of regions. Out-of-sample skill: leave-one-country-out cross-validation of
growth after fixed effects and trends are removed.

## Run

```bash
pip install -e ".[test]"
python scripts/build_regions.py      # GADM 3.6 level 1 for the DOSE countries -> data/regions.gpkg
python scripts/download_cpc.py       # NOAA CPC daily, 1979-2020 -> region-day series (about 10 GB passes through)
python scripts/run_annual.py         # stage 1 -> results/annual_*.csv
python scripts/run_extremes.py       # stage 2 -> results/extremes_*.csv, results/climate_indicators.csv
python scripts/run_v02.py            # v0.2 -> results/v02_*.csv (concurrent heat, gradient boosting, double ML)
python scripts/plot.py               # figures/
pytest -q                            # 9 offline tests: fixed effects against the dummy regression, standard
                                     # errors, grid weights, regional means with missing cells, indicators, concurrency, double ML, importance
```

The DOSE files go to `data/raw/dose/` (download links in `damage/data.py`). Data are not committed.

## Limitations

- Region averages of daily weather smooth local extremes; large regions show fewer extreme days than their
  grid cells. CPC is gauge-based and thinner where stations are sparse.
- Area weights, not population weights.
- Associations conditional on fixed effects and trends, identified from year-to-year weather variation within
  regions. They describe how economies responded to weather shocks in the past, not to a lasting change of
  climate with adaptation.
- No projection: the estimates are not combined with climate scenarios here.
- Conley errors are spatial within a year only; errors clustered by country also allow for persistence over
  time, which is why they are wider. Both are reported.

## Next

- ERA5 (or ERA5-Land) daily data and population weights, to test whether the precipitation and variability
  results depend on the weather data.
- Compound and record-breaking events defined on grid cells before aggregation.
- Concurrency defined by circulation regimes (for example amplified Rossby wave patterns) rather than
  distance, so that synchronised extremes far apart can be told from common year effects.

## Data and licences

DOSE: Wenz, L., Carr, R. D., Kögel, N., Kotz, M. and Kalkuhl, M. (2023), DOSE - Global data set of reported
sub-national economic output, Scientific Data 10, 425; CC BY 4.0. GADM 3.6 (gadm.org), free for academic and
non-commercial use, not redistributed. NOAA CPC Global Unified Temperature and Precipitation, provided by
NOAA PSL, Boulder, Colorado (psl.noaa.gov).

Code: MIT licence. Data keep the licences of their sources.
