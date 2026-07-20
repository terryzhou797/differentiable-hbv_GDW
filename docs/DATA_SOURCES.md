# Data sources and redistribution status

The manuscript combines openly documented Earth-observation products with
observed streamflow supplied by a water-resources authority. Repository code
expects basin-level, preprocessed CSV or GIS inputs through the environment
variables in `.env.example`.

| Input | Version used in the manuscript | Persistent source | Redistributed here? |
|---|---|---|---|
| China Meteorological Forcing Dataset (CMFD) | v2.0, 1951–2024 | [He et al. (2024)](https://doi.org/10.11888/Atmos.tpdc.302088) | No; obtain from provider |
| Global Land Evaporation Amsterdam Model (GLEAM) | GLEAM4 | [Miralles et al. (2025)](https://doi.org/10.1038/s41597-025-04610-y) | No; obtain under provider terms |
| China Land Cover Dataset (CLCD) | 30 m annual product, manuscript period 1985–2018 | [Yang and Huang (2026)](https://doi.org/10.5281/zenodo.18180184) | No raw data; derived redistribution requires confirmation |
| Harmonized World Soil Database | HWSD v2.0 | [FAO and IIASA (2023)](https://doi.org/10.4060/cc3823en) | No raw data |
| Shuttle Radar Topography Mission DEM | SRTMGL1 v003, 1 arc second | [NASA (2013)](https://doi.org/10.5067/MEASURES/SRTM/SRTMGL1.003) | No raw data |
| MODIS vegetation indices | MOD13Q1 v061 | [Didan (2021)](https://doi.org/10.5067/MODIS/MOD13Q1.061) | No raw data |
| Global Dam Watch | GDW v1.0 | [Lehner et al. (2024)](https://doi.org/10.1038/s41597-024-03752-9) | No raw data; compact derived tables require license review |
| Yangtze-basin observed discharge | Daily station records, 1980–2018 | Bureau of the Yangtze River Committee, as stated in the manuscript | No; provider access procedure must be added before submission |
| Weihe–Huaxian observed discharge | Daily station records, 1980–2009 | Provider and access terms must be confirmed by the authors | No; currently excluded from Git |

## Code-only release boundary

No data, trained checkpoint, numerical result, or manuscript figure is part
of the GitHub release. This includes raw third-party inputs, processed basin
attributes, daily `Qsim/Qobs` tables, aggregate metrics, caches, logs, and all
plot files. The `.gitignore` rules enforce this boundary while leaving local
working copies untouched.

Before manuscript submission, the authors must provide a concrete access
route for observed streamflow and decide whether a separate, appropriately
licensed data archive will be cited. If no data archive is created, the final
statement must explain the restriction and how editors, reviewers, and readers
can obtain the provider-controlled data.
