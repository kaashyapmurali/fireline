# NOAA HRRR weather data

Optional auxiliary weather inputs are derived from NOAA/NCEP's High-Resolution Rapid Refresh (HRRR),
accessed through the public NOAA Open Data Dissemination archive:

- Source: https://registry.opendata.aws/noaa-hrrr-pds/
- HTTPS bucket: https://noaa-hrrr-bdp-pds.s3.amazonaws.com/
- Model information: https://rapidrefresh.noaa.gov/hrrr/
- NOAA disclaimer: https://www.weather.gov/disclaimer

HRRR is a US federal government model product. NOAA data are freely available; cite NOAA/NCEP and retain
source URLs, initialization/valid times, field ranges and hashes with derived outputs. NOAA makes no warranty
of accuracy or suitability, and use must not imply NOAA endorsement. This attribution is separate from the
CC BY 4.0 licence on the WildfireSpreadTS satellite fire masks and fire-grid metadata.

The extractor stores true east/north wind components after rotation from HRRR's Lambert grid. Bilinear
alignment to a 375 m fire grid does not improve the underlying approximately 3 km weather resolution.
