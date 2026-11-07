# NASA FIRMS VIIRS active-fire points

Optional additional inputs are NASA FIRMS VIIRS 375 m active-fire points from Suomi-NPP (VNP14IMG) and
NOAA-20 / JPSS-1 (VJ114IMG), downloaded as standard science-quality US country-year CSV archives.
The extractor records each file's URL, SHA-256, byte size, CSV version and acquisition-time range in its outputs.
Only 2018–2021 are supported. NOAA-20 coverage begins 1 April 2018.

Source: <https://firms.modaps.eosdis.nasa.gov/country/>, direct files under
<https://firms.modaps.eosdis.nasa.gov/data/country/> (the directory itself does not list files).
The index is <https://firms.modaps.eosdis.nasa.gov/data/country/yearly_summary_files.txt>.

## Acknowledgment and use

> We acknowledge the use of data and/or imagery from NASA's Fire Information for Resource Management System
> (FIRMS) (https://earthdata.nasa.gov/firms), part of NASA's Land, Atmosphere Near real-time Capability for Earth
> observations (LANCE) (https://earthdata.nasa.gov/lance) and NASA's Earth Science Data and Information System (ESDIS).

FIRMS describes its full and open sharing policy and asks redistributors to include this acknowledgment:
<https://www.earthdata.nasa.gov/data/tools/firms> (accessed 2026-11-03).
NASA data policy: <https://www.earthdata.nasa.gov/engage/open-data-services-software-policies/data-information-guidance>.
The data are provided **as is**; users bear responsibility and liability for use:
<https://www.earthdata.nasa.gov/data/projects/lance/disclaimer>.
No separate CC licence is asserted here. These are detections, not burned-area maps or a life/property safety service.

Algorithm reference: Schroeder et al. (2014), *The New VIIRS 375m active fire detection data product: algorithm
 description and initial assessment*, Remote Sensing of Environment 143:85–96,
<https://doi.org/10.1016/j.rse.2013.12.008>.

Confidence filtering is checked against the WSTS creation code (MIT-licensed):
<https://github.com/SebastianGer/WildfireSpreadTSCreateDataset/blob/master/DataPreparation/satellites/FirePred.py>.
Its low-confidence exclusion is retained; its buffered-rectangle rasterisation is not: FIRMS channels use point
centres projected into containing WSTS pixels. Archive availability is not clear-sky observation coverage, and
retrospective acquisition-time filtering does not establish operational publication latency.
