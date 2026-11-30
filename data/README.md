# Data provenance

Hadi Fanaee-T (2013), *Bike Sharing*, UCI Machine Learning Repository. The archive contains historical system-wide rental counts from Capital Bikeshare in Washington, D.C. UCI distributes the dataset under Creative Commons Attribution 4.0 International. [Dataset and citation](https://doi.org/10.24432/C5W894) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

`bike-sharing.zip` is the unmodified UCI download. The loader verifies SHA-256 `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401` and reads only `hour.csv`. To verify the copy independently, run `sha256sum data/bike-sharing.zip` from the repository root. [Original archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip)

The source has 17,379 distinct hourly rows across 17,544 local calendar hours. The 165 absent timestamps have unknown counts. Evaluation includes observed targets only. Derived files in `examples/` and `reports/` select or aggregate these records and add model outputs. The archive retains the original author's readme.
