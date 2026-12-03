# Data dictionary - `ZnO_dataset_final.csv`

One row per reported sample (59 rows). Undoped controls are rows with
`Doping_Conc_wt_pct = 0` (`Is_Baseline_Row = True`); there are 15 of them in
10 studies. The file has no missing values.

| Column | Meaning | Unit / values |
|---|---|---|
| `Paper_ID` | Study identifier used throughout the manuscript (S2, S4, ...) | integer |
| `DOI` | DOI of the source article | text |
| `Publication_Year` | Year of publication | year |
| `First_Author` | First author of the source article | text |
| `Source_Title` | Title of the source article | text |
| `Dopant` | Single dopant cation of the sample (undoped controls carry the dopant of their series) | element symbol |
| `Bandgap` | Reported optical band gap | eV (not used in the analyses) |
| `Doping_Conc_wt_pct` | Nominal dopant loading | wt% (0 = undoped control) |
| `Calcination_Annealing_Temp_C` | Calcination / annealing temperature | deg C |
| `H2_Rate_umol_h_g` | Hydrogen-evolution rate (analysis target) | umol h-1 g-1 |
| `Reaction_Type` | Photocatalytic_H2, Photoreforming, H2S splitting, Plasma-Assisted Water Splitting, PEC Water Splitting | category |
| `Synthesis_Group` | Synthesis route family | category |
| `Reaction_Temp_C` | Reaction temperature | deg C |
| `Avg_Wavelength_nm` | Representative illumination wavelength | nm |
| `pH` | Reaction-medium pH | - |
| `Radius_Mismatch` | abs(r_dopant - r_Zn2+), six-coordinate Shannon radii, r(Zn2+) = 0.74 A | A |
| `Electronegativity_Mismatch` | abs(chi_dopant - chi_Zn), Pauling scale, chi(Zn) = 1.65 | - |
| `Charge_Mismatch` | Dominant dopant oxidation state minus 2 | integer |
| `Atomic_Weight` | Standard atomic weight of the dopant | g mol-1 |
| `Is_Baseline_Row` | True for undoped controls | bool |

Curation notes: records originally logged as studies 40 and 55 are the same
publication and are merged under 40; one electronegativity-mismatch entry (Ca)
with an inverted sign was corrected; for studies that also report co-doped or
composite materials only the single-cation-doped ZnO series and its control
were extracted (see Supplementary Note S1). Study 41 (Lu) has no undoped
control and is used only in the validation ladder and in descriptive
statistics. The first author of study 54 is M. Irfan.
