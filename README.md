# Seismic Wave Directivity in the Near-Fault Zone

Predicting the direction in which earthquake shaking is strongest, using a neural network trained on 104 earthquake events.

## Why it matters

Ground motion is often stronger in one horizontal direction than another. Near a fault this can seriously damage buildings,
but seismic design codes mainly consider the direction perpendicular to the fault strike.
This study looks at what controls that directivity at free-field stations and whether it can be predicted.

## Approach

- **Data:** 104 earthquake events with basic geological data for each station.
- **Target:** the directional distribution of **Arias Intensity**, with azimuths encoded as sine and cosine.
- **Inputs (about 47 features):** fault distance, focal depth, magnitude, fault type and geometry (strike, dip, hanging wall / footwall),
  principal stress directions, site class, and related factors. They represent three suspected causes:
  wave polarization, anisotropic stiffness and forward directivity.
- **Model:** a fully connected neural network in TensorFlow with dropout, trained on earthquake-based splits.

## Findings

- At most near-fault sites there was no clear directivity, and the model predicted non-directional records more accurately than directional ones.
- The lower accuracy on directional records suggests the chosen parameters don't fully explain directivity.
- Epicentral distance, focal depth and subduction-type earthquakes stood out as important factors.
  The network also leaned on in-situ stress, fault strike and fault slip type.

## Files

| File | Purpose |
| --- | --- |
| `parsedata.py` | Prepares the input and output tables from the raw data |
| `logistic_azimuth_new.py` | Builds, trains and evaluates the neural network |
| `ML_data.xlsx` | A small sample of the dataset (the full data isn't public) |
| `Abstract.pdf` | English abstract |
| `莊效丞論文長摘要.pdf` | Extended abstract of the thesis (Chinese) |

## Running it

Requires Python 3 with TensorFlow 1.x, NumPy, pandas and matplotlib.
The script reads a prepared Excel file (`logistic_ML_data_FM5.xlsx`), which isn't included because the full dataset isn't public.

```bash
python parsedata.py
python logistic_azimuth_new.py
```

## Changelog

See [CHANGELOG.md](CHANGELOG.md). Branch, commit and pull request rules are in [CONTRIBUTING.md](CONTRIBUTING.md).
