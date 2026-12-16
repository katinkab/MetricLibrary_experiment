Supporting code for the paper: "Towards use-case-driven data quality assessment in medical AI: a metric library, metric cards and a practical metric selection workflow".

# Using the Metric Library to evaluate data quality - Case study: PTB-XL

This experiment shows how the Metric Library can be used in practice to evaluate the data quality of a medical data set. 

Here, we employ the PTB-XL data set (Wagner et al., PhysioNet, 2022, https://physionet.org/content/ptb-xl/1.0.3/).
The quality of a training set is degraded stepwise based on a specific target (target class balance, label noise, muscle artifacts), the data quality is evaluated for each step based on the Metric Library and the model performance is tracked for each step to show downstream impact. 

## Project structure

```
experiments/ptbxl             # experiment pipeline
  data_loader.py              # loads PTB-XL data set 
  degradations.py             # degradation types: target class balance, label noise, muscle artifact
  metriclib_wiring.py         # Wiring of MetricLib (Seyferth et al., 2025, https://github.com/PTBresearch/MetricLib) and custom metrics based on Metric Library 
  model.py                    # ResNet1D model based on benchmark from (Strodthoff et al., 2021, https://github.com/helme/ecg_ptbxl_benchmarking)
  run_ptbxl_real_metriclib.py # Run full pipeline
  training.py                 # training step for model training
ptbxl_data                    # PTB-XL data set 500Hz signal (not included, download from Wagner et al., 2022, PhysioNet, https://physionet.org/content/ptb-xl/1.0.3/)
  records500                  # signals
  ptbxl_database.csv          # metadata
  scp_statements.csv          # labels
results/paperresults/ptbxl    # results for the experiments (json files and plots)
  class_balance               # results for class balance
  label_noise                 # results for label noise
  muscle_artifact             # results for muscle artifact
src/dqdi/
  dq
    metriclib_adapter.py      # adapter to use metrics from MetricLib
  plotting                    # plotting results
    isolation_heatmap.py      # plotting of metric isolation and degradation heatmap
    paper_heatmap.py          # plotting of heatmap for paper, employs isolation_heatmap.py
MetricLibrary_Figure4.ipynb   # code to generate figure 4 of the related paper
pyproject.toml                # dependencies
```

## Quick start

Download the PTB-XL data set (500Hz records), the labels and metadata into the folder 'ptbxl_data' from PhysioNet (https://physionet.org/content/ptb-xl/1.0.3/).

Install MetricLib (Seyferth et al., 2025, https://github.com/PTBresearch/MetricLib).

Install:
```
pip install -e .
```

Run the full pipeline of the degradation experiment (degradation options: target_class_balance, muscle_artifact,label_noise_symmetric):
```
python experiments/ptbxl/run_ptbxl_real_metriclib.py --data-dir ptbxl_data --degradation target_class_balance
```

