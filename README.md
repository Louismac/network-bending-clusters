This repository contains code for reproducing analysis in submitted works 

1. Get Data 

You will need to request access to get the trained models and datasets from 

[HERE](https://drive.google.com/drive/folders/1UCSV50c-Z2EiYY-j5_Ir06yHNZk1D8lU?usp=sharing)

This will be 3 `.ckpt` and `.gin` combinations for the models and 4 `.pkl` files for the datasets 


2. Correlations and Clusters 

`get_correlations_clusters.py` will run the analysis that gets the activations from the models and correlates with audio features. It will also do the cross-layer correlations. 

This will make a `results` folder that will need to be used for the further analysis.


3. Further Analysis 

Code in `analyse-within-layer-correlations/` and `analyse-cross-layer-correlations/` provides analysis for Study 1

Code in `analyse-bending/` shows how to render dataset, analyse outputs and then run analysis. The .csv `bending_experiments/all_audio_analysis.csv` is included as the output of the first 2 steps (they take a long time to run!)

This will print out results in a structured manner, as well as generate any plots. 
