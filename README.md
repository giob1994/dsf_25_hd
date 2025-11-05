# A Short Hike Through High-Dimensional Statistics

This repository containts material for the talk ''_A Short Hike Through High-dimensional Statistics_'' I gave at the Data Science Fundamentals 2025 bootcamp, University of St. Gallen.

![Header: A Short Hike Through High-dimensional Statistics](header.png)

Main reference: Hastie, T. J., Tibshirani, R., and Friedman, J. H. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*.

[Get Book PDF from the Authors](https://hastie.su.domains/ElemStatLearn/)

---

### Repository structure:

- ``slides\`` : PDF slides 
- ``python\`` : Code to reproduce plots

### Requirements

To run the scripts, you will need Python (in e.g. a Jupyter environment) and the following libraries installed:

```
numpy
scikit-learn
matplotlib
```

Any recent version (3.9+) should work (tested on Python 3.12.10 with on 11/2025).

### Script options/configuration

You can run any script with new options by calling it with any of the ones included in the ``parser`` arguments at the top of the script.

For example:

```
python ./compare_ls_ridge.py --n_simulations=500 --n_sample=100 --d=20 --x_std=2.0 --noise_std=0.9 --seed=7890
```

To export plots to PDF in the ``./plots`` folder, add ``--save_plot=1`` as option.


