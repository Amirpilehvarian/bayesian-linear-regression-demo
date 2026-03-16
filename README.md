# Bayesian Linear Regression Demo

This project demonstrates the technique described in the report using a closed-form Bayesian linear regression model with a polynomial basis.

Run:

```bash
python3 bayesian_linear_regression_demo.py
```

This will:

- generate synthetic noisy training data
- compute the posterior distribution over weights
- compute the predictive mean and predictive uncertainty
- save a figure to `bayesian_regression_demo.png`

Optional example:

```bash
python3 bayesian_linear_regression_demo.py --degree 2 --alpha 2.0 --beta 4.0 --points 20
```
