# RUL Predictive Maintenance: NASA Turbofan Engine Degradation

## The Problem
In the aviation industry, replacing parts too early wastes money, but replacing them too late causes catastrophic failures. The goal of this project is to predict the **Remaining Useful Life (RUL)** of turbofan engines—exactly how many flights an engine has left before it breaks down—using raw sensor data.

## The Approach
I didn't just import a library and call `.fit()`. I built this solution progressively to show the difference between a naive approach and an optimized engineering solution:

1. **The Naive Baseline (Linear Regression):** First, I applied a standard Multiple Linear Regression. It failed to capture the physical reality of engine wear (which accelerates exponentially near the end), resulting in a high error rate.
2. **The Optimized Model (Polynomial Ridge + Clipping):** I engineered polynomial features to let the model "bend" with the degradation curve. I also applied **RUL Clipping** (capping the target at 125 cycles) because sensors on healthy engines don't show wear in early flights. Finally, I used **Ridge Regularization (L2)** to prevent the model from overfitting to the intense physical vibrations of the sensors.
3. **Under the Hood (Math from Scratch):** To prove my understanding of the underlying mechanics, I recreated the Gradient Descent algorithm using pure Calculus and NumPy, achieving the exact same convergence as the Scikit-Learn library.

## The Impact
By introducing Domain Knowledge (RUL Clipping) and mathematical regularization (Ridge), I reduced the Root Mean Squared Error (RMSE) from **~45 cycles down to ~19 cycles**. 

<p align="center">
  <img src="./Images/NASA_Turbofan_1_Degradation_Solution_Evolution.png" alt="Solution Evolution" width="48%">
  <img src="./Images/Learning_Curve_Cost_Reduction_over_Iterations.png" alt="Learning Curve" width="48%">
</p>

## Repository Structure
* `Linear_Regression.ipynb`: The complete end-to-end Jupyter Notebook (Data cleaning, Scaling, Modeling, and Math from scratch).
* `CMaps/`: Contains the C-MAPSS data files downloaded automatically via kagglehub.

## How to Run
Clone the repository and run all cells in the Jupyter Notebook. The first cell automatically installs the required dependencies (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `kagglehub`). All file paths are relative, so it works right out of the box.