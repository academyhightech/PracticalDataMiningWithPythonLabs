# File: 01_gradient_boosting_basics.py
import numpy as np
from sklearn.tree import DecisionTreeRegressor

# Generate simple nonlinear regression data
rng = np.random.RandomState(42)
inputValues = np.sort(rng.rand(80, 1) * 10, axis=0)
targetValues = np.sin(inputValues).ravel() + rng.normal(0, 0.1, 80)

# Initial prediction: the mean of the target (constant model)
totalPrediction = np.full(targetValues.shape, targetValues.mean())
learningRate = 0.3
treeCount = 5
trees = []

for step in range(treeCount):
    # Compute the residual of the current total prediction
    residual = targetValues - totalPrediction

    # Fit a shallow tree (depth=2) to the residuals
    shallowTree = DecisionTreeRegressor(max_depth=2, random_state=42)
    shallowTree.fit(inputValues, residual)
    trees.append(shallowTree)

    # Scale the tree's prediction by the learning rate and add it to the total model
    totalPrediction = totalPrediction + learningRate * shallowTree.predict(inputValues)

    meanSquaredError = np.mean((targetValues - totalPrediction) ** 2)
    print(f"Step {step + 1}: mean squared error = {meanSquaredError:.4f}")
