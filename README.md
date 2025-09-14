# Cat vs Non-Cat Classifier

A simple **logistic regression model** built from scratch to classify images as **cat** or **non-cat**. This project demonstrates basic machine learning and neural network concepts using Python and NumPy.

---

## Features

* Implements **sigmoid, forward/backward propagation, gradient descent** from scratch.
* Vectorized operations using **NumPy** for efficiency.
* Trains on a small dataset of cat and non-cat images.

---

## Dataset

* Training and test sets of **RGB images**.
* Each image has shape `(num_px, num_px, 3)`.
* Labels: 0 = non-cat, 1 = cat.

---

## Usage

1. Clone the repository:

```bash
git clone <your-repo-url>
cd <repo-folder>
```

2. Install required packages:

```bash
pip install numpy matplotlib h5py pillow scipy
```

3. Load and preprocess the data:

```python
from lr_utils import load_dataset
train_set_x_orig, train_set_y, test_set_x_orig, test_set_y, classes = load_dataset()

train_set_x = train_set_x_orig.reshape(train_set_x_orig.shape[0], -1).T / 255.
test_set_x = test_set_x_orig.reshape(test_set_x_orig.shape[0], -1).T / 255.
```

4. Train the model:

```python
from model import model
logistic_regression_model = model(train_set_x, train_set_y, test_set_x, test_set_y, 
                                  num_iterations=2000, learning_rate=0.005, print_cost=True)
```

5. Evaluate performance:

```python
print("Test Accuracy: {}%".format(100 - np.mean(np.abs(logistic_regression_model["Y_prediction_test"] - test_set_y)) * 100))
```

---

## Results

* **Training Accuracy:** \~100%
* **Test Accuracy:** \~70%
* Model shows **overfitting** due to the small dataset and simple linear classifier.
