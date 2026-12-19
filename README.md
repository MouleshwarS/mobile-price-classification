# Mobile Price Classification

Designed ML and Deep Learning models with optimal hyperparameters to classify smartphone price tiers using hardware, display resolution, battery, and connectivity specifications, and built an interactive Gradio app for real-time and batch inference.

## Repository Structure

<details>
<summary><b>Click to expand the repository structure</b></summary>

<br>

- **`notebooks/`**
  - `Mobile_Price_EDA.ipynb` — Exploratory data analysis, feature distributions, and correlation study of the mobile price dataset.
  - Benchmarking notebooks (`LR`, `DT`, `RF`, `HGB`, `NN`, `Residual_MLP`) for 4-class smartphone price tier classification.
- **`mobile-price-app/`** — Interactive Gradio web application (`app.py`), shared domain feature engineering (`features.py`), trained Linear Residual MLP weights (`.pth`), fitted `ColumnTransformer` preprocessing pipeline (`.joblib`), and unlabeled catalog data (`test.csv`).

</details>

## Dataset Description

The dataset contains hardware, display geometry, camera optics, battery capacity, and wireless connectivity specifications for `2,000` mobile devices across `4` balanced price tiers (*Low Cost*, *Medium Cost*, *High Cost*, and *Very High Cost*), alongside an unlabeled `1,000`-device catalog (`test.csv`) used for batch inference.

[Mobile Price Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification)

<table>
  <thead>
    <tr>
      <th align="center" colspan="2">Generic Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">Number of samples</td>
      <td align="center"><code>2,000</code> (labeled) / <code>1,000</code> (unlabeled test)</td>
    </tr>
    <tr>
      <td align="center">Number of attributes</td>
      <td align="center"><code>21</code></td>
    </tr>
    <tr>
      <td align="center">Input features</td>
      <td align="center"><code>20</code> raw / <code>30</code> engineered (continuous hardware metrics + binary connectivity indicators)</td>
    </tr>
    <tr>
      <td align="center">Target variable</td>
      <td align="center"><code>price_range</code> (<code>0</code> to <code>3</code>)</td>
    </tr>
  </tbody>
</table>

During preprocessing, domain-specific hardware and display features (`Total_Pixels`, `Pixel_Diagonal`, `Screen_Area_cm2`, `Screen_Diagonal_cm`, `Approx_PPI`, `Pixel_Aspect_Ratio`, `Total_Camera_MP`, `RAM_Per_Core`, `Battery_Per_Gram`, and `Connectivity_Score`) were engineered while retaining the zero-indexed target labels (`0` to `3`). The labeled dataset was partitioned into **64% training**, **16% validation**, and **20% test** subsets, and continuous input features were standardized via `StandardScaler` (inside a leak-free `ColumnTransformer`) fitted exclusively on the training set.

## Models Evaluated

For all tuned classical ML models, optimal hyperparameters were selected by evaluating candidate configurations (`ParameterGrid`) directly on the validation subset. Detailed metrics (**Accuracy**, **Precision**, **Recall**, and **F1-Score**) along with confusion matrices are documented inside each model's notebook.

- **Logistic Regression**
- **Decision Tree Classifier**
- **Random Forest Classifier**
- **Histogram-Based Gradient Boosting Classifier**
- **PyTorch Neural Network** *(feedforward architecture trained via mini-batch gradient descent)*
- **Linear Residual MLP** *(hybrid architecture combining a direct linear skip pathway with a LayerNorm, SiLU, and Dropout residual branch, trained with AdamW and cosine annealing to power the Gradio simulator)*
