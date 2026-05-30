# Mobile Price Classification
Implemented some popular classification algorithms to classify the price range of mobile phones. (Extensive improvements were carried out later)

## Dataset Description
The dataset contains features for about `2000` mobile phones, as well as their appropriate price range depending on the metrics for these features. There are `4` different classes for the prices (low, medium, high and very high)
* Title: Mobile Price Classification
* URL: https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification

<table>
  <thead>
    <tr>
      <th align="center" colspan="2">Generic Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">Number of samples</td>
      <td align="center"><code>2,000</code></td>
    </tr>
    <tr>
      <td align="center">Number of attributes</td>
      <td align="center"><code>21</code></td>
    </tr>
    <tr>
      <td align="center">Input features</td>
      <td align="center"><code>20</code> (battery power, clock speed, <br> height, weight etc.)</td>
    </tr>
    <tr>
      <td align="center">Target variable</td>
      <td align="center">price_range (<code>0</code> to <code>3</code>)</td>
    </tr>
  </tbody>
</table>

The dataset was split into a training subset and test subset, with `80%` being used for training and `20%` being used for testing. Before being used, the data in both subsets was normalized using StandardScaler. Additionally, for the neural network model, the training set was further split into training and validation subsets, with `80%` being used for training and `20%` being used for validation.

For all the models except the K Nearest Neighbour Classifier and the neural network, the optimal hyperparameters were found using halving grid search with `5`-fold cross validation.

Finally, confusion matrices and bar graphs were plotted to visualize the results for each model.

## K Nearest Neighbours (KNN Classifier)
For the KNN classifier, the accuracy rates were computed for different values of K for the training as well as test datasets.
* Best Value of K (= `1`)
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>90.750</code></td>
      <td align="center"><code>90.750</code></td>
      <td align="center"><code>90.750</code></td>
      <td align="center"><code>90.744</code></td>
    </tr>
  </tbody>
  </table>

* Other Values of K
  <table>
  <thead>
    <tr>
      <th align="center">Value of K</th>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" rowspan="2"><strong><code>3</code></strong></td>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>96.062</code></td>
      <td align="center"><code>96.063</code></td>
      <td align="center"><code>96.062</code></td>
      <td align="center"><code>96.062</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>93.750</code></td>
      <td align="center"><code>93.716</code></td>
      <td align="center"><code>93.750</code></td>
      <td align="center"><code>93.703</code></td>
    </tr>
    <tr>
      <td align="center" colspan="6"></td>
    </tr>
    <tr>
      <td align="center" rowspan="2"><strong><code>5</code></strong></td>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>94.250</code></td>
      <td align="center"><code>94.259</code></td>
      <td align="center"><code>94.250</code></td>
      <td align="center"><code>94.249</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>92.750</code></td>
      <td align="center"><code>92.736</code></td>
      <td align="center"><code>92.750</code></td>
      <td align="center"><code>92.721</code></td>
    </tr>
    <tr>
      <td align="center" colspan="6"></td>
    </tr>
    <tr>
      <td align="center" rowspan="2"><strong><code>10</code></strong></td>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>94.062</code></td>
      <td align="center"><code>94.109</code></td>
      <td align="center"><code>94.062</code></td>
      <td align="center"><code>94.060</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>95.250</code></td>
      <td align="center"><code>95.302</code></td>
      <td align="center"><code>95.250</code></td>
      <td align="center"><code>95.248</code></td>
    </tr>
  </tbody>
  </table>

## Decision Tree Classifier
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>97.312</code></td>
      <td align="center"><code>97.321</code></td>
      <td align="center"><code>97.312</code></td>
      <td align="center"><code>97.311</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>84.500</code></td>
      <td align="center"><code>84.733</code></td>
      <td align="center"><code>84.500</code></td>
      <td align="center"><code>84.522</code></td>
    </tr>
  </tbody>
  </table>

## Random Forest Classifier
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>86.500</code></td>
      <td align="center"><code>86.304</code></td>
      <td align="center"><code>86.500</code></td>
      <td align="center"><code>86.379</code></td>
    </tr>
  </tbody>
  </table>

## Gaussian Naive Bayes Classifier
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>81.625</code></td>
      <td align="center"><code>82.683</code></td>
      <td align="center"><code>81.625</code></td>
      <td align="center"><code>82.643</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>83.500</code></td>
      <td align="center"><code>83.415</code></td>
      <td align="center"><code>83.500</code></td>
      <td align="center"><code>83.441</code></td>
    </tr>
  </tbody>
  </table>

## SVM (Support Vector Machine)
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>98.500</code></td>
      <td align="center"><code>98.502</code></td>
      <td align="center"><code>98.500</code></td>
      <td align="center"><code>98.500</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>95.000</code></td>
      <td align="center"><code>94.994</code></td>
      <td align="center"><code>95.000</code></td>
      <td align="center"><code>94.994</code></td>
    </tr>
  </tbody>
  </table>

## Logistic Regression
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>98.938</code></td>
      <td align="center"><code>98.938</code></td>
      <td align="center"><code>98.938</code></td>
      <td align="center"><code>98.937</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>96.750</code></td>
      <td align="center"><code>96.778</code></td>
      <td align="center"><code>96.750</code></td>
      <td align="center"><code>96.742</code></td>
    </tr>
  </tbody>
  </table>

## SGD (Stochastic Gradient Descent) Classifier
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>91.562</code></td>
      <td align="center"><code>91.562</code></td>
      <td align="center"><code>91.562</code></td>
      <td align="center"><code>91.562</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>88.750</code></td>
      <td align="center"><code>88.705</code></td>
      <td align="center"><code>88.750</code></td>
      <td align="center"><code>88.727</code></td>
    </tr>
  </tbody>
  </table>

## Neural Network
A neural network with `3` hidden layers was implemented using different activation functions.
  <table>
  <thead>
    <tr>
      <th align="center">Activation Function</th>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" rowspan="2"><strong>ReLU</strong></td>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>97.625</code></td>
      <td align="center"><code>97.632</code></td>
      <td align="center"><code>97.628</code></td>
      <td align="center"><code>97.630</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>90.750</code></td>
      <td align="center"><code>90.689</code></td>
      <td align="center"><code>90.693</code></td>
      <td align="center"><code>90.638</code></td>
    </tr>
    <tr>
      <td align="center" colspan="6"></td>
    </tr>
    <tr>
      <td align="center" rowspan="2"><strong>Tanh</strong></td>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>98.562</code></td>
      <td align="center"><code>98.569</code></td>
      <td align="center"><code>98.563</code></td>
      <td align="center"><code>98.564</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>91.250</code></td>
      <td align="center"><code>91.168</code></td>
      <td align="center"><code>91.203</code></td>
      <td align="center"><code>91.182</code></td>
    </tr>
    <tr>
      <td align="center" colspan="6"></td>
    </tr>
    <tr>
      <td align="center" rowspan="2"><strong>Sigmoid</strong></td>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>98.750</code></td>
      <td align="center"><code>98.766</code></td>
      <td align="center"><code>98.750</code></td>
      <td align="center"><code>98.752</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>94.250</code></td>
      <td align="center"><code>94.128</code></td>
      <td align="center"><code>94.150</code></td>
      <td align="center"><code>94.135</code></td>
    </tr>
  </tbody>
  </table>

## AdaBoost Classifier
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>91.500</code></td>
      <td align="center"><code>91.524</code></td>
      <td align="center"><code>91.500</code></td>
      <td align="center"><code>91.445</code></td>
    </tr>
  </tbody>
  </table>

## Gradient Boosting Classifier
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>92.750</code></td>
      <td align="center"><code>92.841</code></td>
      <td align="center"><code>92.750</code></td>
      <td align="center"><code>92.781</code></td>
    </tr>
  </tbody>
  </table>

## Bagging Classifier
  <table>
  <thead>
    <tr>
      <th align="center"></th>
      <th align="center">Accuracy (in %)</th>
      <th align="center">Precision (in %)</th>
      <th align="center">Recall (in %)</th>
      <th align="center">F1 Score (in %)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>Training Subset</strong></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
      <td align="center"><code>100.000</code></td>
    </tr>
    <tr>
      <td align="center"><strong>Test Subset</strong></td>
      <td align="center"><code>91.250</code></td>
      <td align="center"><code>91.228</code></td>
      <td align="center"><code>91.250</code></td>
      <td align="center"><code>91.236</code></td>
    </tr>
  </tbody>
  </table>
