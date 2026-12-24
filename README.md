<h1 align="center">🛒 Customer Purchase Propensity Prediction</h1>

<p align="center">
  <b>Which customers are most likely to respond to a marketing offer?</b><br>
  A machine learning project using Python, Scikit-learn, Logistic Regression and Random Forest.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/Seaborn-Visualization-4C72B0" alt="Seaborn">
</p>

<hr>

<h2>📑 Table of Contents</h2>

<ol>
  <li><a href="#overview">Overview</a><br></li>
  <li><a href="#problem">Business Problem</a><br></li>
  <li><a href="#dataset">Dataset</a><br></li>
  <li><a href="#tools">Tools I Used</a><br></li>
  <li><a href="#workflow">Project Workflow</a><br></li>
  <li><a href="#results">Model Results</a><br></li>
  <li><a href="#features">Feature Importance</a><br></li>
  <li><a href="#insights">Key Insights</a><br></li>
  <li><a href="#limits">Limitations and Next Steps</a><br></li>
  <li><a href="#run">How to Run This Project</a><br></li>
  <li><a href="#acknowledgements">Acknowledgements</a><br></li>
  <li><a href="#conclusion">Conclusion</a></li>
</ol>

<hr>

<h1 id="overview">🔎 Overview</h1>

<h3>Welcome to my Customer Purchase Propensity Prediction project.</h3>

<p>
Marketing teams cannot offer every customer a deal, so they need to know <b>who is most likely to respond</b>.
In this project I built a classification model that predicts whether a customer will accept a marketing offer (<code>Response</code> = 1) or not (<code>Response</code> = 0).
The work covers <b>data cleaning, feature engineering, class imbalance handling, model evaluation (confusion matrix, ROC-AUC) and feature importance</b>, and ends with business insights for targeted marketing.
</p>

<br>

<h1 id="problem">📌 Business Problem</h1>

<p>
Only a small share of customers respond to a campaign, and contacting everyone is costly.
The goal is to <b>rank customers by their likelihood to respond</b>, so that a team can focus offers on the right people and understand which customer behaviours matter most.
</p>

<br>

<h1 id="dataset">📦 Dataset</h1>

<p>
A marketing campaign dataset with <b>2,240 customers</b> and <b>29 columns</b> (tab-separated file).
</p>

<table align="center">
  <thead>
    <tr><th align="left">Group</th><th align="left">Columns</th></tr>
  </thead>
  <tbody>
    <tr><td><b>Customer profile</b></td><td>Year_Birth, Education, Marital_Status, Income, Kidhome, Teenhome, Dt_Customer</td></tr>
    <tr><td><b>Spending</b></td><td>MntWines, MntFruits, MntMeatProducts, MntFishProducts, MntSweetProducts, MntGoldProds</td></tr>
    <tr><td><b>Purchase channels</b></td><td>NumDealsPurchases, NumWebPurchases, NumCatalogPurchases, NumStorePurchases, NumWebVisitsMonth</td></tr>
    <tr><td><b>Past campaigns</b></td><td>AcceptedCmp1 to AcceptedCmp5, Complain, Recency</td></tr>
    <tr><td><b>Target</b></td><td><code>Response</code> (1 = accepted the offer, 0 = did not)</td></tr>
  </tbody>
</table>

<p align="center">
  <img src="data:image/png;base64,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" width="500" alt="Target distribution">
</p>
<p align="center"><i>The target is imbalanced: 334 customers responded (14.9%) and 1,906 did not.</i></p>

<br>

<h1 id="tools">🛠️ Tools I Used</h1>

<table align="center">
  <thead>
    <tr><th align="left">Tool</th><th align="left">Purpose</th></tr>
  </thead>
  <tbody>
    <tr><td><b>🐍 Python</b></td><td>Main programming language</td></tr>
    <tr><td><b>🐼 Pandas &amp; NumPy</b></td><td>Data cleaning and feature engineering</td></tr>
    <tr><td><b>📊 Matplotlib &amp; Seaborn</b></td><td>EDA and evaluation charts</td></tr>
    <tr><td><b>🤖 Scikit-learn</b></td><td>Scaling, train/test split, Logistic Regression, Random Forest, metrics</td></tr>
    <tr><td><b>📓 Jupyter / Google Colab</b></td><td>Running the notebook</td></tr>
    <tr><td><b>🔀 Git &amp; GitHub</b></td><td>Version control and sharing the project</td></tr>
  </tbody>
</table>

<br>

<h1 id="workflow">⚙️ Project Workflow</h1>

<ol>
  <li><b>Explore the data:</b> shape, data types, missing values, target balance, income and age distributions, response by education and marital status, spending by product, and a correlation heatmap.</li>
  <br>
  <li><b>Clean the data:</b> filled 24 missing <code>Income</code> values with the median, converted <code>Dt_Customer</code> to a date, and dropped columns with no information (<code>ID</code>, <code>Z_CostContact</code>, <code>Z_Revenue</code>).</li>
  <br>
  <li><b>Engineer features:</b>
    <ul>
      <li><code>Age</code> from birth year</li>
      <li><code>Customer_Tenure_Years</code> from the sign-up date</li>
      <li><code>Total_Spending</code> as the sum of the six product categories</li>
    </ul>
  </li>
  <li><b>Encode categories:</b> one-hot encoding for <code>Education</code> and <code>Marital_Status</code>.</li>
  <br>
  <li><b>Scale numbers:</b> <code>StandardScaler</code> on Income, Recency, Age, Tenure and Total Spending.</li>
  <br>
  <li><b>Split the data:</b> 80% train and 20% test (<code>random_state=42</code>), which gives 1,792 training and 448 test customers.</li>
  <br>
  <li><b>Train models:</b> Logistic Regression with <code>class_weight='balanced'</code> to handle the imbalance, checked with 5-fold cross-validation and a GridSearchCV tuning step. Random Forest was used to compare feature importance.</li>
  <br>
  <li><b>Evaluate:</b> accuracy, confusion matrix, precision, recall, F1, ROC curve, ROC-AUC and a custom probability threshold.</li>
</ol>

<br>

<h1 id="results">📈 Model Results</h1>

<h2>Logistic Regression (balanced classes)</h2>

<table align="center">
  <thead>
    <tr><th align="left">Metric</th><th align="left">Value</th></tr>
  </thead>
  <tbody>
    <tr><td>Test accuracy</td><td>75.2%</td></tr>
    <tr><td>ROC-AUC</td><td>0.817</td></tr>
    <tr><td>5-fold cross-validation accuracy</td><td>78.4%</td></tr>
    <tr><td>Recall for buyers (Response = 1)</td><td>68% (47 of 69 found)</td></tr>
    <tr><td>Precision for buyers</td><td>35%</td></tr>
    <tr><td>F1-score for buyers</td><td>0.46</td></tr>
  </tbody>
</table>

<p align="center">
  <img src="images/2_confusion_matrix.png" width="450" alt="Confusion matrix">
</p>
<p align="center"><i>Confusion matrix on the test set: 290 true negatives, 89 false positives, 22 false negatives, 47 true positives.</i></p>

<p align="center">
  <img src="images/3_roc_curve.png" width="500" alt="ROC curve">
</p>
<p align="center"><i>ROC curve with AUC 0.817, well above the random line.</i></p>

<h3>⚖️ Why accuracy alone is misleading</h3>

<p>
About <b>85%</b> of test customers did not respond, so a model that says "no" for everyone would score about 85% accuracy and find no buyers.
That is why I focus on <b>recall, ROC-AUC and the confusion matrix</b> and used balanced class weights, so the model actually looks for the minority group of buyers.
</p>

<h3>🎚️ Changing the decision threshold</h3>

<table align="center">
  <thead>
    <tr><th align="left">Threshold</th><th align="left">Recall (buyers)</th><th align="left">Precision (buyers)</th><th align="left">Accuracy</th></tr>
  </thead>
  <tbody>
    <tr><td>0.5 (default)</td><td>68%</td><td>35%</td><td>75%</td></tr>
    <tr><td>0.3 (custom)</td><td>96% (66 of 69 found)</td><td>24%</td><td>53%</td></tr>
  </tbody>
</table>

<p>
A lower threshold finds almost every buyer, but it also contacts many people who will not respond.
The right choice depends on the cost of a contact compared with the value of a sale.
</p>

<br>

<h1 id="features">⭐ Feature Importance</h1>

<p>
I compared two views: the <b>Logistic Regression coefficients</b> (direction and strength) and the <b>Random Forest importance</b> (strength only).
</p>

<p align="center">
  <img src="images/4_feature_importance_lr.png" width="700" alt="Feature importance from Logistic Regression">
</p>
<p align="center"><i>Logistic Regression: absolute coefficient for each feature.</i></p>

<p align="center">
  <img src="images/5_feature_importance_rf.png" width="700" alt="Feature importance from Random Forest">
</p>
<p align="center"><i>Random Forest: feature importance.</i></p>

<br>

<h1 id="insights">💡 Key Insights</h1>

<ul>
  <li><b>Recency is the strongest signal in both models.</b> Customers who bought recently are more likely to respond; customers who have been inactive for a long time are less likely.</li>
  <li><b>Customer tenure, income and spending</b> (wine, meat and total spending) are among the top features in the Random Forest.</li>
  <li><b>Past campaign behaviour matters.</b> Customers who accepted earlier campaigns (for example campaigns 3 and 5) are more likely to accept again.</li>
  <li><b>More website visits per month</b> increase the chance of a response in the Logistic Regression, while <b>more store purchases</b> slightly lower it.</li>
  <li><b>Customers with teenagers at home</b> are less likely to respond.</li>
</ul>

<h3>🎯 Business recommendations</h3>

<ol>
  <li>Target <b>recently active</b> customers first.</li>
  <br>
  <li>Prioritise customers who <b>responded to earlier campaigns</b>.</li>
  <br>
  <li>Use the model's <b>probability score</b> to rank customers, and choose the threshold based on campaign cost.</li>
</ol>

<br>

<h1 id="limits">⚠️ Limitations and Next Steps</h1>

<ol>
  <li><b>Small dataset:</b> 2,240 customers, with only 334 buyers.</li>
  <br>
  <li><b>Precision is low (35%):</b> many customers flagged as likely buyers will not respond.</li>
  <br>
  <li><b>Scaling before the split:</b> the scaler was fitted on all data. A stricter version fits it on the training set only.</li>
  <br>
  <li><b>Next steps:</b> compare models on the test set (Random Forest, Gradient Boosting), tune the Random Forest, and deploy a simple scoring app.</li>
</ol>

<br>

<h1 id="run">▶️ How to Run This Project</h1>

<ol>
  <li>Clone the repository and open the notebook in <b>Jupyter</b> or <b>Google Colab</b>.</li>
  <br>
  <li>Install the requirements:</li>
</ol>

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

<ol start="3">
  <li>Change the file path in the first data cell to where you saved <code>marketing_campaign.csv</code>. The data uses a tab separator: <code>pd.read_csv("marketing_campaign.csv", sep="\t")</code>.</li>
  <br>
  <li>Run all cells from top to bottom.</li>
</ol>

<h3>📁 Project Structure</h3>

```text
📦 customer-purchase-propensity-prediction
 ┣ 📂 images/                                   # Charts used in this README
 ┣ 📓 AI_Customer_Purchase_Prediction.ipynb     # Full analysis and modelling
 ┣ 📄 marketing_campaign.csv                    # Raw data (tab-separated)
 ┣ 📄 cleaned_marketing_campaign.csv            # Cleaned data with new features
 ┗ 📄 README.md
```

<br>

<h1 id="acknowledgements">🙏 Acknowledgements</h1>

<p>
The data is a public marketing campaign dataset (Customer Personality Analysis).
The analysis, modelling, charts and written insights in this repository are my own work.
</p>

<br>

<h1 id="conclusion">✅ Conclusion</h1>

<p>
This project shows a complete machine learning workflow for a business problem: cleaning, feature engineering, handling class imbalance, evaluating with the right metrics, and turning model output into marketing advice.
The model reaches an ROC-AUC of 0.82 and finds about two thirds of the customers who respond, and its feature importance points to recency, past campaign response and customer value as the key drivers.
</p>

<hr>

<p align="center">⭐ If you found this project useful, please consider giving it a star!</p>
