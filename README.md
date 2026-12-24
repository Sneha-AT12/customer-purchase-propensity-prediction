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
  <img src="https://github.com/Sneha-AT12/customer-purchase-propensity-prediction/blob/main/Images/download.png?raw=true" width="500" alt="Target distribution">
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
  <img src="https://github.com/Sneha-AT12/customer-purchase-propensity-prediction/blob/main/Images/download%20(1).png?raw=true" width="450" alt="Confusion matrix">
</p>
<p align="center"><i>Confusion matrix on the test set: 290 true negatives, 89 false positives, 22 false negatives, 47 true positives.</i></p>

<p align="center">
  <img src="https://github.com/Sneha-AT12/customer-purchase-propensity-prediction/blob/main/Images/download%20(2).png?raw=true" width="500" alt="ROC curve">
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
  <img src="https://github.com/Sneha-AT12/customer-purchase-propensity-prediction/blob/main/Images/download%20(3).png?raw=true" width="700" alt="Feature importance from Logistic Regression">
</p>
<p align="center"><i>Logistic Regression: absolute coefficient for each feature.</i></p>

<p align="center">
  <img src="https://github.com/Sneha-AT12/customer-purchase-propensity-prediction/blob/main/Images/download%20(4).png?raw=true" width="700" alt="Feature importance from Random Forest">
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
