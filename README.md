Customer Churn Prediction with Uplift Modeling

This project looks at customer retention in two steps. First I predict which telecom customers are likely to churn. Then, using a separate email marketing experiment, I check which customers a campaign actually changes the behaviour of, because contacting everyone at risk wastes money on people who would leave anyway or stay anyway.

Data
Telco Customer Churn (7,043 customers, 20 columns), used for the churn models.
Hillstrom Email Marketing (64,000 customers, randomised email vs no email), used for the uplift models. I compare "Womens E-Mail" against "No E-Mail" (42,693 customers) and use website visit as the outcome.

The Telco data has no treatment/control flag, so I kept the uplift part on Hillstrom instead of making one up.

What I did
Cleaned the Telco data (TotalCharges had blank values) and did EDA on churn by contract, tenure and services.
Built a scikit-learn pipeline (imputing, scaling, one-hot encoding) and compared Logistic Regression, Random Forest and XGBoost with stratified 5-fold cross-validation and class weights for the imbalance.
Picked the final model on cross-validated PR-AUC, then checked it once on the test set.
Used SHAP to see what drives churn, overall and for a single customer.
Trained S-Learner, T-Learner and Class Transformation uplift models and compared them with Qini curves and uplift@30%. A plain "lapse risk" model is the baseline.
Simulated profit for each targeting strategy with an assumed value per visit and cost per email.
Put it in a Streamlit app with three pages: churn predictor, uplift simulator, model comparison.
Results

Churn models (test set):

Model	ROC-AUC	PR-AUC	Recall
Logistic Regression	0.8413	0.6326	0.7834
Random Forest	0.8410	0.6449	0.7299
XGBoost	0.8419	0.6585	0.7727

The three models score almost the same on ROC-AUC. XGBoost had the best cross-validated PR-AUC, so it is the one used in the app.

Uplift models (top 30% of customers):

Model	uplift@30%	Qini AUC
S-Learner	0.092	0.0814
T-Learner	0.078	0.0599
Class Transformation	0.077	0.0378
Lapse risk baseline	0.072	0.0316

Profit at a 30% budget (assumed $3 per extra visit and $0.10 per email, adjustable in notebook 06):

Strategy	Customers contacted	Extra visits caused	Cost ($)	Profit ($)
Target everyone	8,539	387.6	853.9	309.0
Random 30%	2,562	117.5	256.2	96.2
S-Learner uplift	2,562	234.6	256.2	447.7
T-Learner uplift	2,562	198.9	256.2	340.4
Class Transformation uplift	2,562	197.2	256.2	335.4
Lapse risk baseline	2,562	185.5	256.2	300.2

At a 30% budget the S-Learner earned about 49% more than targeting by lapse risk and about 45% more than emailing everyone, at roughly 30% of the cost. The T-Learner and Class Transformation also beat the risk baseline, by smaller margins.

What I found in the churn data:about 26.5% of customers churn. Month-to-month customers churn at 42.7%, compared with 11.3% on one-year and 2.8% on two-year contracts, and customers in their first 12 months churn at 47.4% against 9.5% after four years. Fiber optic customers (41.9%) and electronic check payers (45.3%) churn the most, while customers with tech support or online security churn far less (about 15% against 42%). In the SHAP summary for the XGBoost model, a month-to-month contract is the strongest churn driver, followed by short tenure, high monthly charges and having no online security.

Run it

Python 3.11.

python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt

Run the notebooks in notebooks/ in order (01 to 06) with the venv kernel. They save the models and reports used by the app. Then:

python -m streamlit run app/Home.py
Layout
app/        Streamlit app (Home + 3 pages)
data/raw/   telco.csv, hillstrom.csv
models/     saved pipeline and uplift models
notebooks/  01_eda to 06_profit_simulation
reports/    metrics and figures
src/        helper code shared by the notebooks and the app
tests/      a few pytest tests
Limitations
Hillstrom is an email experiment, not telecom churn, so the two parts are linked by the idea, not the data.
The uplift effect is small and I only used one train/test split, so the differences between uplift models and the profit numbers are noisy.
Value per visit and cost per email are assumptions.