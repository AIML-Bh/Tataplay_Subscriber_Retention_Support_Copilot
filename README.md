Tata Play Subscriber Retention & Support Copilot

## Overview

This project uses subscriber and recharge data to study customer churn and support operations. It includes data cleaning, SQL analysis, churn prediction, subscriber segmentation, spend prediction, policy retrieval and a retention support copilot.

## Reproduce

1. Clone the public GitHub repository.
2. Open the project folder in VS Code.
3. Create and activate a Python 3.12 virtual environment.
4. Install the required packages using 'pip install -r requirements.txt'.
5. Run the project scripts from the project folder.

The supplied data generation script is 'generate_data.py'. The project uses the generated data files in the 'data' folder.

## Part A-Data Foundation : Audit, Clean, Store, Query
Audit the Raw Tables:
The dataset contains two main tables: subscribers.csv and recharges.csv.
Both tables were checked using Pandas library in Python.
Studies the Shape of the two tables.
Datatypes of every column in two tables.
Missing value counts and their percentages of every column in two tables.
Duplicated rows in two tables.
Distinct values in two tables.
Missing Values were not filled in Audit.
###  Subscribers Audi Data:
subscribers: 2415
exact duplicate rows: 15
distinct subscribers: 2400
blank age: 99
age values outside 10-100: 6
blank payment mode: 116
Distinct City spellings: 22
Distinct raw auto renew spellings: 6
blank next_cycle_recharge_inr: 516
Missing value Percentage:
subscriber_id               0.00
city                        0.00
plan_id                     0.00
tenure_months               0.00
age                         4.10
payment_mode                4.80
auto_renew                  0.00
add_on_count                0.00
monthly_recharge_inr        0.00
hours_watched_per_week      0.00
hd_hours_per_week           0.00
sports_hours_per_week       0.00
channels_watched            0.00
support_calls_90d           0.00
closure_request_logged      0.00
next_cycle_recharge_inr    21.37
churned                     0.00
###   Recharges Audit data
recharges: 13055
exact duplicate rows: 60
Distinct recharge_ids: 12995
amount_inr values that are not plain numbers: 366
distinct raw status spellings: 6
rows whose subscriber_id does not exist in subscribers.csv.: 10
Missing value Percentage:
recharge_id      0.0
subscriber_id    0.0
recharge_date    0.0
amount_inr       0.0
status           0.0
channel          0.0

## Clean Subscribers
The original subscriber data set contains 2415 rows
I removed duplicated 15 rows,  remaining are 2400 rows.
I standardised the city names by trimming the spaces, changing the text to lower case and mapping the city names to the required format.
Standardised the auto_renew values to Yes or No.
Removed the values for the inappropriate age below 10 or above 100.
Here I'm giving the cleaned data of subscribers. No missing values(null values) are removed, to avoid data leakage.
Original dataset Shape:  (2415, 17)
Shape of the dataset after removing duplicates:  (2400, 17)
Unique cities:  
['Chennai', 'Bengaluru', 'Pune', 'Mumbai', 'Hyderabad', 'Kolkata', 'Delhi']
City counts:
city
Mumbai       524
Delhi        436
Chennai      391
Bengaluru    386
Hyderabad    262
Pune         245
Kolkata      156

Auto-renew counts:
auto_renew
No     1355
Yes    1045

Missing age: 104
Missing payment mode: 114

Churned subscribers: 514
Churn percentage: 21.42 %

The cleaned subscribers data is saved as 'data/clean/subscribers.csv'

## Recharge Data Cleaning
The original dataset contains 13055 rows and 6 columns
Removed 60 exact duplicate records.
Removed 10 recharge records because they are not valid subscribers because they are not present in clean/subscribers.csv.
Changed recharge status values to lowercase
Got the recharge amounts with text: 364
They have to be replace with coresponding subscribers monthly recharge amount
changed he recharged amount to numbers or integers.
Changed the date format.
# Results of Recharge cleaning
original rows: 13055
After duplicate removal: 12995
After removing invalid subscribers recharge data: 12985
Amounts to be corrected: 364
Recharge status counts:
status
success    11442
failed      1422
pending      121
Total successful recharge amount:  6457573 
The cleaned dataset was saved as 'data/clean/recharges.csv'

### Store and Query
Store the Subscribers, Recharges, Plans datasets to SQL Database and Query results
Q1.Revenue by plan:
Inner join to combine subscribers, recharges and plans with subscriber_id and plan_id.
SUM() to claculate total revenue for statue = success
AVG() to calculate average recharge amount.
COUNT(DISTINCT) to count unique subscribers.
GROUP BY plan.
ORDER BY total revenue
# Results of Q1:
 plan_name  total_revenue  average_revenue  subscriber_count
     Premium      1471199.0           860.35               339
    Standard      1323622.0           492.60               559
 Standard HD      1283471.0           645.61               407
Premium Plus      1262398.0          1075.30               228
       Basic       782554.0           326.61               493
  Basic Lite       334329.0           224.83               298

Q2-Subscribers Who Never Successfully Recharged
LEFT JOIN to get all subscribers details.
Filter out the successful recharges.
Check for the NULL values in recharge_id as they confirm Unsuccessfull recharges.
# Results of Q2:
Number of unsuccessful rechrges are 76.
Subscribers among them with zero tenure months 68

Why to use LEFTJOIN instead of INNERJOIN?
Left join gives the subscribers data including those with unsuccessful recharges. Where INNERJOIN preserves only successful recharges.


Q3- Ranking within city
We have to rank the subscribers by the total successful recharges within each city.
We used Common table expression to calculate subscriber recharge total.
SUM() WHERE status=Success to calculate successful recharge amounts.
RANK(), DENSE_RANK() and ROW_NUMBER() window function.
PARTITION BY to rank subscribers independently within each city
# Results:
        city  rank_one_count
0  Bengaluru              10
1    Chennai              10
2      Delhi               5
3  Hyderabad               5
4    Kolkata               2
5     Mumbai               6
6       Pune               4

First four Kolkata subscribers
   city subscriber_id  total_amount  rank_position  dense_rank_position
Kolkata       TP00074        6876.0              1                    1
Kolkata       TP00917        6876.0              1                    1
Kolkata       TP00143        6582.0              3                    2
Kolkata       TP01355        6582.0              3                    2

Which function should be used for exactly one top spender per city?
ROW_NUMBER() because it gives unique row number to subscribers as RANK(),DENSE_RANK() assign same rank to the subscribers which gives multiple subscribers.

Q4- Running Total:
 For subscriber TP00010 list each successful recharge with a running total
 WHERE to filter TP00010 and successful recharges.
 SUM() To calculate total revenue
# results:
Subscriber ID: TP00010
Successful recharge records: 5
Final running total: INR 2,490

NOTE: No missing values are filled or imputed during part A. Imputation will perform in PART B to fit on the training data after train- test split to avoid data leakage


## PART B ---Churn Prediction You can Trust

Task 1: Problem Framing:
 1.  What decision the prediction drive? 
 It will help identify subscribers who may cancel their subscriptions in April 2026 so that retention action can be taken before they leave.
 2. Who acts, and what do they do differently?
 The retention team helps to identify subscribers at risk and decide whom to approach with a retention offer.
 3. What is the exact target column?
 Churned
 4. Is the target a number, a category or absent? 
 It is binary with two values either o or 1.
 5. What a wrong prediction cost? 
 Missing a subscriber who then leaves costs INR 1,200 (lost revenue), offering a retention deal to a subscriber who would have stayed costs INR 300. 

Class Balance Report: ( Shows how many subscribers belong to each target category)
From cleaned subscribers dataset, we have:
Total subscribers  2400  100%
Churned (1)  514  21.42%
Not Churned (0)  1886  78.58%

## Task 2 Build the modelling table, split, and find the leakage
The cleaned subscriber and recharge datasets from Part A were used to create three additional recharge features.

The following features were calculated:
'n_success_6m'----successful recharges for each subscriber 
'n_failed_6m'  ---Number of failed recharges for each subscriber
'recency_days'  ----Number of days from 2026-03-31 to the subscriber's last successful recharge
Subscribers without recharge records were assigned 0 for both 'n_success_6m' and 'n_failed_6m'. Missing values in 'recency_days' were retained when a subscriber had no successful recharge.

Results:
- Original subscriber dataset: 2,400 rows and 17 columns.
- Modelling table after adding the three recharge features: 2,400 rows and 20 columns.
- Subscribers without recharge records: 68.
- All successful recharge counts for these subscribers were zero.
- All failed recharge counts for these subscribers were zero.
- Missing `recency_days` values: 76.

Numeric Features
1. `tenure_months`
2. `age`
3. `add_on_count`
4. `monthly_recharge_inr`
5. `hours_watched_per_week`
6. `hd_hours_per_week`
7. `sports_hours_per_week`
8. `channels_watched`
9. `support_calls_90d`
10. `n_success_6m`
11. `n_failed_6m`
12. `recency_days`

Categorical Features:
1. `city`
2. `plan_id`
3. `payment_mode`
4. `auto_renew`

A total of 16 modelling features were selected.

## Task2(b) — Train, Validation and Test Split

The modelling dataset was divided into three sets using 'train_test_split'.

First, 20% of the data was held out as the test set using 'test_size=0.2', 'stratify=y' and 'random_state=42'.

The remaining 80% was divided into training and validation sets using 'test_size=0.25', 'stratify=y_train_val' and 'random_state=42'.
Results:
Training rows: 1440
Validation rows: 480
Test rows: 480
Training churners: 308
Validation churners: 103
Test churners: 103

- Training set: Used to fit preprocessing steps and train machine-learning models.
- Validation set: Used to compare models, tune model parameters and select the prediction threshold.
- Test set: Used only for the final evaluation after model selection and threshold selection are complete.

Task 2(c) — Data Leakage Experiment

The data dictionary's Known when information identifies two columns that would not exist at prediction time:

1. closure_request_logged — categorical feature.
2. next_cycle_recharge_inr — numeric feature.

These two columns were excluded from the final modelling features.

To demonstrate the effect of data leakage, two Random Forest models were trained using the same training and validation split.

Both experiments used:
- n_estimators=100
- random_state=42
- Median imputation for missing numeric values.
- Most frequent value imputation for missing categorical values.

Missing values in next_cycle_recharge_inr were retained and handled by the median imputer.

Random Forest with leakage:
Validation accuracy: 0.983
Validation churn F1: 0.961

Random Forest without leakage:
Validation accuracy: 0.823
Validation churn F1: 0.514

The model with leakage cannot be shipped because 'closure_request_logged' and 'next_cycle_recharge_inr' contain information that would not be available at prediction time. Its unusually high validation scores are misleading and do not represent realistic churn prediction performance.

## Task 3 — Preprocessing
 A ColumnTransformer was used to preprocess the numeric and categorical features.

Numeric preprocessing:
- Missing values were filled using SimpleImputer with the median strategy.
- StandardScaler was applied to scale numeric features.

Categorical preprocessing:
- Missing values were filled using SimpleImputer with the most frequent strategy.
- OneHotEncoder was applied with handle_unknown="ignore".

The preprocessing pipeline was fitted only on the training dataset. The same fitted preprocessing steps are included in the machine-learning pipelines.
Results:
Transformed training shape: (1440, 31)
Number of output features: 31
Learned median age: 38.0
Scaler mean tenure: 22.65277777777778
Full-data mean tenure: 22.46
Missing values after preprocessing: 0

The scaler mean tenure differs from the full-data mean because the scaler was fitted only on the training data. Validation and test data were not used to learn preprocessing statistics.

No missing values remained after the preprocessing transformation.

## Task 4: Baseline, Simple Models and Overfitting

### 1. Majority Class Baseline

The majority class baseline always predicts that the subscribers will stay (churned = 0).

Results:

- Validation accuracy: 0.785
- Validation churn F1: 0.000

### 2. Logistic Regression

I used LogisticRegression with max_iter=1000 to predict the subscribers who may churn.

The preprocessing steps and Logistic Regression model were combined using Pipeline.

Results:

- Validation accuracy: 0.833
- Validation precision: 0.646
- Validation recall: 0.495
- Validation churn F1: 0.560

### 3. Decision Tree and Random Forest

I trained an unrestricted Decision Tree using random_state=42.

I also trained a Random Forest using n_estimators=100 and random_state=42.

Results:

| Model | Training accuracy | Validation churn F1 |
|---|---:|---:|
| Decision Tree | 1.000 | 0.459 |
| Random Forest | 1.000 | 0.514 |

### 4. Decision Tree Maximum Depth

I tested the Decision Tree with max_depth values from 1 to 10 to compare the training accuracy and validation churn F1.

Results:

| Max depth | Training accuracy | Validation churn F1 |
|---|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The best validation churn F1 was 0.545 at max_depth=6.

As the tree depth increases, training accuracy increases from 0.815 to 0.957, but validation F1 decreases after reaching its highest value at depth 6.

This shows overfitting because the Decision Tree learns patterns from the training data that do not perform as well on unseen data. A greedy tree selects the best split at each step, which can lead to learning specific details of the training data instead of general patterns.

## Task 5 — Tune with cross-validation
I used StratifiedKFold with 5 folds, shuffle=True and random_state=42 for cross-validation.

GridSearchCV was used to tune Logistic Regression and Random Forest. Both models were tuned using the training dataset only. The scoring method used was F1.

Logistic Regression:

The C values tested were 0.01, 0.1, 1, 10 and 100.

Results:
- Best parameter: C = 100
- Best mean CV F1: 0.507
- CV F1 standard deviation: 0.035
Random Forest:

The following parameter values were tested:
- n_estimators: 50, 100, 150
- max_depth: 3, 4, 5, 6, 8
- max_features: 3, 4, 5
There were 45 parameter combinations and 225 model fits using 5-fold cross-validation.

Results:
- Best n_estimators: 100
- Best max_depth: 8
- Best max_features: 5
- Best mean CV F1: 0.439
- CV F1 standard deviation: 0.061
Logistic Regression had a lower standard deviation (0.035) compared to Random Forest (0.061). This means Logistic Regression gave more consistent F1 scores across the five folds.

##  Task 6 — Choose the alert threshold by cost, then evaluate once on the test set
I tested prediction thresholds from 0.10 to 0.90 with an interval of 0.05 using the validation dataset.

The business cost was calculated using the following rules:

- False Negative (FN): INR 1,200
- False Positive (FP): INR 300

Logistic Regression:

Results:
- Best threshold: 0.20
- Lowest validation cost: INR 56,400

Random Forest:

Results:
- Best threshold: 0.30
- Lowest validation cost: INR 53,100

Random Forest gave the lowest validation cost at a threshold of 0.30, while Logistic Regression gave the lowest validation cost at a threshold of 0.20.

Test Results:

Metric

Logistic Regression

Random Forest

TN

275

310

FP

102

67

FN

17

29

TP

86

74

Precision

0.457

0.525

Recall

0.835

0.718

F1

0.591

0.607

Test cost

INR 51,000

INR 54,900

Business Cost Comparison:

No retention action: INR 123,600

Offer everyone: INR 113,100

Selected Random Forest: INR 54,900

Random Forest was selected based on its lower validation cost, not its test result. Its test recall of 0.718 and F1 of 0.607 meet the assignment requirements. Its test cost is approximately 55.6% lower than the cost of taking no retention action.

###  Task 7: Explain, Persist and Score

1. Important Features of Random Forest

The top 5 important features are:

 Feature  Importance 

 num__support_calls_90d  0.196122 
 num__recency_days  0.090646 
 num__tenure_months  0.081846 
 num__n_success_6m  0.078591 
 num__hd_hours_per_week  0.066802 

'support_calls_90d' is the most important feature for predicting churn.

2. Selected Logistic Regression coefficients:
                   feature  coefficient
30     cat__auto_renew_Yes    -1.323716
8   num__support_calls_90d     1.074682
0       num__tenure_months    -0.511159
29      cat__auto_renew_No     0.288989
10        num__n_failed_6m     0.211074

support_calls_90d: More support calls are associated with higher churn likelihood.

tenure_months: Longer subscriber tenure is associated with lower churn likelihood.

n_failed_6m: More failed recharges are associated with higher churn likelihood.

3. Saving and Loading the Model

The selected Random Forest model was saved as:

'outputs/churn_model.joblib'

The model was loaded again and its predictions were compared.

Result: Predictions match after loading: True.

4. Test Scores

Test subscriber scores were saved in 'outputs/test_scores.csv'.

Results:
- Total rows: 480
- Total columns: 3
- Columns: subscriber_id, churn_probability, churned

5. Training, Validation and Test Data Usage

1. Training data: Used for preprocessing, model training and cross-validation.
2. Validation data: Used for model comparison and threshold selection.
3. Test data:Used only for final model evaluation and generating test scores.

No imputer, scaler or encoder was fitted using test rows. The threshold search was performed using validation data only. Test data was not used for model training, preprocessing or threshold selection.


##  Part C — Segments, Spend Model and Revenue at Risk 

Task 1:Cluster with K-means:
K-means clustering was performed using the following three features:
- tenure_months
- hours_watched_per_week
- monthly_recharge_inr
StandardScaler was used to standardise the features.

K values from 2 to 8 were tested using KMeans with n_init=10 and random_state=42.

Results:
K	Inertia	Silhouette Score
2	3728.219	0.420
3	2812.958	0.346
4	2193.933	0.340
5	1781.092	0.343
6	1502.476	0.344
7	1292.830	0.364
8	1191.417	0.336K=4 was selected based on the elbow method, silhouette scores and business interpretation.

As K increases, inertia decreases because more clusters allow subscribers to be closer to their cluster centres. K=2 has the highest silhouette score because its two groups are better separated, but this does not provide enough detail for business segmentation. Therefore, K=4 was selected using the elbow method, silhouette scores and business interpretability.

Task2: Profile, name and assign:
Four segments were created using K=4.

Segment Profile:
Segment ID	Subscribers	Mean Tenure	Mean Weekly Hours	Mean Monthly Recharge	Churn Rate
0	593	23.58	7.08	301.33	22%
1	543	34.16	22.24	559.73	13%
2	480	34.20	33.64	942.32	11%
3	784	6.32	14.85	513.51	33%Segment Names and Actions:
- Light Viewers: Offer suitable plan upgrades.
- Loyal Regular Viewers: Encourage continued subscription.
- Premium: Provide premium retention benefits.
- At-Risk: Prioritise retention outreach.
Premium has the highest average monthly recharge of INR 942.32. At-Risk has the highest churn rate of 33%.

A new subscriber with tenure 4 months, 15 weekly viewing hours and monthly recharge INR 520 was assigned to the At-Risk segment. The nearest centroid distance was 0.1529. The K-means prediction also returned segment 3, confirming the manual calculation.

The segment assignments were saved in outputs/segments.csv with 2400 rows.

Task 3: Collinearity, and a spend model with Ridge and Lasso
a) Correlation Analysis

The following feature pairs had absolute correlation above 0.9:
- hours_watched_per_week and hd_hours_per_week: 0.979
- hours_watched_per_week and sports_hours_per_week: 0.947
- hours_watched_per_week and channels_watched: 0.938
- hd_hours_per_week and sports_hours_per_week: 0.927
- hd_hours_per_week and channels_watched: 0.921
The correlation between sports_hours_per_week and channels_watched was 0.891, which is below the 0.9 threshold.

b) Spend Prediction Models

Only subscribers who did not churn were used to train the spend prediction models.

The target variable was next_cycle_recharge_inr. Seven input features were used.

The data was split into 1508 training rows and 378 testing rows.

StandardScaler was used in the model pipelines. Ridge and Lasso alpha values were selected using 5-fold GridSearchCV with R2 scoring.

Results:
Model	Best Alpha	CV R2	Test R2	MAE	RMSE
Linear Regression	Not applicable	0.9941	0.993	20.16	24.70
Ridge Regression	0.01	0.9941	0.993	20.16	24.70
Lasso Regression	0.1	0.9941	0.993	20.11	24.65c) Lasso Zero Coefficients

Lasso reduced the coefficients of the following features to zero:
- tenure_months
- hours_watched_per_week
- channels_watched
These features have overlapping information with other features. Lasso removes their contribution while keeping the other useful features in the model.

d) Coefficient Stability

Five different 80% samples of the training data were used to check coefficient stability.

Results:
- Linear Regression standard deviation: 1.9451
- Ridge Regression standard deviation: 0.8955
Ridge Regression has a lower standard deviation than Linear Regression. This means its coefficient for hours_watched_per_week changes less across the five samples, so Ridge gives a more stable coefficient.

Task 4: Revenue at risk:
The best Ridge model was used to predict next-cycle recharge amounts for all 480 Part B test subscribers, including subscribers who churned.

Revenue at risk was calculated using churn probability multiplied by predicted next-cycle recharge.

The top 15 subscribers were selected and saved in outputs/retention_priority.csv.

Results:
- Subscribers in priority list: 15
- Total revenue at risk: INR 8,716.53
- Actually churned subscribers: 15
The priority list was created using test-set subscribers whose outcomes were already known. It illustrates the revenue-at-risk method and is not a forward-looking evaluation.

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

Task 1:A reliable client for the chat API:
I created src/llm_client.py to send messages to the supplied offline mock LLM.

The function call_llm() sends the model name, messages, temperature and maximum token count. It also builds the Authorization and Content-Type headers.

The client uses mock_llm.post() by default. It retries only when the response status is 429, with a maximum of 3 retries. It raises an error for status codes 400, 401 and 404.

I also added an optional live mode. When LLM_MODE=live is set, the client uses requests.post(). The live URL is read from LLM_URL and the API key is read from LLM_API_KEY environment variables. No real API key is stored in the code. No live API call was made during this project.

Results:
1. Request without an Authorization header returned 401.
2. Request to an incorrect URL returned 404.
3. Used max_tokens=3.
   The client detected finish_reason="length" and printed the truncation note.
   Returned response: I am.
4. Model has no memory: Asking "What is my
 name?" without previous conversation returned: I do not know your name.
 Sending "My name is Asha." and the earlier assistant reply in the same messages list returned: Your name is Asha.
5. Rate limit:
   Reset the mock before the test.
   Made 30 simple calls. The client recovered from exactly 3 rate-limited responses.
   Total calls to mock: 33.

The tests confirmed that the client works with the supplied offline mock and handles the required responses.

Task 2: Prompt design and few-shot classification

I used LangChain ChatPromptTemplate and StrOutputParser to create three ticket classification prompts.

The 146 readable tickets were used for classification. Four tickets containing ... were excluded. I used all 13 examples from few_shot_examples.csv for the few-shot prompt.

Results:
 Weak prompt:
 Valid labels: 0 out of 146
 Correct predictions: 0 out of 146
 Accuracy: 0%
 
 Strong zero-shot prompt:
 Valid labels: 146 out of 146
 Correct predictions: 123 out of 146
 Accuracy: 84.25%
 
 Few-shot prompt:
 Valid labels: 146 out of 146
 Correct predictions: 142 out of 146
 Accuracy: 97.26%

Each prompt experiment recovered 18 rate-limited calls. Each experiment made 164 total calls to the mock API.

The few-shot prompt gave the highest accuracy. It improved accuracy by 13.01 percentage points compared to the strong zero-shot prompt.

Incorrect few-shot predictions:
There were four incorrect predictions:
T0041: Actual plan_change, predicted billing.
T0094: Actual cancellation, predicted signal.
T0110: Actual signal, predicted cancellation.
T0136: Actual signal, predicted cancellation.

Three errors involved cancellation and signal confusion. One cancellation request mentioned a freezing picture and was predicted as signal. Two signal requests said the customer did not want to cancel but were predicted as cancellation. The remaining error was a plan change request predicted as billing because it also mentioned a recharge.

Prompt improvement:

When a ticket mentions more than one issue, classify it based on the customer's main request rather than individual keywords. If the customer reports a signal problem while saying they do not want to cancel, classify it as signal; if the customer asks to move to another plan, classify it as plan_change even when a recharge is mentioned.

Chain-of-thought prompting:

Chain-of-thought prompting can be useful for complex tasks that need multiple reasoning steps, because it allows the model to work through the problem before giving an answer. For this ticket classification task, extra reasoning tokens are not necessary because the model only needs to select one of four labels, and the few-shot prompt already achieved 97.26% accuracy.

The classification results were saved in outputs/ticket_classification.csv with the columns ticket_id, true_category, zero_shot and few_shot.

Task 3: Validated structured extraction with retry and graceful failure

I created 'src/ticket_extraction.py' to extract structured information from support tickets using Pydantic.

I created a 'TicketRecord' model with the following fields:

- subscriber_id: Optional string
- category: billing, signal, plan_change, cancellation or other
- urgency: Integer from 1 to 5
- wants_refund: Boolean

Manual validation tests:

1. String urgency "3" was converted to integer '3'.
2. Urgency value '9' failed validation.
3. Category "refund" failed validation because it is not an allowed category.

I used PydanticOutputParser to provide the required JSON format instructions to the LLM. The ticket text was passed as the human message.

If the model response failed parsing or validation, the program retried up to 2 times. The previous model response and validation error were included in the next request. Tickets that still failed were marked for manual review.

Results:

- Total tickets processed: 150
- Valid on first attempt: 118
- Valid after one retry: 28
- Manual review: 4
- Recovered rate limits: 23

First-attempt failures:

- Invalid JSON: 16 (12 chatty responses and 4 unreadable tickets)
- Schema validation failures: 16 (6 invalid urgency values and 10 invalid categories)

Among the 146 valid records:

- Wants refund = True: 31
- Missing subscriber ID: 75

The results were saved in 'outputs/ticket_extractions.jsonl'. The file contains 150 records with ticket ID, status, number of attempts and extracted record.

For production use, tickets marked for manual review should be sent to a support team for checking. The system should not guess missing or invalid information. The corrected information can then be reviewed and processed again.

Task 5: Retrieval-augmented policy assistant:
I evaluated the retrieval system using 16 questions from policy_eval.csv.

Total questions: 16

Answerable questions: 12

Unanswerable questions: 4

Top 1 retrieval accuracy: 12/12

Top 3 retrieval accuracy: 12/12

Mean similarity for answerable questions: 0.514

Mean similarity for unanswerable questions: 0.155

Similarity threshold: 0.31885

The system returned the correct policy-based answers for all 12 answerable questions. It returned the required fallback sentence for all 4 unanswerable questions.

Keyword baseline:

Correct policy files: 9/12

Accuracy: 75%

Semantic retrieval performed better because it can match the meaning of a question even when the wording is different from the policy document. Keyword matching depends on shared words and can select the wrong policy when different documents contain similar words.

Unanswerable question analysis:

The unanswerable question with the highest similarity was "Is international roaming available on the mobile app?"

Retrieved policy: plan_change_policy.txt

Similarity: 0.304

Threshold: 0.31885

The question was related to subscription plans, but the retrieved policy did not contain information about international roaming availability. The threshold prevented the assistant from giving an unsupported answer.

Smaller chunk experiment:

I repeated the experiment using a chunk size of 200 characters and an overlap of 30 characters.

Total chunks: 25

Top 1 retrieval: 12/12

Top 3 retrieval: 12/12

Expected facts found in top 3 chunks: 11/12

Grounded answers containing expected facts: 8/12

The smaller chunks increased the number of chunks from 13 to 25. Some chunks contained incomplete sentences and missing context, which reduced the number of grounded answers containing the expected facts.

The original 400-character chunks performed better for answer generation because they retained more complete policy information.

Ungrounded answer comparison:

Without retrieved policy context, all 16 questions received the same unsupported response from the mock LLM. This shows why policy retrieval and the similarity threshold are important for providing grounded answers.

The results were saved in outputs/rag_eval.csv.

Task 5: The Retention Copilot:
I created src/copilot.py to generate retention briefs for the 15 subscribers in outputs/retention_priority.csv.

The Copilot reads subscriber information and failed recharge counts from the SQLite database. It uses the shared feature-building function from Part B to calculate recharge features and prepares the same 16 features used by the saved Random Forest model.

The model re-scores each subscriber. I checked that the new churn probability matches the probability in the priority file to 4 decimal places.

Risk bands were assigned using these thresholds:

High: churn probability >= 0.40

Medium: churn probability >= 0.20 and < 0.40

Low: churn probability < 0.20

The Copilot also reads the subscriber segment from outputs/segments.csv and retrieves the top 3 relevant policy chunks from the policy assistant.

A Pydantic model was used to validate the generated retention brief. It checks the subscriber ID, risk band, recommended action and policy source. The output was saved in JSONL format.

Results:

Total subscribers processed: 15

Valid briefs: 15

Manual review: 0

All 15 briefs were completed on the first attempt.

All re-scored probabilities matched the original priority file probabilities.

Risk band counts:

High: 14

Medium: 1

Low: 0

Recommended action counts:

Auto-renew setup call and 7-day grace extension: 4

15% loyalty discount: 4

Free add-on pack for 2 months: 6

No retention offer: 1

All 15 briefs used retention_offers_policy.txt as the validated policy source.

The output file outputs/retention_briefs.jsonl was checked. It contains 15 valid JSON records, and all records have a validated brief.

## Limitations and Next Steps

Limitations:

1. The project uses synthetic subscriber and recharge data. Real customer behaviour may be different.
2. The churn prediction uses one reporting date, 31 March 2026. Subscriber behaviour can change over time.
3. The project uses a deterministic mock LLM. Its responses may not represent the behaviour of a real language model.
4. The retention priority list was created using the available test scores. A production system should generate and validate priorities using current subscriber data.
5. The retrieval threshold has a small margin between the lowest answerable question and the highest unanswerable question. More policy questions should be tested to check how well the threshold works.

Next Steps:

1. Test the churn model using new subscriber data from a later period.
2. Evaluate the model with real customer data, if approved and available.
3. Test the policy assistant with more answerable and unanswerable questions.
4. Review manual cases and incorrect ticket classifications to improve the prompts.
5. Test the Copilot with a real LLM endpoint after configuring secure API credentials.