# What the assistant knows about the inside of the project

The "This project" option on the "Ask a question" page reads this file, docs/assistant_guide.md and the Python files themselves.
Correct a fact here and restart the dashboard to change its answers. Names in curly brackets are filled in from the `results` folder.

## Who made this project? Whose project is it, for which class and teacher?
This is the Machine Learning Lab project of Zarmeen Abdullah, BS AI, Group B. The teacher is Ms. Faiza. The title is Electricity Theft Detection Using Machine Learning.

## Which files are in the project? What is in each file and folder? What is the structure?
These are the main files:
- app.py: the dashboard with its six pages
- prepare_data.py: step 1, downloads and cleans the dataset
- train.py: step 2, trains and compares the six models
- make_figures.py: step 3, draws the charts and writes the sample file
- etd/data.py: cleaning, daily to monthly, reading uploaded files
- etd/features.py: calculates the features
- etd/models.py: the six models, thresholds and measures
- etd/risk.py: the risk score, the levels and the reasons
- etd/report.py: the Excel report
- etd/assistant.py and etd/inside.py: this assistant
- notebooks, results, models, docs, tests: the notebook, result tables and charts, saved models, report and tests

## How does the program work step by step? What is the pipeline, the flow from data to result?
The program works in this order:
- prepare_data.py cleans the daily readings and combines them into months
- etd/features.py measures the features of each consumer
- train.py trains six models, compares them and saves the best one in models/model.joblib
- app.py opens a file, repeats the same cleaning and the same features, and asks the saved model for each consumer
- etd/risk.py turns the model output into a score from 0 to 100 and a Low, Medium or High level
- the dashboard shows the inspection list, the charts and the Excel report

## Which tools, technologies, libraries and programming language were used?
The project is written in Python and uses these libraries:
- pandas and NumPy: cleaning the data and calculating features
- scikit-learn: five of the six models and the measures
- XGBoost: the selected model
- Streamlit: the dashboard
- Matplotlib and seaborn: the charts
- openpyxl: the Excel report
- pytest: the automated tests
- Ollama: the language model of this assistant

## How do I run or start the project? How is it installed on another computer?
To open the dashboard on Windows:
- extract the zip file to a normal folder
- install Python 3.11 and tick "Add python.exe to PATH"
- double-click run_app.bat; the first start needs internet and takes several minutes
- for the chat, install Ollama and run: ollama pull llama3.2:3b

## How do I train the model again? Which commands repeat the training?
Run these commands in the project folder, in this order:
- python prepare_data.py downloads and cleans the dataset (about 52 MB)
- python train.py trains and compares the six models
- python make_figures.py draws the charts and the sample file
- python -m pytest runs the tests
- python train.py --tune also repeats the search for the settings

## Which settings, parameters or hyperparameters does each model use?
These settings gave the best result in cross-validation on the training data:
{settings}

## What are the test results of each model? What is the accuracy, precision, recall, F1 or ROC-AUC of Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost and Isolation Forest?
Results on {n_test} test consumers the models never saw:
{results}

## How were the settings or hyperparameters chosen? What is tuning and cross-validation?
For each supervised model several settings were tried with 3-fold cross-validation on the training data: it is split into three parts, and each part is used once for checking and twice for learning. The settings with the best average PR-AUC were kept. The test data was not used. The function is tune in train.py.

## How were the cut-offs or thresholds for Medium and High chosen?
Both cut-offs come from the validation data. High starts where the F1-score is best, at a model output of {t_high}. Medium starts where Medium and High together catch 70% of the theft cases, at a model output of {t_medium}. The score is stretched so that these two points are always {high_from} and {medium_from}.

## How is the class imbalance handled? Theft is rare, so what was done?
Logistic Regression, Decision Tree, Random Forest and SVM give theft cases more weight in training. XGBoost is trained without extra weights and relies on its decision threshold. The models were judged with PR-AUC, F1-score, precision and recall, because accuracy is misleading when theft is rare.

## How many consumers were removed in cleaning? Which cleaning steps and counts?
The dataset had {raw} consumers, and {clean} were left for modelling ({clean_theft} labelled theft). The steps were:
{cleaning}

## Which changes did the teacher Ms. Faiza request at approval? Where are the requested changes?
The topic was approved with these changes, and all of them are done:
- name the dataset: State Grid Corporation of China
- sudden drops in monthly consumption: etd/features.py
- zero-consumption months: etd/features.py
- highest and lowest monthly use: etd/features.py
- compare summer and winter patterns: etd/features.py and the page Consumption patterns
- risk score with low, medium and high suspicion: etd/risk.py
- compare supervised models with Isolation Forest: train.py and the page How well does it work?
- separate results for low-, medium- and high-use consumers: train.py and the same page

## What are the objectives, aim or goal of the project?
The objectives come from the approved proposal:
- study the consumption patterns linked to theft
- collect and clean a dataset
- develop models that identify suspicious patterns
- compare the algorithms
- separate normal from suspicious consumers
- build a user-friendly dashboard
- reduce unnecessary inspections

## Why is this project needed? What problem does it solve?
Electricity theft costs distribution companies money and makes the supply less reliable. A company has far more connections than it can visit, and random visits waste most of the work. The project ranks consumers from their past consumption, so inspectors know whom to check first.

## Did the requested features help? What does the ablation show?
With only the level, variability and trend features the cross-validated PR-AUC is {core}. With all features it is {all}. Each requested group raises it on average, but the gain from a single group is uncertain, because the scores vary between the folds.

## Which features or signs matter most? What is the feature importance?
These numbers show how much PR-AUC is lost on the validation data when a group is shuffled; a larger loss means a more important group:
{importance}

## How certain are the results? What is the confidence interval?
On the test data the 95% confidence interval is {ci_roc} for the ROC-AUC and {ci_f1} for the F1-score. They were calculated by drawing the test consumers 500 times at random with replacement (bootstrap).

## Which pages does the dashboard have? What does each page show?
The dashboard has six pages:
- Find suspicious consumers: counts, filters, the inspection list and the Excel or CSV report
- Look at one consumer: the monthly chart, what stands out and what moved the score
- Consumption patterns: suspicion levels and consumer types compared by season and warning signs
- Ask a question: this chat
- How well does it work?: the test results of all six models
- About: how the system works and its limits

## What is in the notebook?
notebooks/theft_detection.ipynb shows the whole project step by step with its results: data collection, preprocessing, exploratory analysis, model development, evaluation, the system and the conclusion.

## What is in the Excel report?
The Excel report has two sheets. Summary shows the source, the model and the number of consumers at each level. Consumers to inspect lists each consumer with the risk score, the level, average, highest and lowest use, zero months, sudden drops, summer and winter use and what stands out. High is red and Medium is orange.

## How was the project tested? What do the automated tests check?
The automated tests are in the folder tests. They check that drops, zero months and seasons are measured correctly, that a missing month is never counted as zero use, that the score follows the model's order, that every page opens, and that the assistant removes sentences with wrong numbers. Run them with python -m pytest.

## Why was XGBoost chosen and not deep learning or a neural network?
The proposal compares five supervised models with Isolation Forest, and XGBoost had the best PR-AUC on the validation data. The input is a table of measured features, where tree models usually do well, train quickly and show what moved a score. A neural network was not tried in this project.

## What is the future work? How can the project be improved next?
The most useful next steps are to retrain on inspection results from a local company, to use daily readings where they exist, and to add information such as tariff, consumer type and transformer-level losses, which could help with low-use consumers.

## Which references, papers or related work does the project use?
These are the sources in the report:
- Depuru, Wang and Devabhaktuni (2011): causes of electricity theft and ways to detect it
- Nagi and others (2010): Support Vector Machines to choose customers for inspection
- Zheng and others (2018): a neural network on daily readings, and the dataset used here
- Pedregosa and others (2011): scikit-learn

## How does the code find sudden drops? How is a drop detected or calculated?
For each pair of neighbouring months that both have a reading, the code calculates how much the use fell as a share of the month before. A fall of 50% or more is a sudden drop. Falls that start from less than 10% of the consumer's average are ignored, because 2 kWh to 0 is not a meaningful drop. The features are the largest drop, its size compared with the average, the share of months with a sudden drop, and the largest fall between two 3-month periods.
Code: build_features / sudden drops

## How does the code find zero-consumption months? How is zero use counted or calculated?
A month counts as zero when it has a reading and the use is 0. A missing month is never counted as zero. The features are the share of zero months, the longest run of zero months in a row, and the share of months under 10% of the consumer's own median.
Code: build_features / zero-consumption

## How does the code compare summer and winter? How are the seasons calculated?
Summer is the average use of June to August and winter is the average of December to February. The code then measures the ratio between the two and the gap compared with the consumer's average. Spring and autumn are also compared with the average.
Code: build_features / summer vs winter

## How does the code calculate the risk score, level or band?
The model gives each consumer an output between 0 and 1. The code stretches it with straight lines: an output of {t_medium} becomes {medium_from} and an output of {t_high} becomes {high_from}. The result is rounded down to one decimal, so a Medium score is never shown as {high_from}. The order of the consumers does not change.
Code: risk_score

## How does the code clean the data? How are duplicates, empty consumers and spikes removed?
The function prepare_sgcc works in this order: negative readings become missing; consumers without readings are removed; of identical consumers one copy is kept, or none if their labels contradict each other; daily readings above 3 times the consumer's own 99th percentile are capped; days are combined into months; consumers with fewer than 6 usable months are removed; and connections with zero use in every month are set aside.
Code: prepare_sgcc

## How does the code turn daily readings into months? How is monthly consumption calculated?
The code takes the average daily use of a month and multiplies it by the number of days in that month. A month needs at least 10 daily readings, otherwise it is treated as missing.
Code: daily_to_monthly

## How does the code build and train XGBoost and the other models? How are missing feature values filled and normalised?
Every model is a small pipeline. First, gaps in the features are filled with the median of the training data. Then the features are normalised, but only for Logistic Regression, SVM and Isolation Forest, which need it. Last comes the model itself with its settings.
Code: make_model

## How does the code split the data into train, validation and test?
The code calls train_test_split twice. First 20% of the consumers are kept for the test. Then 25% of the rest become the validation part. That gives 60% training, 20% validation and 20% test. The share of theft is kept equal in all parts, and the random seed is fixed at 42, so the split is always the same.
Code: main / 60 / 20 / 20

## How does the code choose the reasons or warning signs, what stands out?
The reasons are fixed rules, not AI. The code adds a sentence when a consumer has a zero month, a drop of 50% or more, a 3-month period at least 50% below the one before, a last half-year far above or below earlier use, a highest month of 4 times the average or more, or one season far above the other.
Code: reasons

## How does the code choose the best F1 threshold for High?
The function tries every possible cut-off on the validation data. For each one it calculates precision and recall, and from them the F1-score: 2 x precision x recall / (precision + recall). It returns the cut-off with the highest F1-score. The tiny number 1e-12 only prevents a division by zero.
Code: best_f1_threshold

## How does the code choose the recall threshold for Medium?
The function goes through the possible cut-offs on the validation data and returns the highest one that still catches the wanted share of theft cases, here 70%. A higher cut-off means fewer consumers to visit, so it takes the highest that is good enough.
Code: recall_threshold

## How does the code calculate the metrics accuracy, precision, recall and F1?
Consumers at or above the cut-off are counted as suspected theft and compared with the real labels. Accuracy is the share of all correct answers. Precision is the share of suspected consumers that are labelled theft. Recall is the share of theft cases that were found. F1 combines precision and recall. ROC-AUC and PR-AUC judge the order of the scores without a cut-off.
Code: metrics

## How does the code calculate the score drivers, what moved the score up or down?
XGBoost can split its output for one consumer into a contribution of each feature. The code adds up the contributions of the features in the same group, such as sudden drops or zero months. A positive value pushed the score up and a negative value pushed it down.
Code: score_drivers

## How does the code calculate the bootstrap confidence interval?
The code draws the test consumers 500 times at random with replacement and calculates the measures each time. The middle 95% of the results is the confidence interval.
Code: bootstrap

## How does the code tune the settings?
The code tries every setting in the list SEARCH with 3-fold cross-validation on the training data, sorts them by average PR-AUC and saves the best setting of each model in results/best_params.json.
Code: tune

## How does the code cap spikes?
For each consumer the code finds the 99th percentile of the daily readings above zero. A reading higher than 3 times that value is replaced by that limit, because it is almost certainly a meter or recording error.
Code: cap_spikes

## How does the code group consumers into low, medium and high use?
The average monthly use of the training consumers is cut into three equal parts. The cut-offs are {cut_low} and {cut_high} kWh per month. Every consumer is then placed in the low, medium or high-use group.
Code: use_group

## How does the code read uploaded files, wide and long?
The function looks for the consumer ID column first. If there is a date column and a kWh column, the file is long, with one row per reading. Otherwise every column whose name is a date is one month or day, and the file is wide. Negative and non-numeric readings become missing, repeated rows are ignored, and daily readings are combined into months. The user is told about every such change.
Code: read_consumption
