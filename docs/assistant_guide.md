# What the assistant knows about the project

The assistant on the "Ask a question" page reads this file. Correct a fact here and restart the dashboard to change its answers.
Names in curly brackets are filled in from the `results` folder, so the numbers always match the latest training run.

## What is this project about? What does the system do?
The project finds electricity consumers whose monthly consumption looks like labelled theft cases. It cleans the readings, measures features such as sudden drops and zero-consumption months, and gives each consumer a risk score from 0 to 100. Inspectors get a list that shows whom to check first.

## How does the risk score work? What do the Low, Medium and High suspicion levels mean?
The {best} model compares a consumer's monthly pattern with past labelled cases and gives a score from 0 to 100. A score of {high_from} or more is High suspicion, {medium_from} to {high_from} is Medium, and under {medium_from} is Low. The two cut-offs were set on validation data. The score ranks consumers. It is not a probability of theft.

## Is a high score proof of theft?
No. A high score is a reason to inspect a connection, not proof. On the test data {precision} of the consumers rated High were labelled theft, compared with {theft_rate} of all consumers. An empty house, solar panels or a closed business can look the same.

## Which dataset was used? Where does the data come from?
The State Grid Corporation of China dataset, released with a paper by Zheng and others in 2018. It holds daily consumption of 42,372 real consumers from January 2014 to October 2016, and 3,615 of them are labelled as theft. The daily readings were combined into months.

## Which model is best? Which machine learning models were compared?
Six models were compared: Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost and Isolation Forest. {best} was chosen because it had the best precision-recall result on the validation data. On the test data its ROC-AUC is {roc}. The others reached: {others}, Isolation Forest {iso_roc}. Random Forest is almost as good.

## How accurate is it? How good are the results? Is the accuracy good?
On {n_test} test consumers the models never saw, {best} has a ROC-AUC of {roc}, a precision of {precision}, a recall of {recall} and an F1-score of {f1}. Checking everyone rated Medium or High means visiting {both_consumers} of consumers and reaches {both_theft} of the theft cases. {low_missed} of theft cases are rated Low and would be missed.

## Why is accuracy misleading here?
Accuracy is {accuracy}, but only about {theft_rate} of consumers are labelled theft. A model that calls everyone normal would be {always_normal} accurate and find no theft at all. Precision, recall, F1-score and ROC-AUC say more.

## What do precision, recall, F1-score and ROC-AUC mean?
Precision is the share of consumers rated High that are labelled theft. Recall is the share of all theft cases that were rated High. The F1-score combines precision and recall in one number. ROC-AUC shows how well the model ranks theft above normal consumers: 0.5 is guessing and 1.0 is perfect.

## What is Isolation Forest and how did it compare with the supervised models?
Isolation Forest looks for unusual consumers and never sees a theft label. The five supervised models learn from labelled cases. Isolation Forest reached a ROC-AUC of {iso_roc}, close to guessing, because most unusual consumers in this data are not labelled theft. All five supervised models did better.

## What is XGBoost? How does it learn?
XGBoost builds many small decision trees one after another. Each new tree corrects the mistakes of the trees before it, and the final score adds up all the trees. It can use many weak signs together, such as a drop, a low month and a change in trend.

## Which features are used? What does the model look at?
The features are measured from monthly consumption: sudden drops, zero-consumption months, highest and lowest monthly use, summer and winter patterns, variability, trend and the level of use. Most are compared with the consumer's own average, so small and large consumers can be compared.

## What is a sudden drop? What is a zero-consumption month?
A sudden drop is a month with at least 50% less use than the month before. A zero-consumption month is a month where the meter recorded no use. Both can point to a bypassed meter, but also to an empty house or a holiday.

## How are summer and winter compared?
Summer is June to August and winter is December to February. The system compares a consumer's average use in the two seasons. An unusual seasonal pattern is one of the signs the model uses.

## How does it do for low-, medium- and high-use consumers? Which consumer type works best or worst?
Consumers are split by average use: low is under {cut_a} kWh a month, medium is {cut_a} to {cut_b}, and high is above that. The system works best for high-use consumers, where {high_recall} of theft cases are rated High. For low-use consumers only {low_caught} of {low_all} theft cases were rated High.

## What are the limits and weaknesses of the project?
Most consumers rated High are not labelled theft, so a person must always check. Theft by low-use consumers is mostly missed. The data comes from China and may contain wrong labels. Theft that began before the first month may leave no visible change.

## Can it be used in Pakistan?
Not as it is. The model learned from consumers in China, where climate, tariffs and types of theft differ. It should first be retrained on inspection results from a local distribution company.

## How was the data split for training and testing?
The cleaned data was split at random into {n_train} consumers for training, {n_val} for validation and {n_test} for testing. The validation part was used to choose the model and the thresholds. The test part was kept aside for the final results.

## How was overfitting avoided?
The models were judged on test consumers they never saw. Their settings were chosen by cross-validation on the training data, and copies of the same consumer were removed before the split. The number of months on record was kept out of the models, because it is linked to how the data was collected.

## How was the data cleaned? What is preprocessing?
Consumers with no readings, contradicting labels, exact duplicates or fewer than 6 usable months were removed. Impossible spikes were capped. Missing months stay missing and are not counted as zero use. Duplicates were removed before the split, so no copy of a training consumer is in the test data.

## What should an inspector check at the connection?
First check whether the property is occupied and whether the use has a normal explanation, such as solar panels, a closed business or a long absence. Then compare the meter reading with the billing record, look at the meter seal and wiring, and record the result. Recorded results help to retrain the model later.

## What file can I upload? Which format is needed?
Upload a CSV or Excel file on the page Find suspicious consumers, under Use your own file. Use one row per consumer with a consumer ID column and one column per month or per day, or use three columns: consumer_id, month and kwh. A consumer needs at least 6 months of data. The button Download sample file gives an example.

## How do I get the inspection report?
Open the page Find suspicious consumers, filter the inspection list, and press the Excel report or CSV button under the table.

## How does this assistant work? Which AI or LLM does it use? Is the data private?
The assistant uses a language model that runs on this computer through Ollama, so consumer data is not sent to the internet. It can answer questions on any topic. For questions about the file or the project, the program picks the facts and removes sentences with a number that is not in them. Other answers come freely from the model and are not checked. The language model does not decide the risk score; the {best} model does.
