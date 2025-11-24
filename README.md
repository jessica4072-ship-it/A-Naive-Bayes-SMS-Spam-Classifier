# A-Naive-Bayes-SMS-Spam-Classifier
A simple yet effective machine learning project that classifies text messages (SMS) as either 'spam' or 'ham' (legitimate). It uses the Multinomial Naive Bayes algorithm and TF-IDF (Term Frequency-Inverse Document Frequency) for feature extraction.

# Features
-SMS Classification: Accurately classifies incoming messages as spam or ham.

-TF-IDF Vectorization: Utilizes TF-IDF to convert text data into a numerical format suitable for machine learning, weighting words based on their importance.

-Multinomial Naive Bayes: Employs a probabilistic classification algorithm well-suited for discrete feature counts (like word counts in text).

-Live Testing: Includes an interactive command-line interface to test the model with custom messages after training.

-Data Flexibility: Designed to read from a spam_data.csv file but includes a fallback sample dataset if the file is not found.

# Installation
To run this project, you need Python 3.x and the following libraries.

1. Clone the repository:
git clone https://github.com/YourUsername/SpamGuard-Classifier.git
cd SpamGuard-Classifier

2. Install dependencies
Install the required libraries using pip:
pip install pandas scikit-learn

# Usage
1. Data setup
The script expects your training data in a CSV file named spam_data.csv in the project root directory.

2. Run the classifier
Execute the main Python script:
python your_script_name.py
(Replace your_script_name.py with the actual name of your file)

3. Review, Results and Test
The script will first output the model's performance metrics on the test set:

-Model Accuracy: The overall percentage of correct predictions.

-Classification Report: Detailed metrics (Precision, Recall, F1-Score) for both spam and ham classes.

After printing the metrics, an interactive loop will start, prompting you to enter messages for live classification:
Model Accuracy: 0.90 # (Example output)
... (Classification Report) ...

Enter message (or 'exit'): **URGENT! Claim your cash now!**
Prediction: spam

Enter message (or 'exit'): **Hey, wanna grab dinner later?**
Prediction: ham

Enter message (or 'exit'): **exit**

# Model Breakdown
1. The core of this project involves these machine learning steps:

2. Data Split: Messages and labels are split into training (80%) and testing (20%) sets. (test_size = 0.2)

3. Vectorization (TF-IDF): The TfidfVectorizer converts the text into numerical vectors. It filters out common English stop words and weights unique words.

4. Model Training: A Multinomial Naive Bayes model is trained on the vectorized training data.

5. Prediction & Evaluation: The model predicts labels for the test set, and its performance is evaluated using accuracy_score and classification_report.
