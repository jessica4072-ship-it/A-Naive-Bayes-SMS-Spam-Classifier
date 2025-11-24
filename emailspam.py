import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

try:
    info = pd.read_csv("spam_data.csv")
except:
    fallback = {
        "text":[
            "Free entry in a contest to win. Text WIN to 87121",
            "Nah I dont think he goes to usf, he lives around here though",
            "You are awarded a Bonus!",
            "Im gonna be in a meeting for a while",
            "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt now"
        ],
        "label":["spam","ham","spam","ham","spam"]
    }
    info = pd.DataFrame(fallback)

msg_list = info.text
msg_tag = info.label

a, b, c, d = train_test_split(msg_list, msg_tag, test_size = 0.2, random_state = 42)

maker = TfidfVectorizer(stop_words="english")
a_vec = maker.fit_transform(a)
b_vec = maker.transform(b)

model = MultinomialNB()
model.fit(a_vec, c)

final_pred = model.predict(b_vec)
final_acc = accuracy_score(d, final_pred)

print("Model Accuracy:", final_acc)
print(classification_report(d, final_pred))

while True:
    txt = input("Enter message (or 'exit'): ")
    if txt.lower() == "exit":
        break
    t = maker.transform([txt])
    res = model.predict(t)[0]
    print("Prediction:", res)