from flask import Flask, render_template, request
import random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# ────────────────────────────────────────────
# LOGISTIC REGRESSION MODEL
# ────────────────────────────────────────────

def train_lr_model():
    np.random.seed(42)
    n = 1000
    math    = np.random.randint(0, 101, n)
    science = np.random.randint(0, 101, n)
    english = np.random.randint(0, 101, n)
    attend  = np.random.randint(0, 101, n)
    hours   = np.random.randint(0, 21,  n)
    avg = (math + science + english) / 3
    labels = []
    for i in range(n):
        if avg[i] >= 75 and attend[i] >= 75:
            labels.append(3)
        elif avg[i] >= 50 and attend[i] >= 60:
            labels.append(2)
        elif avg[i] >= 35 or attend[i] >= 50:
            labels.append(1)
        else:
            labels.append(0)
    X = np.column_stack([math, science, english, attend, hours])
    y = np.array(labels)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)
    return model, scaler

lr_model, lr_scaler = train_lr_model()

LR_SENTIMENT_LABELS = {
    3: "😊 Positive — Strong overall performance",
    2: "😐 Neutral — Average performance, room to improve",
    1: "😟 Concerning — Needs serious improvement",
    0: "🚨 Critical — Immediate attention required"
}

def lr_generate_feedback(math_score, science_score, english_score, attendance, study_hours, is_active):
    subjects = {"Math": math_score, "Science": science_score, "English": english_score}
    avg = sum(subjects.values()) / 3
    best = max(subjects, key=subjects.get)
    worst = min(subjects, key=subjects.get)
    best_score = subjects[best]
    worst_score = subjects[worst]

    if best_score >= 90:
        s1 = random.choice([
            f"Your performance in {best} is truly outstanding with a score of {best_score}, reflecting deep understanding and consistent hard work.",
            f"A remarkable score of {best_score} in {best} shows that you have mastered the subject with great dedication.",
        ])
    elif best_score >= 75:
        s1 = random.choice([
            f"You have shown commendable strength in {best} with a score of {best_score}, reflecting solid preparation.",
            f"Your {best} score of {best_score} is encouraging and shows you are on the right track.",
        ])
    elif best_score >= 50:
        s1 = random.choice([
            f"Among your subjects, {best} is your strongest with {best_score} marks, though there is still significant room for improvement.",
            f"Your best score is in {best} with {best_score} marks — this needs to be built upon alongside your other subjects.",
        ])
    else:
        s1 = random.choice([
            f"Your scores across all subjects, including your best in {best} with {best_score} marks, are critically low and need immediate attention.",
            f"Even your strongest subject {best} at {best_score} marks is well below the passing threshold — urgent action is needed.",
        ])

    if worst_score < 35:
        s2 = random.choice([
            f"{worst} is critically low at {worst_score} — you must seek immediate help and dedicate significant daily time to this subject.",
            f"A score of {worst_score} in {worst} is very concerning; consider extra classes and daily revision as your top priority.",
        ])
    elif worst_score < 50:
        s2 = random.choice([
            f"However, {worst} needs urgent attention — a score of {worst_score} suggests revisiting the fundamentals and seeking extra help.",
            f"Your {worst} score of {worst_score} indicates significant gaps; daily practice and teacher guidance will be essential to improve.",
        ])
    elif worst_score < 75:
        s2 = random.choice([
            f"There is room to grow in {worst}, where your score of {worst_score} suggests that more focused revision will make a real difference.",
            f"Your {worst} score of {worst_score} is manageable — dedicating extra time to practice problems will help you improve steadily.",
        ])
    else:
        s2 = random.choice([
            f"Even your lowest score in {worst} at {worst_score} is respectable — fine-tuning a few concepts there will make your profile even stronger.",
            f"Your {worst} performance of {worst_score} is solid; polishing the remaining weak areas will take you to the next level.",
        ])

    if attendance >= 90 and study_hours >= 10:
        s3 = random.choice([
            f"Your attendance of {attendance}% and {study_hours} study hours per week show exceptional discipline and a mature approach to learning.",
            f"With {attendance}% attendance and {study_hours} hours of weekly study, you are clearly putting in the work required to succeed.",
        ])
    elif attendance >= 75 and study_hours >= 7:
        s3 = random.choice([
            f"Your attendance of {attendance}% is satisfactory, and studying {study_hours} hours per week is decent — pushing a little harder will yield better results.",
            f"Attending {attendance}% of classes and studying {study_hours} hours weekly is a good habit; aim to increase both slightly for greater impact.",
        ])
    elif attendance < 75:
        s3 = random.choice([
            f"Your attendance of {attendance}% is a concern — missing classes makes it harder to keep up, and this should be your first priority to fix.",
            f"With only {attendance}% attendance, you are missing valuable learning time; regular presence in class is crucial for improvement.",
        ])
    else:
        s3 = random.choice([
            f"While attendance is reasonable at {attendance}%, your study hours of {study_hours} per week are low — aim for at least 10 hours to see real progress.",
            f"Attendance of {attendance}% is acceptable, but only {study_hours} hours of weekly study is not enough to reach your full potential.",
        ])

    if is_active and avg >= 75:
        s4 = random.choice([
            "Your active class participation combined with strong scores makes you a standout student — keep this momentum going.",
            "Being engaged in class discussions alongside your solid academic performance sets you up for an excellent term ahead.",
        ])
    elif is_active and avg < 75:
        s4 = random.choice([
            "Your enthusiasm in class is a great asset — channel that same energy into your studies and your scores will rise quickly.",
            "Active participation shows the right attitude; pair it with more focused study time and your results will reflect your true potential.",
        ])
    elif not is_active and avg >= 75:
        s4 = random.choice([
            "Your scores speak well of your independent work — now imagine how much further you could go by also engaging actively in class discussions.",
            "Strong academic results are great to see; adding more class participation will deepen your understanding and boost your confidence.",
        ])
    else:
        s4 = random.choice([
            "Remember that every small step forward counts — start by raising your hand once per class and setting a daily study goal, and progress will follow.",
            "You have the potential to do much better; building the habits of regular study and active participation will transform your performance.",
        ])

    return f"{s1} {s2} {s3} {s4}"

def lr_analyze_sentiment(math_score, science_score, english_score, attendance, study_hours):
    X = np.array([[math_score, science_score, english_score, attendance, study_hours]])
    X_scaled = lr_scaler.transform(X)
    prediction = lr_model.predict(X_scaled)[0]
    confidence = round(max(lr_model.predict_proba(X_scaled)[0]) * 100, 1)
    label = LR_SENTIMENT_LABELS[prediction]
    return f"{label} ({confidence}% confidence)"


# ────────────────────────────────────────────
# RANDOM FOREST MODEL
# ────────────────────────────────────────────

def train_rf_model():
    rng = np.random.default_rng(42)
    n   = 3000
    math     = rng.uniform(0, 100, n)
    science  = rng.uniform(0, 100, n)
    english  = rng.uniform(0, 100, n)
    attend   = rng.uniform(40, 100, n)
    study    = rng.uniform(0, 20, n)
    active   = rng.integers(0, 2, n).astype(float)
    avg = (math + science + english) / 3
    labels = []
    for i in range(n):
        a, at, sh = avg[i], attend[i], study[i]

        # Marks (avg) is the PRIMARY factor.
        # Attendance and study hours act as secondary modifiers only.
        if a >= 85:
            if at >= 75 and sh >= 8:
                lbl = "Excellent"
            else:
                lbl = "Good"          # Great marks override weak habits
        elif a >= 70:
            if at >= 60 or sh >= 5:
                lbl = "Good"
            else:
                lbl = "Average"
        elif a >= 50:
            if at >= 50 or sh >= 3:
                lbl = "Average"
            else:
                lbl = "Poor"
        elif a >= 35:
            lbl = "Poor"
        else:
            lbl = "Critical"

        if rng.random() < 0.05:
            lbl = rng.choice(["Excellent", "Good", "Average", "Poor", "Critical"])
        labels.append(lbl)

    X = np.column_stack([math, science, english, attend, study, active])
    le = LabelEncoder()
    y  = le.fit_transform(labels)
    clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    clf.fit(X, y)
    return clf, le

rf_model, rf_encoder = train_rf_model()

RF_SENTIMENT_MAP = {
    "Excellent": "😊 Positive — Outstanding performance predicted",
    "Good":      "🙂 Positive — Strong performance predicted",
    "Average":   "😐 Neutral — Average performance, room to improve",
    "Poor":      "😟 Concerning — Needs serious improvement",
    "Critical":  "🚨 Critical — Immediate attention required",
}

def rf_predict(math_score, science_score, english_score, attendance, study_hours, is_active):
    X = np.array([[math_score, science_score, english_score, attendance, study_hours, float(is_active)]])
    pred_idx   = rf_model.predict(X)[0]
    pred_proba = rf_model.predict_proba(X)[0]
    label      = rf_encoder.inverse_transform([pred_idx])[0]
    proba_dict = {
        cls: round(float(p) * 100, 1)
        for cls, p in zip(rf_encoder.classes_, pred_proba)
    }
    return label, proba_dict

def rf_generate_feedback(math_score, science_score, english_score, attendance, study_hours, is_active, performance_label):
    subjects  = {"Math": math_score, "Science": science_score, "English": english_score}
    best      = max(subjects, key=subjects.get)
    worst     = min(subjects, key=subjects.get)
    best_sc   = subjects[best]
    worst_sc  = subjects[worst]

    tier_lines = {
        "Excellent": [
            f"The model predicts an Excellent performance tier for you — your scores and habits place you in the top bracket of students.",
        ],
        "Good": [
            f"You are predicted to be a Good performer — your effort and scores combine to put you well above average.",
        ],
        "Average": [
            f"Your current profile predicts Average performance — you have a sound foundation but need a stronger push to move higher.",
        ],
        "Poor": [
            f"You are currently predicted to fall in the Poor performance tier — dedicated intervention now can change this trajectory.",
        ],
        "Critical": [
            f"Your profile predicts a Critical performance level — this is an urgent signal that requires immediate action on all fronts.",
        ],
    }
    s1 = random.choice(tier_lines.get(performance_label, tier_lines["Average"]))

    if best_sc >= 85:
        s2 = f"You shine brightest in {best} ({best_sc:.0f}), demonstrating mastery that should inspire your approach to other subjects."
    elif best_sc >= 65:
        s2 = f"{best} is your strongest subject at {best_sc:.0f}, which is a good base — push it above 85 and use that momentum elsewhere."
    else:
        s2 = f"Even your strongest subject, {best}, sits at only {best_sc:.0f} — a significant increase across the board is needed."

    if worst_sc < 35:
        s2 += f" On the other hand, {worst} ({worst_sc:.0f}) is critically low and needs urgent, focused daily revision."
    elif worst_sc < 50:
        s2 += f" {worst} at {worst_sc:.0f} is a weak point — revisit core concepts and seek teacher guidance promptly."
    elif worst_sc < 70:
        s2 += f" {worst} ({worst_sc:.0f}) has room to grow; targeted practice sessions will make a noticeable difference."
    else:
        s2 += f" Even {worst}, your lowest subject at {worst_sc:.0f}, is at a respectable level — fine-tune the remaining gaps."

    if attendance >= 90 and study_hours >= 10:
        s3 = f"Your {attendance:.0f}% attendance and {study_hours:.0f} weekly study hours show exceptional commitment — keep this standard up."
    elif attendance >= 75 and study_hours >= 7:
        s3 = f"Attendance of {attendance:.0f}% and {study_hours:.0f} study hours per week are reasonable — a slight increase in both will compound your gains."
    elif attendance < 75:
        s3 = f"Attendance at only {attendance:.0f}% is a red flag — classroom learning is irreplaceable, and improving this is your single highest-impact action."
    else:
        s3 = f"Attendance is reasonable ({attendance:.0f}%), but {study_hours:.0f} hours of self-study per week is insufficient — aim for at least 10 hours."

    avg = (math_score + science_score + english_score) / 3
    if is_active and avg >= 75:
        s4 = "Your active participation in class, paired with strong scores, makes you a well-rounded learner — sustain this momentum."
    elif is_active and avg < 75:
        s4 = "Your classroom engagement is a real strength — now channel that same energy into structured self-study to see your scores climb."
    elif not is_active and avg >= 75:
        s4 = "Your scores reflect strong independent study — adding more classroom interaction will deepen your understanding further."
    else:
        s4 = "Start small: raise your hand once per class and set a 30-minute daily study goal — consistent small habits lead to big improvements."

    return f"{s1} {s2} {s3} {s4}"


# ────────────────────────────────────────────
# ROUTES
# ────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    student_name  = request.form['student_name']
    math_score    = float(request.form['math_score'])
    science_score = float(request.form['science_score'])
    english_score = float(request.form['english_score'])
    attendance    = float(request.form['attendance'])
    study_hours   = float(request.form['study_hours'])
    is_active     = request.form['is_active'].lower() == 'true'
    method        = request.form.get('method', '1')

    avg = round((math_score + science_score + english_score) / 3, 1)

    if method == '1':
        feedback  = lr_generate_feedback(math_score, science_score, english_score, attendance, study_hours, is_active)
        sentiment = lr_analyze_sentiment(math_score, science_score, english_score, attendance, study_hours)
        return render_template('result_lr.html',
            student_name=student_name,
            math_score=math_score, science_score=science_score, english_score=english_score,
            attendance=attendance, study_hours=study_hours,
            avg=avg, feedback=feedback, sentiment=sentiment
        )
    else:
        performance_label, proba_dict = rf_predict(math_score, science_score, english_score, attendance, study_hours, is_active)
        feedback  = rf_generate_feedback(math_score, science_score, english_score, attendance, study_hours, is_active, performance_label)
        sentiment = RF_SENTIMENT_MAP.get(performance_label, "😐 Neutral")
        return render_template('result_rf.html',
            student_name=student_name,
            math_score=math_score, science_score=science_score, english_score=english_score,
            attendance=attendance, study_hours=study_hours,
            avg=avg, feedback=feedback, sentiment=sentiment,
            performance_label=performance_label, proba_dict=proba_dict
        )


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)