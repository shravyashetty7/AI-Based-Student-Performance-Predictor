from flask import Flask, render_template, request, redirect, url_for, flash, session
import joblib, pandas as pd, os, sqlite3, json
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from functools import wraps

def login_required(role=None):
    """Decorator to require login and optionally enforce role."""
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            if "user_id" not in session:
                flash("Please log in first.", "warning")
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                flash("Access denied.", "danger")
                return redirect(url_for("home"))
            return f(*args, **kwargs)
        return wrapped
    return decorator


# -------------------------------------------------------------
# APP CONFIG
# -------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "replace-with-a-secure-random-key"
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "model_joblib.pkl")
DB_PATH = os.path.join(BASE_DIR, "users.db")

model = joblib.load(MODEL_PATH)
ALLOWED_EXT = {"csv"}

# -------------------------------------------------------------
# DATABASE INITIALIZATION
# -------------------------------------------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Users table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT NOT NULL
    )
    """)

    # Predictions table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        student_name TEXT,
        age INTEGER,
        attendance REAL,
        study_time REAL,
        previous_marks REAL,
        sports REAL,
        cultural REAL,
        performance TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(user_id) REFERENCES users(id)
    )
    """)

    conn.commit()
    conn.close()

init_db()

# -------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------
def allowed(filename):
    return "." in filename and filename.rsplit(".",1)[1].lower() in ALLOWED_EXT

def login_required(role=None):
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            if "user_id" not in session:
                flash("Please log in first.", "warning")
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                flash("Access denied.", "danger")
                return redirect(url_for("home"))
            return f(*args, **kwargs)
        return wrapped
    return decorator

# -------------------------------------------------------------
# AUTH ROUTES
# -------------------------------------------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]
        role = request.form["role"]
        hashed_pw = generate_password_hash(password)
        try:
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("INSERT INTO users (name,email,password,role) VALUES (?,?,?,?)",
                        (name,email,hashed_pw,role))
            conn.commit()
            conn.close()
            flash("Registration successful. Please log in.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Email already registered.", "danger")
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT id,name,password,role FROM users WHERE email=?",(email,))
        user = cur.fetchone()
        conn.close()
        if user and check_password_hash(user[2], password):
            session["user_id"] = user[0]
            session["user_name"] = user[1]
            session["role"] = user[3]
            flash(f"Welcome {user[1]}! You are logged in as {user[3]}.", "success")
            if user[3] == "Admin":
                return redirect(url_for("admin_dashboard"))
            elif user[3] == "Teacher":
                return redirect(url_for("teacher_dashboard"))
            else:
                return redirect(url_for("student_dashboard"))
        else:
            flash("Invalid email or password.", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))

# -------------------------------------------------------------
# HOME & ABOUT
# -------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

@app.route('/about')
def about():
    try:
        df = pd.read_csv(os.path.join(BASE_DIR, "dataset", "student_data.csv"))
        if "performance_label" not in df.columns:
            return render_template("about.html", eval=None)

        X = df.drop("performance_label", axis=1)
        y = df["performance_label"]


        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        eval_data = {
            "accuracy": round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2)
        }

        return render_template("about.html", eval=eval_data)
    except Exception as e:
        print("Error calculating metrics:", e)
        return render_template("about.html", eval=None)




# -------------------------------------------------------------
# PREDICTION ROUTE (Teachers/Students)
# -------------------------------------------------------------
@app.route("/teacher_dashboard", methods=["GET", "POST"])
@login_required("Teacher")
def teacher_dashboard():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # --- CSV Upload or Manual Entry ---
    if request.method == "POST":
        try:
            # Case 1: CSV upload
            if "file" in request.files and request.files["file"].filename != "":
                f = request.files["file"]
                fname = secure_filename(f.filename)
                upload_path = os.path.join(BASE_DIR, "dataset", fname)
                f.save(upload_path)

                df = pd.read_csv(upload_path)
                preds = model.predict(df)
                df["predicted_performance"] = preds

                # Save all rows to DB
                for _, row in df.iterrows():
                    cur.execute("""
                        INSERT INTO predictions (user_id, student_name, age, attendance, study_time,
                            previous_marks, sports, cultural, performance)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        session["user_id"],
                        row.get("name", "Unknown"),
                        row.get("age", None),
                        row.get("attendance_percent", None),
                        row.get("study_time_hrs_per_week", None),
                        row.get("previous_year_marks", None),
                        row.get("sports_score", None),
                        row.get("cultural_score", None),
                        row.get("predicted_performance", "")
                    ))
                conn.commit()
                flash("✅ CSV processed successfully!", "success")

            # Case 2: Manual Form Entry
            else:
                form = request.form
                student_name = form.get("name", "Unknown")

                data = {
                    "age": [float(form.get("age", 0))],
                    "attendance_percent": [float(form.get("attendance_percent", 0))],
                    "study_time_hrs_per_week": [float(form.get("study_time_hrs_per_week", 0))],
                    "previous_year_marks": [float(form.get("previous_year_marks", 0))],
                    "sports_score": [float(form.get("sports_score", 0))],
                    "cultural_score": [float(form.get("cultural_score", 0))],
                    "extra_curricular_count": [int(form.get("extra_curricular_count", 0))],
                    "avg_sleep_hrs": [float(form.get("avg_sleep_hrs", 0))],
                    "gender": [form.get("gender", "Male")],
                    "parental_education": [form.get("parental_education", "Graduate")],
                    "internet_access": [form.get("internet_access", "Yes")]
                }
                df = pd.DataFrame.from_dict(data)
                pred = model.predict(df)[0]

                cur.execute("""
                    INSERT INTO predictions (user_id, student_name, age, attendance, study_time,
                        previous_marks, sports, cultural, performance)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    session["user_id"],
                    student_name,
                    data["age"][0],
                    data["attendance_percent"][0],
                    data["study_time_hrs_per_week"][0],
                    data["previous_year_marks"][0],
                    data["sports_score"][0],
                    data["cultural_score"][0],
                    pred
                ))
                conn.commit()
                flash(f"✅ Predicted performance for {student_name}: {pred}", "success")

        except Exception as e:
            flash(f"❌ Error while processing: {e}", "danger")

    # --- Display all predictions for this teacher ---
    cur.execute("""
        SELECT student_name, performance, created_at
        FROM predictions WHERE user_id=? ORDER BY created_at DESC
    """, (session["user_id"],))
    records = cur.fetchall()
    conn.close()

    return render_template("teacher_dashboard.html", records=records)


@app.route("/student_dashboard")
@login_required("Student")
def student_dashboard():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    # Case-insensitive match between student_name in predictions and the logged-in student’s name
    cur.execute("""
        SELECT student_name, performance, created_at
        FROM predictions
        WHERE LOWER(TRIM(student_name)) = LOWER(TRIM(?))
        ORDER BY created_at DESC
    """, (session["user_name"],))
    records = cur.fetchall()
    conn.close()

    # Debug helper
    print("Student logged in as:", session["user_name"])
    print("Fetched records:", records)

    return render_template("student_dashboard.html", records=records)


@app.route("/admin_dashboard")
@login_required("Admin")
def admin_dashboard():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id, name, email, role FROM users")
    users = cur.fetchall()
    cur.execute("SELECT student_name, performance, created_at FROM predictions")
    preds = cur.fetchall()
    conn.close()
    return render_template("admin_dashboard.html", users=users, preds=preds)

# -------------------------------------------------------------
# RUN APP
# -------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True, port=5000)
