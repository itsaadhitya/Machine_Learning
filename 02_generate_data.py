

import random
import numpy as np
import pandas as pd
from faker import Faker
import mysql.connector
from mysql.connector import Error

# ---------------------------------------------------------------
# CONFIGURATION — update password to match your MySQL credentials
# ---------------------------------------------------------------
DB_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "11111",
    "database": "student_analytics"
}

NUM_STUDENTS = 2000

# Fixed seeds guarantee the same dataset is produced on every run,
# making results reproducible for marking / demonstration.
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker()
Faker.seed(RANDOM_SEED)


# ---------------------------------------------------------------
# GENERATORS
# Each function returns a DataFrame for one database table.
# ---------------------------------------------------------------

def generate_students(n: int) -> pd.DataFrame:
    """
    Produces demographic records for n students.
    Faker generates plausible names; other fields are sampled
    from fixed choice lists to keep domain valid.
    """
    departments = [
        "Computer Science", "Business", "Engineering",
        "Arts", "Medicine", "Law", "Mathematics"
    ]
    records = [
        {
            "name":           fake.name(),
            "age":            random.randint(18, 35),
            "gender":         random.choice(["Male", "Female", "Other"]),
            "department":     random.choice(departments),
            "enrolment_year": random.randint(2018, 2023),
        }
        for _ in range(n)
    ]
    return pd.DataFrame(records)


def generate_academic_performance(n: int) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Produces academic metrics with intentional correlations.

    np.random.normal(loc, scale, size) samples from a Gaussian
    distribution — realistic because most real scores cluster
    around a mean with natural variance either side.

    np.clip() hard-bounds values to the valid domain [0, 100]
    so no student has a score of 110% or −5%.

    Returns both the DataFrame AND the raw attendance array,
    because attendance is reused as an input to engagement and
    outcome generation (it drives dropout probability).
    """
    # Attendance: mean 75%, std 15% — reflects typical university spread
    attendance = np.clip(
        np.random.normal(loc=75, scale=15, size=n), 0, 100
    )

    # Scores correlate with attendance (engaged students perform better),
    # but random noise (scale=10–15) prevents a perfect linear relationship.
    assignment_scores = np.clip(
        attendance * 0.6 + np.random.normal(loc=20, scale=10, size=n), 0, 100
    )
    midterm_scores = np.clip(
        attendance * 0.5 + np.random.normal(loc=25, scale=12, size=n), 0, 100
    )
    final_scores = np.clip(
        attendance * 0.4 + np.random.normal(loc=30, scale=15, size=n), 0, 100
    )

    # Submission delay: students with lower attendance tend to submit late.
    # np.maximum(0, ...) prevents negative delay values.
    submission_delay = np.maximum(
        0,
        np.random.normal(loc=3, scale=2, size=n) + (100 - attendance) * 0.05
    ).astype(int)

    df = pd.DataFrame({
        "attendance_rate":  np.round(attendance, 2),
        "assignment_score": np.round(assignment_scores, 2),
        "midterm_score":    np.round(midterm_scores, 2),
        "final_score":      np.round(final_scores, 2),
        "submission_delay": submission_delay,
    })
    return df, attendance


def generate_engagement(n: int, attendance: np.ndarray) -> pd.DataFrame:
    """
    Produces LMS engagement metrics correlated with attendance.
    Students who attend physically also tend to engage online.

    np.random.poisson(lam) is used for forum_posts because Poisson
    is the correct distribution for count data with a known mean rate
    (most students post rarely; a few post a lot).
    """
    lms_logins = np.maximum(
        0,
        (attendance * 0.8 + np.random.normal(loc=5, scale=10, size=n))
    ).astype(int)

    forum_posts = np.maximum(
        0, np.random.poisson(lam=3, size=n)  # Mean = 3 posts per student
    ).astype(int)

    resources = np.maximum(
        0,
        (lms_logins * 0.5 + np.random.normal(loc=5, scale=5, size=n))
    ).astype(int)

    video_watch = np.clip(
        np.random.normal(loc=60, scale=25, size=n), 0, 100
    )

    return pd.DataFrame({
        "lms_logins":          lms_logins,
        "forum_posts":         forum_posts,
        "resources_accessed":  resources,
        "video_watch_pct":     np.round(video_watch, 2),
    })


def generate_outcomes(
    n: int,
    attendance: np.ndarray,
    assignment_scores: pd.Series,
    submission_delay: pd.Series,
) -> pd.DataFrame:
    """
    Calculates a dropout probability for each student from their
    academic risk factors, then samples a binary 0/1 outcome.

    The weighted formula encodes domain knowledge:
      - Attendance contributes 50% of the risk signal (strongest predictor)
      - Assignment score contributes 30%
      - Submission delay contributes 20%
    Weights sum to 1.0, keeping the raw probability in [0, 1].

    np.random.binomial(n=1, p=prob) is equivalent to flipping a
    weighted coin for each student — the outcome is 0 or 1 with
    probability p. This avoids a deterministic hard cutoff.
    """
    # Normalise each factor to [0, 1] where 1 = highest risk
    attendance_risk = 1 - (attendance / 100)
    score_risk = 1 - (assignment_scores.values / 100)
    delay_risk = np.clip(submission_delay.values / 20, 0, 1)

    dropout_prob = (
        0.5 * attendance_risk +
        0.3 * score_risk +
        0.2 * delay_risk
    )

    # Small Gaussian noise prevents the model from memorising a
    # perfectly clean decision boundary during training.
    noise = np.random.normal(loc=0, scale=0.05, size=n)
    dropout_prob = np.clip(dropout_prob + noise, 0, 1)

    dropout_labels = np.random.binomial(n=1, p=dropout_prob)
    print(f"  → Synthetic dropout rate: {dropout_labels.mean():.1%}")

    return pd.DataFrame({"dropout": dropout_labels})


# ---------------------------------------------------------------
# DATABASE INSERTION
# Rows are inserted in parent-before-child order to satisfy the
# foreign key constraints defined in the schema.
# ---------------------------------------------------------------

def insert_data_to_db(students_df, perf_df, engage_df, outcome_df):
    """
    Inserts all generated DataFrames into MySQL.

    Parameterised queries (%s placeholders) are used throughout.
    This is important both for correctness (MySQL handles type
    conversion) and security (prevents SQL injection).

    cursor.lastrowid retrieves the AUTO_INCREMENT id assigned to
    the most recently inserted row — used to link child tables
    back to the correct student.

    conn.commit() persists all inserts as a single transaction.
    Without commit(), MySQL rolls back all changes on disconnect.
    """
    conn = None
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        print("✅ Connected to MySQL.")

        student_ids = []

        # --- students (parent — insert first) ---
        print(f"  Inserting {len(students_df)} students...")
        for _, row in students_df.iterrows():
            cursor.execute(
                "INSERT INTO students (name, age, gender, department, enrolment_year) "
                "VALUES (%s, %s, %s, %s, %s)",
                (row["name"], row.age, row.gender,
                 row.department, row.enrolment_year)
            )
            student_ids.append(cursor.lastrowid)

        # --- academic_performance ---
        print(f"  Inserting {len(perf_df)} performance records...")
        for i, row in perf_df.iterrows():
            cursor.execute(
                "INSERT INTO academic_performance "
                "(student_id, attendance_rate, assignment_score, "
                " midterm_score, final_score, submission_delay) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (student_ids[i], row.attendance_rate, row.assignment_score,
                 row.midterm_score, row.final_score, row.submission_delay)
            )

        # --- engagement ---
        print(f"  Inserting {len(engage_df)} engagement records...")
        for i, row in engage_df.iterrows():
            cursor.execute(
                "INSERT INTO engagement "
                "(student_id, lms_logins, forum_posts, "
                " resources_accessed, video_watch_pct) "
                "VALUES (%s, %s, %s, %s, %s)",
                (student_ids[i], int(row.lms_logins), int(row.forum_posts),
                 int(row.resources_accessed), row.video_watch_pct)
            )

        # --- outcome (target label — insert last) ---
        print(f"  Inserting {len(outcome_df)} outcome records...")
        for i, row in outcome_df.iterrows():
            cursor.execute(
                "INSERT INTO outcome (student_id, dropout) VALUES (%s, %s)",
                (student_ids[i], int(row.dropout))
            )

        conn.commit()  # Persist everything as one atomic transaction
        print("\n✅ All records committed to database.")

    except Error as e:
        print(f"\n❌ Database error: {e}")
        if conn and conn.is_connected():
            conn.rollback()   # Undo any partial inserts on failure
    finally:
        if conn and conn.is_connected():
            cursor.close()
            conn.close()


# ---------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 50)
    print("  Synthetic Data Generator")
    print("=" * 50)
    print(f"\nGenerating {NUM_STUDENTS} student records...\n")

    students_df = generate_students(NUM_STUDENTS)
    perf_df, attendance = generate_academic_performance(NUM_STUDENTS)
    engage_df = generate_engagement(NUM_STUDENTS, attendance)
    outcome_df = generate_outcomes(
        NUM_STUDENTS,
        attendance,
        perf_df["assignment_score"],
        perf_df["submission_delay"],
    )

    # Optional: export CSVs to inspect data before loading to DB
    students_df.to_csv("students.csv", index=False)
    perf_df.to_csv("academic_performance.csv", index=False)
    engage_df.to_csv("engagement.csv", index=False)
    outcome_df.to_csv("outcomes.csv", index=False)
    print("CSVs saved for inspection.")

    insert_data_to_db(students_df, perf_df, engage_df, outcome_df)
    print("\nDone. Run 03_train_model.py next.")
