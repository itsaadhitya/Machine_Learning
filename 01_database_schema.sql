DROP DATABASE IF EXISTS student_analytics;
CREATE DATABASE student_analytics
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE student_analytics;


CREATE TABLE students (
    student_id      INT             NOT NULL AUTO_INCREMENT,  -- PK, auto-assigned by MySQL
    name            VARCHAR(100)    NOT NULL,
    age             INT             NOT NULL,
    gender          ENUM('Male', 'Female', 'Other') NOT NULL, -- ENUM restricts to valid values only
    department      VARCHAR(100)    NOT NULL,
    enrolment_year  YEAR            NOT NULL,                  -- YEAR type stores 4-digit years

    PRIMARY KEY (student_id)
);


CREATE TABLE academic_performance (
    performance_id      INT             NOT NULL AUTO_INCREMENT,
    student_id          INT             NOT NULL,

    attendance_rate     DECIMAL(5,2)    NOT NULL,   -- Percentage (0.00 – 100.00)
    assignment_score    DECIMAL(5,2)    NOT NULL,   -- Average coursework mark
    midterm_score       DECIMAL(5,2)    NOT NULL,
    final_score         DECIMAL(5,2)    NOT NULL,
    submission_delay    INT             NOT NULL,   -- Average days late submitting

    PRIMARY KEY (performance_id),

    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);
CREATE TABLE engagement (
    engagement_id       INT             NOT NULL AUTO_INCREMENT,
    student_id          INT             NOT NULL,

    lms_logins          INT             NOT NULL,   -- Total login sessions
    forum_posts         INT             NOT NULL,   -- Discussion board contributions
    resources_accessed  INT             NOT NULL,   -- Study materials opened
    video_watch_pct     DECIMAL(5,2)    NOT NULL,   -- % of lecture videos watched

    PRIMARY KEY (engagement_id),
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);


CREATE TABLE outcome (
    outcome_id  INT         NOT NULL AUTO_INCREMENT,
    student_id  INT         NOT NULL,
    dropout     TINYINT(1)  NOT NULL DEFAULT 0,

    PRIMARY KEY (outcome_id),
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);


CREATE TABLE student_predictions (
    prediction_id       INT             NOT NULL AUTO_INCREMENT,
    student_id          INT             NOT NULL,

    dropout_probability DECIMAL(5,4)    NOT NULL,  -- Continuous risk score
    dropout_predicted   TINYINT(1)      NOT NULL,  -- Binary classification: 0 or 1
    model_used          VARCHAR(50)     NOT NULL,  -- 'LogisticRegression' or 'RandomForest'
    predicted_at        TIMESTAMP       DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (prediction_id),
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);

CREATE TABLE model_evaluation (
    eval_id         INT             NOT NULL AUTO_INCREMENT,
    model_name      VARCHAR(50)     NOT NULL,
    accuracy        DECIMAL(5,4)    NOT NULL,  -- (TP + TN) / Total predictions
    precision_score DECIMAL(5,4)    NOT NULL,  -- TP / (TP + FP)
    recall_score    DECIMAL(5,4)    NOT NULL,  -- TP / (TP + FN)
    f1_score        DECIMAL(5,4)    NOT NULL,  -- Harmonic mean of precision & recall
    roc_auc         DECIMAL(5,4)    NOT NULL,  -- Area under ROC curve (1.0 = perfect)
    evaluated_at    TIMESTAMP       DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (eval_id)
);



CREATE INDEX idx_perf_student    ON academic_performance(student_id);
CREATE INDEX idx_eng_student     ON engagement(student_id);
CREATE INDEX idx_outcome_student ON outcome(student_id);
CREATE INDEX idx_pred_student    ON student_predictions(student_id);

CREATE INDEX idx_outcome_dropout ON outcome(dropout);
CREATE INDEX idx_pred_dropout    ON student_predictions(dropout_predicted);
SHOW TABLES;
