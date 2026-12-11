-- Week 1 hospital readmission analysis (SQLite)
-- Keep the original CSV files unchanged. Put the four source files in data/raw and data/lookup.
-- Import with Python's sqlite3 + pandas (see README) or SQLite CLI:
-- .mode csv
-- .import --skip 1 data/raw/diabetic_data.csv diabetic_data
-- .import --skip 1 data/lookup/admission_type.csv admission_type
-- .import --skip 1 data/lookup/discharge_disposition.csv discharge_disposition
-- .import --skip 1 data/lookup/admission_source.csv admission_source

DROP VIEW IF EXISTS hospital_enriched;
CREATE VIEW hospital_enriched AS
SELECT d.*, at.description AS admission_type,
       dd.description AS discharge_description,
       aus.description AS admission_source
FROM diabetic_data AS d
LEFT JOIN admission_type AS at ON d.admission_type_id = at.admission_type_id
LEFT JOIN discharge_disposition AS dd ON d.discharge_disposition_id = dd.discharge_disposition_id
LEFT JOIN admission_source AS aus ON d.admission_source_id = aus.admission_source_id;

-- Join validation and lookup coverage
SELECT (SELECT COUNT(*) FROM diabetic_data) AS original_rows,
       (SELECT COUNT(*) FROM hospital_enriched) AS enriched_rows;
SELECT SUM(admission_type IS NULL OR TRIM(admission_type)='') AS missing_admission_desc,
       SUM(discharge_description IS NULL OR TRIM(discharge_description)='') AS missing_discharge_desc,
       SUM(admission_source IS NULL OR TRIM(admission_source)='') AS missing_source_desc
FROM hospital_enriched;

-- Q1: raw outcome balance
SELECT readmitted, COUNT(*) AS encounters,
       ROUND(100.0*COUNT(*)/(SELECT COUNT(*) FROM diabetic_data),2) AS pct
FROM diabetic_data GROUP BY readmitted ORDER BY encounters DESC;

-- Optional exclusion scenario only; obtain mentor approval before using as working population.
SELECT COUNT(*) AS excluded_candidate_encounters
FROM hospital_enriched WHERE discharge_disposition_id IN ('11','13','14','19','20','21');
SELECT readmitted, COUNT(*) AS encounters
FROM hospital_enriched WHERE discharge_disposition_id NOT IN ('11','13','14','19','20','21')
GROUP BY readmitted;

-- Q2: 30-day rate by age band
SELECT age, COUNT(*) AS encounters,
       SUM(CASE WHEN readmitted='<30' THEN 1 ELSE 0 END) AS readmits,
       ROUND(100.0*SUM(CASE WHEN readmitted='<30' THEN 1 ELSE 0 END)/COUNT(*),2) AS rate_pct
FROM hospital_enriched GROUP BY age ORDER BY age;

-- Q3: rate by admission type
SELECT admission_type, COUNT(*) AS encounters,
       ROUND(100.0*SUM(CASE WHEN readmitted='<30' THEN 1 ELSE 0 END)/COUNT(*),2) AS rate_pct
FROM hospital_enriched GROUP BY admission_type ORDER BY rate_pct DESC;

-- Q4: rate by gender and race
SELECT gender,race,COUNT(*) AS encounters,
       ROUND(100.0*SUM(CASE WHEN readmitted='<30' THEN 1 ELSE 0 END)/COUNT(*),2) AS rate_pct
FROM hospital_enriched GROUP BY gender,race ORDER BY rate_pct DESC;

-- Q5: rate by length-of-stay band
SELECT CASE WHEN CAST(time_in_hospital AS INTEGER)<=2 THEN '1-2 days'
            WHEN CAST(time_in_hospital AS INTEGER)<=5 THEN '3-5 days'
            WHEN CAST(time_in_hospital AS INTEGER)<=8 THEN '6-8 days' ELSE '9+ days' END AS los_band,
       COUNT(*) AS encounters,
       ROUND(100.0*SUM(CASE WHEN readmitted='<30' THEN 1 ELSE 0 END)/COUNT(*),2) AS rate_pct
FROM hospital_enriched GROUP BY los_band ORDER BY MIN(CAST(time_in_hospital AS INTEGER));

-- Q6: teaching-level primary diagnosis grouping; validate rules with mentor.
WITH grouped AS (
 SELECT CASE WHEN diag_1='?' THEN 'Missing'
             WHEN diag_1 LIKE '250%' THEN 'Diabetes'
             WHEN diag_1 LIKE 'V%' OR diag_1 LIKE 'E%' THEN 'Other'
             WHEN CAST(diag_1 AS REAL) BETWEEN 390 AND 459 OR CAST(diag_1 AS REAL)=785 THEN 'Circulatory'
             WHEN CAST(diag_1 AS REAL) BETWEEN 460 AND 519 OR CAST(diag_1 AS REAL)=786 THEN 'Respiratory'
             WHEN CAST(diag_1 AS REAL) BETWEEN 520 AND 579 OR CAST(diag_1 AS REAL)=787 THEN 'Digestive'
             WHEN CAST(diag_1 AS REAL) BETWEEN 800 AND 999 THEN 'Injury'
             WHEN CAST(diag_1 AS REAL) BETWEEN 580 AND 629 OR CAST(diag_1 AS REAL)=788 THEN 'Genitourinary'
             ELSE 'Other' END AS diag_group, readmitted FROM diabetic_data
)
SELECT diag_group,COUNT(*) AS encounters,
       ROUND(100.0*SUM(CASE WHEN readmitted='<30' THEN 1 ELSE 0 END)/COUNT(*),2) AS rate_pct
FROM grouped GROUP BY diag_group ORDER BY rate_pct DESC;

-- Q7: patient encounter sequence. encounter_id is an ordering proxy, not a date.
WITH ordered AS (
 SELECT patient_nbr,encounter_id,readmitted,
        ROW_NUMBER() OVER(PARTITION BY patient_nbr ORDER BY CAST(encounter_id AS INTEGER)) AS visit_no,
        COUNT(*) OVER(PARTITION BY patient_nbr) AS patient_encounters,
        LAG(readmitted) OVER(PARTITION BY patient_nbr ORDER BY CAST(encounter_id AS INTEGER)) AS previous_outcome
 FROM diabetic_data
)
SELECT visit_no,COUNT(*) AS encounters,
       ROUND(100.0*SUM(CASE WHEN readmitted='<30' THEN 1 ELSE 0 END)/COUNT(*),2) AS rate_pct
FROM ordered GROUP BY visit_no ORDER BY visit_no LIMIT 10;

-- Q8: patient encounter-count distribution. Descriptive only; future rows cause leakage if used as features.
SELECT encounter_count,COUNT(*) AS patients FROM (
 SELECT patient_nbr,COUNT(*) AS encounter_count FROM diabetic_data GROUP BY patient_nbr
) GROUP BY encounter_count ORDER BY encounter_count;
