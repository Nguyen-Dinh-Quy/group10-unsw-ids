# Detecting and Classifying Network Attacks with Random Forests on UNSW-NB15
Member 1 (team leader), Member 2, Member 3, Member 4, Member 5
2026-12-22

GitHub repository: *add the link here*

<!-- TEAM: every number below is filled in by code from outputs/. Text marked
"TEAM:" is a prompt for your own writing; delete the prompt when done. -->

# Introduction

**Problem.** Security analysts must decide which network flows are
malicious and what kind of attack they are, at a volume no person can
inspect. We ask whether a Random Forest trained on flow statistics can
(a) detect attacks and (b) name the attack category, and where it cannot
be trusted.

**Dataset.** UNSW-NB15 was created by Moustafa and Slay (2015) in the
Cyber Range Lab of UNSW Canberra with the IXIA PerfectStorm tool: real
normal traffic mixed with synthetic attacks of nine types. We use the
authors’ partitioned files: 175,341 training and 82,332 test flows, each
with 42 features (3 categorical: protocol, service, connection state; 39
numeric: sizes, rates, timings, TTLs and connection counts) and two
targets, `label` (attack or normal) and `attack_cat` (Normal or one of
nine attack types). Because UNSW’s site was offline during the
university shutdown, the files were downloaded from a Kaggle mirror of
the official release; row counts and class counts match the authors’
figures, and SHA-256 checksums are in `data/raw/SHA256SUMS.txt`. Use is
free for academic research with citation of the authors.

**Data preparation.** `scripts/01_prepare.py` reads both files with an
explicit schema and checks keys, targets and label consistency with
assertions; nothing is removed, because the official split is the
benchmark. Table 1 lists what the checks found.

<div id="tbl-audit">

Table 1: Data audit produced by 01_prepare.py (train / test).

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="2">

| check | train | test | note |
|:---|---:|---:|:---|
| rows read | 175,341 | 82,332 | no rows removed; official split kept |
| columns | 45 | 45 |  |
| missing values (all columns) | 0 | 0 |  |
| labels changed by trimming / aliases | 0 | 0 |  |
| service = ‘-’ (no service identified) | 94,168 | 47,153 | kept as its own category, not treated as missing |
| is_ftp_login values outside {0, 1} | 22 | 4 | documented as binary; kept as a count, see binary_flag_values.csv |
| is_sm_ips_ports values outside {0, 1} | 0 | 0 | documented as binary; kept as a count, see binary_flag_values.csv |
| proto: distinct values | 133 | 131 |  |
| service: distinct values | 13 | 13 |  |
| state: distinct values | 9 | 7 | test-only values: \[‘ACC’, ‘CLO’\] |
| exact duplicate rows (ignoring id) | 67,601 | 26,387 | kept; reported as a limitation |
| test rows identical to a training row |  | 4,247 | 5.2% of the test set |

</div>

</div>

TEAM: two or three sentences on the main limitations (synthetic attacks,
one lab network, 2015 traffic, 5.2% of the test set duplicated from
training).

# Q1. What distinguishes each attack category from normal traffic?

**Approach.** Per-class medians were computed inside DuckDB with SQL
(`outputs/tables/q1_sql_medians.sql`). Because every test on 175,341
rows is “significant”, features are ranked by effect size:
Kruskal–Wallis ε² across all classes, and Cliff’s delta for each attack
class against Normal (delta = P(attack \> normal) − P(attack \< normal),
from −1 to 1). Source and destination features were paired with a
regular expression on column names
(`^[sd](bytes|pkts|ttl|load|mean|loss)$`).

<div id="fig-balance">

<img src="report_files/figure-commonmark/fig-balance-output-1.png"
width="620" />

Figure 1: Flows per class. The classes are highly imbalanced, so
accuracy alone would be misleading.

</div>

<div id="fig-effect">

<img src="report_files/figure-commonmark/fig-effect-output-1.png"
width="560" />

Figure 2: Cliff’s delta of each attack class against Normal for the 15
most separating features. Red: higher than normal traffic; blue: lower.

</div>

<div id="tbl-kruskal">

Table 2: Features that best separate the ten classes (Kruskal–Wallis
effect size ε²).

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="5">

| feature          | epsilon_squared |
|:-----------------|----------------:|
| ct_dst_sport_ltm |           0.701 |
| ct_src_dport_ltm |           0.596 |
| sttl             |           0.588 |
| ct_srv_dst       |           0.555 |
| ct_dst_ltm       |           0.548 |
| ct_srv_src       |           0.538 |

</div>

</div>

TEAM (discussion): what makes Generic, DoS, Backdoor, Worms… different
from Normal? Which features matter and why (e.g. connection-count and
TTL features)? Limits: medians hide overlap; the sample of attacks is
synthetic. The source/destination figure and the correlation heatmap are
in the appendix.

# Q2. How well does a Random Forest detect and classify attacks compared with simpler models?

**Approach.** Four models share one preprocessing pipeline (one-hot
encoding of the categorical features; log-scaling and standardisation
for logistic regression only): a most-frequent-class baseline,
multinomial logistic regression, a decision tree and a Random Forest
({‘min_samples_leaf’: 1, ‘max_features’: 0.5, ‘max_depth’: 30}, 200
trees, chosen by 5-fold stratified cross-validation on the training
data, scored by macro-F1). All are trained on the training file and
evaluated once on the test file, for the 10-class and the binary task.
Macro-F1 gives every class equal weight; 95% intervals come from 1000
paired bootstrap resamples of the test set.

<div id="fig-models">

<img src="report_files/figure-commonmark/fig-models-output-1.png"
width="620" />

Figure 3: Macro-F1 on the test set with 95% bootstrap intervals.

</div>

<div id="tbl-models">

Table 3: Test-set results. Accuracy looks much better than macro-F1
because large classes dominate it.

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="7">

| task     | model               | accuracy | balanced acc. | macro-F1 |
|:---------|:--------------------|---------:|--------------:|---------:|
| 10-class | Most frequent class |    0.449 |         0.100 |    0.062 |
| 10-class | Logistic regression |    0.728 |         0.401 |    0.368 |
| 10-class | Decision tree       |    0.735 |         0.535 |    0.503 |
| 10-class | Random Forest       |    0.757 |         0.555 |    0.517 |
| binary   | Most frequent class |    0.551 |         0.500 |    0.355 |
| binary   | Logistic regression |    0.838 |         0.822 |    0.828 |
| binary   | Decision tree       |    0.864 |         0.853 |    0.858 |
| binary   | Random Forest       |    0.870 |         0.857 |    0.864 |

</div>

</div>

The Random Forest reaches a 10-class macro-F1 of 0.517 (95% CI
0.503–0.529) against an accuracy of 75.7%; for binary detection its ROC
AUC is 0.978.

<div id="fig-confusion">

<img src="report_files/figure-commonmark/fig-confusion-output-1.png"
width="500" />

Figure 4: Random Forest confusion matrix on the test set (row
percentages).

</div>

<div id="fig-recall">

<img src="report_files/figure-commonmark/fig-recall-output-1.png"
width="520" />

Figure 5: Recall per class for the three trained models.

</div>

TEAM (discussion): is the forest clearly better than the simpler models
(do the intervals overlap)? Which classes does every model get right,
and which none? What does the gap between accuracy and macro-F1 tell a
reader?

# Q3. Where does the model fail, and what drives its decisions?

**Approach.** We relate per-class recall to class size, list the most
frequent confusions, compare the forest with two variants trained the
same way (balanced class weights; the three TTL features `sttl`, `dttl`
and `ct_state_ttl` removed), and measure feature importance by
permutation (drop in macro-F1 when one feature is shuffled, on a
stratified 20,000-row test sample) next to the forest’s built-in
impurity importance. For binary alerts we choose the highest probability
threshold that still catches 99% of attacks.

<div id="tbl-confusions">

Table 4: The five most frequent Random Forest errors on the test set.

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="10">

| true_class | predicted_class | flows | % of true class |
|:-----------|:----------------|------:|:----------------|
| Normal     | Fuzzers         |  7659 | 20.7%           |
| DoS        | Exploits        |  1824 | 44.6%           |
| Fuzzers    | Exploits        |  1325 | 21.9%           |
| DoS        | Backdoor        |  1159 | 28.3%           |
| Exploits   | Backdoor        |  1098 | 9.9%            |

</div>

</div>

<div id="fig-variants">

<img src="report_files/figure-commonmark/fig-variants-output-1.png"
width="620" />

Figure 6: Per-class recall of the Random Forest against two variants.

</div>

Macro-F1: forest 0.517, balanced class weights 0.512, without TTL
features 0.492. The weakest class is Analysis (recall 0.0%).

<div id="fig-importance">

<img src="report_files/figure-commonmark/fig-importance-output-1.png"
width="620" />

Figure 7: The 15 most important features by permutation and by impurity.

</div>

<div id="tbl-threshold">

Table 5: Binary alerting with the Random Forest: default threshold vs a
threshold that keeps recall at 99%.

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="13">

| Threshold rule | Cut-off | Precision | Recall | Missed attacks | False alarms | False-alarm rate |
|:---|---:|:---|:---|---:|---:|:---|
| default 0.5 | 0.5 | 81.7% | 98.4% | 726 | 9,962 | 26.9% |
| recall \>= 0.99 | 0.445 | 80.1% | 99.0% | 435 | 11,122 | 30.1% |

</div>

</div>

TEAM (discussion): why are DoS, Analysis and Backdoor confused with
Exploits (similar flow statistics)? Did class weights help rare classes,
and at what cost? Does removing the TTL features hurt — and what would
that say about using this model on a real network? Link to the Week 2
failure cases (Google Flu, Amazon, NASA, UK Covid Excel, COMPAS,
Zillow).

# Conclusion

TEAM: main answers to Q1–Q3, recommendations (e.g. use the binary
detector with the 99%-recall threshold for triage, treat the 10-class
label as a hint), and extensions (newer datasets, retraining and
monitoring for drift).

# Data science life cycle reflection

| Phase | What we did | Where |
|----|----|----|
| 1\. Problem definition | Detection and classification questions Q1–Q3 | Introduction |
| 2\. Data acquisition | Official partitioned files via a verified Kaggle mirror, checksums, licence | `scripts/00_fetch_data.py`, `data/README.md` |
| 3\. Cleaning and preparation | Explicit schema, assertions, audit table, DuckDB store | `scripts/01_prepare.py` |
| 4\. Exploratory analysis | SQL summaries, effect sizes, correlations | `scripts/02_eda.py` |
| 5\. Modelling | Baselines and tuned Random Forest in one pipeline | `scripts/03_train.py` |
| 6\. Visualisation and communication | Figures and tables generated by code into this report | `scripts/04_evaluate.py`, `report/report.qmd` |
| 7\. Deployment | Command-line pilot `scripts/predict.py`; one-command rebuild `generate_report.py` | README |

TEAM: one paragraph on what went well or badly in each phase.



# Team contribution statement

TEAM: roles, responsibilities, and any contribution issues.

**Use of generative AI.** TEAM: state honestly which parts were produced
with AI assistance and how the team checked and adapted them (course
FAQ: AI output must be adapted or acknowledged).



# Individual reflections

TEAM: 250 words per member, first person.



# References

Moustafa, N. and Slay, J. (2015). UNSW-NB15: a comprehensive data set
for network intrusion detection systems (UNSW-NB15 network data set).
*Military Communications and Information Systems Conference (MilCIS)*,
IEEE.

Moustafa, N. and Slay, J. (2016). The evaluation of network anomaly
detection systems: statistical analysis of the UNSW-NB15 data set and
the comparison with the KDD99 data set. *Information Security Journal: A
Global Perspective*, 25(1–3), 18–31.

Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python.
*Journal of Machine Learning Research*, 12, 2825–2830.



# Appendix

<div id="fig-srcdst">

<img src="report_files/figure-commonmark/fig-srcdst-output-1.png"
width="600" />

Figure 8: Source vs destination features by class (training data).

</div>

<div id="fig-pr">

<img src="report_files/figure-commonmark/fig-pr-output-1.png"
width="440" />

Figure 9: Precision–recall curves for binary detection.

</div>
