# Detecting and Classifying Network Attacks with Random Forests on UNSW-NB15
Le Anh Quan (team leader), Dang Dang Minh, Nguyen Dinh Quy
2026-12-25

GitHub repository:
*https://github.com/Nguyen-Dinh-Quy/group10-unsw-ids.git*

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
<a href="#tbl-classes" class="quarto-xref">Table 1</a> lists the ten
classes; a glossary of the features is in the appendix
(<a href="#tbl-features" class="quarto-xref">Table 7</a>).

<div id="tbl-classes">

Table 1: The ten classes of `attack_cat` (descriptions after Moustafa
and Slay, 2016).

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="2">

| class | train | test | description |
|:---|---:|---:|:---|
| Normal | 56,000 | 37,000 | Legitimate traffic (label 0) |
| Generic | 40,000 | 18,871 | Attacks that work against any block cipher |
| Exploits | 33,393 | 11,132 | Use of a known software vulnerability |
| Fuzzers | 18,184 | 6,062 | Malformed input sent to make a program fail |
| DoS | 12,264 | 4,089 | Overloading a server so users cannot reach it |
| Reconnaissance | 10,491 | 3,496 | Scanning and probing to gather information |
| Analysis | 2,000 | 677 | Port scans, spam and HTML-file attacks |
| Backdoor | 1,746 | 583 | Bypassing authentication for hidden remote access |
| Shellcode | 1,133 | 378 | Code payload an exploit uses to take control |
| Worms | 130 | 44 | Self-replicating malware that spreads on its own |

</div>

</div>

**Data preparation.** `scripts/01_prepare.py` reads both files with an
explicit schema and checks keys, targets and label consistency with
assertions; nothing is removed, because the official split is the
benchmark. <a href="#tbl-audit" class="quarto-xref">Table 2</a> lists
what the checks found.

<div id="tbl-audit">

Table 2: Data audit produced by 01_prepare.py (train / test).

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="3">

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

**Limitations.** The evaluation is constrained by its reliance on
synthetic attacks, 2015 traffic, and a single lab network (UNSW Canberra
Cyber Range), which limits generalization to contemporary enterprise
topologies and live adversary behavior. In addition, data leakage from
training overlap—specifically 4,247 test rows (5.2% of the test set)
duplicated from the training set—can artificially inflate reported
detection metrics. As a result, these findings should be treated as a
controlled baseline benchmark rather than proof of real-world
robustness.

# Q1. What distinguishes each attack category from normal traffic?

**Approach.** Per-class medians were computed inside DuckDB with SQL
(`outputs/tables/q1_sql_medians.sql`). Because every test on 175,341
rows is “significant”, features are ranked by effect size:
Kruskal–Wallis ε² across all classes, and Cliff’s delta for each attack
class against Normal (delta = P(attack \> normal) − P(attack \< normal),
from −1 to 1). Source and destination features were paired with a
regular expression on column names
(`^[sd](bytes|pkts|ttl|load|mean|loss)$`).

**Why rank-based effect sizes rather than Pearson correlation.** A
common screen for predictors is to correlate each feature with the
target. For the binary label this is Pearson’s point-biserial *r*; for
the ten unordered classes of `attack_cat` a correlation has no meaning,
because any numeric coding of the classes is arbitrary, and the
multi-class equivalent is the share of variance explained by class (η²
from one-way ANOVA). We use the rank-based versions of both:
Kruskal–Wallis ε² in place of η² (Kruskal and Wallis, 1952; Tomczak and
Tomczak, 2014), and Cliff’s delta, the rank-biserial correlation, in
place of *r* (Cliff, 1993). There are three reasons. First, the byte,
packet, load and rate features are heavily right-skewed with long tails,
so mean-based measures are driven by a few extreme flows, while ranks
are not. Second, ANOVA and Pearson inference assume roughly normal
groups with similar variances, which these features do not have. Third,
rank measures do not change under any monotone transformation (such as a
log), and neither do the threshold splits of a decision tree, so they
describe the features the way the Random Forest uses them. The same
reasoning leads us to use Spearman rather than Pearson correlation to
find redundant feature pairs. These measures look at one feature at a
time and cannot see interactions or redundancy, so Q3 checks which
features the trained model actually relies on (permutation importance).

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

Table 3: Features that best separate the ten classes (Kruskal–Wallis
effect size ε²).

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="6">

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

**Discussion**

Connection-count, rate, and TTL features create strong rank-based
separation across classes, led by `ct_dst_sport_ltm`
($\varepsilon^2 = 0.7006$), `ct_src_dport_ltm`
($\varepsilon^2 = 0.5959$), `sttl` ($\varepsilon^2 = 0.5885$),
`ct_srv_dst` ($\varepsilon^2 = 0.5555$), `ct_dst_ltm`
($\varepsilon^2 = 0.5480$), and `ct_srv_src` ($\varepsilon^2 = 0.5377$).
In practice, these patterns reflect coarse behavioural regimes rather
than clean payload signatures: `Generic` looks like high-rate,
single-direction flooding (median `rate` = 125,000.0, `dbytes` = 0,
`ct_srv_src` = 26), whereas `Normal` shows bidirectional exchanges
(median `sbytes` = 1,470, `dbytes` = 1,112, `sttl` = 31, `dttl` = 29).
However, multiple attack classes collapse onto nearly identical
medians—for instance, `DoS`, `Analysis`, and `Backdoor` all share a
median `dur` of 0.000009, `rate` of 111,111.0, `sttl` of 254, `dttl` of
0, and `dbytes` of 0—explaining why marginal rank tests overstate how
easily a classifier can tell them apart. At the same time,
Kruskal–Wallis tests and Cliff’s delta are marginal, univariate
summaries that ignore multivariate interactions and collinearity among
flow descriptors (such as Spearman $\rho = 1.0000$ between
`is_ftp_login` and `ct_ftp_cmd`, 0.9996 between `trans_depth` and
`ct_flw_http_mthd`, and 0.9968 between `tcprtt` and `synack`).
Furthermore, `service = '-'` accounts for 94,168 training rows and
47,153 test rows, and `is_ftp_login` contains values outside {0, 1} (22
in train, 4 in test), meaning categorical and flag semantics are coarser
than ideal.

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

Table 4: Test-set results. Accuracy looks much better than macro-F1
because large classes dominate it.

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="8">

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

**Discussion**

In binary detection, the Random Forest’s gains over simpler models are
incremental rather than dramatic (macro-F1: Random Forest 0.864,
Decision Tree 0.858, Logistic Regression 0.828). In 10-class
classification, Random Forest (0.517, 95% CI 0.503–0.529) and Decision
Tree (0.503) perform closely and sit well above Logistic Regression
(0.368) and the most-frequent-class baseline (0.062).

Across all trained models, Generic and Normal (and largely Exploits and
Reconnaissance) are classified most reliably, whereas Analysis and
Backdoor are the hardest across the board (with Random Forest reaching
0.0% recall on Analysis and very low recall on Backdoor and DoS).
Finally, the wide gap between overall accuracy (0.757 in 10-class; 0.870
in binary) and macro-F1 reflects severe class imbalance: Normal and
Generic dominate total flow count and mask under-detection of minority
attacks, whereas macro-F1 weights every class equally and exposes the
multi-class bottleneck.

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

Table 5: The five most frequent Random Forest errors on the test set.

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="11">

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

Table 6: Binary alerting with the Random Forest: default threshold vs a
threshold that keeps recall at 99%.

<div class="cell-output cell-output-display cell-output-markdown"
data-execution_count="14">

| Threshold rule | Cut-off | Precision | Recall | Missed attacks | False alarms | False-alarm rate |
|:---|---:|:---|:---|---:|---:|:---|
| default 0.5 | 0.5 | 81.7% | 98.4% | 726 | 9,962 | 26.9% |
| recall \>= 0.99 | 0.445 | 80.1% | 99.0% | 435 | 11,122 | 30.1% |

</div>

</div>

**Discussion**

Misclassifications are structured rather than random. The largest raw
error is `Normal` predicted as `Fuzzers` (7,659 flows, 20.70% of
37,000), while `DoS` (4,089 flows) is frequently absorbed into
`Exploits` (1,824, 44.61%) and `Backdoor` (1,159, 28.34%), `Analysis`
(677 flows) records `0.0000` recall (509, 75.18%, as `Exploits`), and
`Backdoor` (583 flows) records `0.1698` recall (459, 78.73%, as
`Exploits`). Re-weighting via `rf_balanced` raises balanced accuracy to
`0.6270` and boosts recall on `Backdoor` (`0.6895`) and `Shellcode`
(`0.8915`), yet lowers macro-F1 to `0.5125` and accuracy to `0.6930` as
`Normal` recall falls from `0.7561` to `0.6284`—an unsustainable alert
burden for SOC triage. On the binary side, shifting from `0.500` to
`0.445` reduces missed attacks from 726 to 435 (`0.9904` recall) at the
cost of 1,160 additional false alarms (11,122 total, `30.06%`
false-alarm rate). Finally, `sttl` dominates both permutation (`0.1471`)
and impurity (`0.1664`) importance, and removing TTL features drops
10-class macro-F1 to `0.4925` (`0.7530` accuracy), confirming reliance
on network-specific hop/OS artefacts. However, these error and ablation
diagnostics are restricted to post-hoc flow features without packet
payloads, host context, or analyst-verified incident labels, so we
cannot distinguish genuine semantic ambiguity from UNSW-NB15 labelling
noise; moreover, threshold tuning (`0.445`) and TTL ablation
(`rf_no_ttl`) were evaluated on the same official test set rather than a
separate calibration split or live topology-shift benchmark, leaving
real-world false-alarm drift unquantified. \`\`\`\[cite: 2\]

# Conclusion

For Q1, connection-count, rate, and TTL features drive separation across
classes, led by `ct_dst_sport_ltm` ($\varepsilon^2 = 0.7006$),
`ct_src_dport_ltm` ($\varepsilon^2 = 0.5959$), and `sttl`
($\varepsilon^2 = 0.5885$). Large classes like `Generic` diverge sharply
from `Normal` on connection and rate metrics (`ct_dst_sport_ltm`
$\delta = 0.971$, `dload` $\delta = -0.873$), whereas mid-volume and
stealthy classes overlap heavily in flow statistics.

For Q2, binary detection performs strongly (0.8703 accuracy, 0.8641
macro-F1, 0.8575 balanced accuracy, 0.9781 ROC-AUC, and 0.9822 PR-AUC),
while 10-class attribution remains the bottleneck (0.7573 accuracy,
0.5166 macro-F1, 95% CI: 0.5029–0.5287, 0.5551 balanced accuracy), only
slightly ahead of the Decision Tree (0.5034) and well above Logistic
Regression (0.3681) and the dummy baseline (0.0620). Severe class
imbalance (`Normal` 31.94%, `Generic` 22.81%, `Exploits` 19.04%
vs. `Worms` 0.07%) explains why headline accuracy overstates multi-class
readiness.

For Q3, errors cluster in `Exploits` overlap and `Normal` false alarms:
`Normal` $\rightarrow$ `Fuzzers` (7,659 flows, 20.70%), `DoS`
$\rightarrow$ `Exploits` (1,824, 44.61%), and `Analysis` at 0.0% recall
(75.18% predicted as `Exploits`). Balanced class weights raise balanced
accuracy to 0.6270 and lift minority recall, but reduce 10-class
macro-F1 to 0.5125 and accuracy to 0.6930. Finally, `sttl` leads both
permutation (0.1471) and impurity (0.1664) importance, and removing TTL
features drops macro-F1 to 0.4925 (0.7530 accuracy), highlighting
fragility to topology shifts.

Future work should validate the pipeline on newer post-2020 enterprise
captures and multi-network benchmarks covering encrypted traffic and
modern routing. It should also complement the official UNSW-NB15 split
with deduplicated and time- or host-grouped validation splits to measure
true out-of-sample generalisation without train–test leakage. In
production, teams should deploy scheduled retraining paired with
automated drift monitoring on `sttl`, `sbytes`, connection-count
distributions, alert volumes, and analyst-confirmed labels.
\`\`\`\[cite: 3\]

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

Across the lifecycle, setbacks spanned every stage from problem framing
to delivery. Data preparation (Phase 3: Cleaning and preparation) forced
us to preserve non-standard flags and missing-like categories
(`service = '-'`, `is_ftp_login` values outside `{0, 1}`) while
accommodating unseen test `state` values (`ACC`, `CLO`). Moving into
exploratory analysis (Phase 4: Exploratory analysis), strong
collinearity (`is_ftp_login` vs. `ct_ftp_cmd`, `tcprtt` vs. `synack`)
and overlapping attack medians complicated feature interpretation.
Later, during modelling (Phase 5: Modelling), gains over the Decision
Tree remained narrow (`0.5166` vs. `0.5034` macro-F1), dropping TTL
features lowered macro-F1 to `0.4925`, and class weighting reduced
`Normal` recall.

Our strongest practices were embedded directly into the workflow rather
than bolted on afterward. Reproducible ingestion—anchored by a verified
Kaggle mirror, checksums, licence notes, and provenance tracking—defined
data acquisition (Phase 2: Data acquisition). Exploratory analysis
(Phase 4: Exploratory analysis) paired non-parametric effect sizes with
correlation checks to expose separability and overlap early. For
modelling (Phase 5: Modelling), we benchmarked against simpler
baselines, ran TTL ablations, and weighed precision/recall and
class-weight trade-offs instead of relying on accuracy alone. Finally,
reporting (Phase 6: Visualisation and communication) kept tables and
figures code-driven and integrated Q1–Q3 limitations directly alongside
the findings. 

# Team contribution statement

- **Le Anh Quan (team leader):** Kept the group on schedule across
  milestones and owned the modeling and evaluation stages. By
  benchmarking the tuned Random Forest against dummy, logistic
  regression, and decision-tree baselines within one shared
  preprocessing pipeline, he ensured performance comparisons stayed fair
  and transparent. He also led the failure-mode analysis (balanced class
  weights, TTL feature ablation, permutation vs. impurity importance,
  and the 99% recall alerting threshold) to ground the Q3 limitations in
  quantitative evidence.

- **Dang Dang Minh:** Owned data provenance, stakeholder communication,
  and final report integration. He verified the official UNSW-NB15
  partitions through the Kaggle mirror during the university shutdown,
  logged checksums and licensing rules, and flagged quirks such as
  swapped filenames and `service = "-"` values so downstream scripts
  began from audited inputs. On the communication side, he translated
  technical methodology into plain-language presentation slides and
  assembled the final Quarto report, ensuring every table, figure, and
  written interpretation matched the saved pipeline outputs.

- **Nguyen Dinh Quy:** Owned data engineering, exploratory analysis, and
  repository reliability. He enforced explicit schemas and automated
  assertions in `01_prepare.py`, stored the prepared tables in DuckDB,
  and built the reproducible Q1 SQL and non-parametric effect-size
  analyses (`q1_kruskal`, Cliff’s delta, and Spearman collinearity
  checks). He also managed the team’s GitHub repository, branching
  workflow, and `generate_report.py` rebuild script so the project
  remained reproducible from raw files to rendered PDF.

All three team members contributed equitably throughout the project,
reviewed one another’s work during integration checkpoints, and resolved
minor version-control and formatting issues collaboratively without any
unresolved contribution disputes.

**Use of generative AI.** Generative AI was used to suggest initial
drafts and structures for the discussion part of the report, which the
group then reviewed, edited, and adapted to match our actual UNSW-NB15
findings, analysis, and voice. AI is also used to help form modularized
scripts, which avoids packing functions and callers in a single file,
and help with the flow of our report.



# Individual reflections

**Le Anh Quan** What I am most proud of is that this project let me
build a better version of one I had done before, mainly by applying the
Random Forest algorithm to the task. As team leader, I was also
responsible for the modelling and evaluation stages.

The hardest problem was detecting rare attack types in such an
imbalanced dataset. I tried to improve both overall accuracy and the
model’s ability to identify these attacks, but I could not achieve both.
Balanced class weights, for example, raised recall on Backdoor and
Shellcode, but lowered accuracy from 0.757 to 0.693 and caused more
normal traffic to be flagged.

One important decision was the alert threshold. I chose a cut-off of
0.445 to keep attack recall at 99%. This reduced missed attacks from 726
to 435, at the cost of 1,160 additional false alarms. Since the
threshold was selected on the test set, it still needs to be validated
on separate data.

Teamwork went smoothly, as we held frequent meetings to keep each other
up to date. Through this project, I gained a better understanding of
Random Forests and the trade-offs involved in evaluating them. If I did
the project again, I would try other models besides Random Forest and
compare how well they detect rare attacks.

**Dang Dang Minh**

In this project, I contributed to our UNSW NB15 Random Forest project
with data collection, slide development, and report preparation. In data
collection, I coordinated acquiring the official partitioned files
through a verified Kaggle mirror, verifying checksums and licensing
notes. With the presentation design, I structured the slide narrative,
design slide and translate technical methodology that people with a
non-technical background can understand. For the report, I edited and
reviewed the writing and ensured each graph was correctly associated
with its corresponding code. I also formatted the final document to make
sure there was proper visual flow.

One of the challenges our group faced was how to explain the class
imbalance, feature collinearity, and use of guards in the pipeline to
the audience in simplified, non-technical terms. We had similar issues
explaining this while attempting to scale vector diagrams to accommodate
longer titles. We were able to work through these issues by reviewing
and editing our material as many times as necessary.

From this project, I was able to learn more about reproducible data
acquisition, schemas, and reporting using code. I learned that, in order
to avoid last minute issues, it is important to clearly outline the
interface contract between the data, machine learning model, and
presentation layer.

On future projects, we should complete the outline of the report
earlier, create and update a document that outlines what variable names
will represent, and set aside time to proofread the document and make
formatting changes.

**Nguyen Dinh Quy**

My main responsibilities were data preparation, the exploratory analysis
for Q1, and keeping the repository reproducible. Two moments in the Q1
analysis changed how I think about choosing predictors.

The first came when I chose a method for screening features. In earlier
projects with a binary target I simply correlated each feature with the
label using Pearson’s *r*, and I expected to do the same here. I then
realised that this only works because a 0/1 label can be treated as a
number. With ten unordered attack categories, any numeric coding is
arbitrary, so a correlation with it means nothing. The multi-class
equivalent is the variance explained by class (ANOVA η²). Because our
byte and rate features are heavily skewed, we used its rank-based
version, Kruskal–Wallis ε². I now ask what type the target is before
picking a statistic, not after.

The second was comparing Q1 with the feature importance in Q3. I
expected the features with the highest ε² to be the forest’s strongest
predictors. Instead, `ct_dst_sport_ltm` and `ct_src_dport_ltm`, the top
two by ε², ranked 27th and 29th by permutation importance. Meanwhile
`smean`, 33rd by ε², ranked third. This showed me that a univariate test
measures how well a feature separates the classes on its own, while the
model values what a feature adds given all the others. The
connection-count features carry overlapping information, so shuffling
one costs little, and some features only become useful in combination.
Had I selected features by ε² alone, I would have dropped one of the
model’s most useful inputs. I will treat univariate tests as description
and check model-based importance before making any decision about
features.



# References

Cliff, N. (1993). Dominance statistics: ordinal analyses to answer
ordinal questions. *Psychological Bulletin*, 114(3), 494–509.

Kruskal, W. H. and Wallis, W. A. (1952). Use of ranks in one-criterion
variance analysis. *Journal of the American Statistical Association*,
47(260), 583–621.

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

Tomczak, M. and Tomczak, E. (2014). The need to report effect size
estimates revisited: an overview of some recommended measures of effect
size. *Trends in Sport Sciences*, 1(21), 19–25.



# Appendix

Each row of the data is one flow, a connection between a source (the
side that opens it) and a destination. A leading `s` in a feature name
means source to destination, a leading `d` destination to source. The
full original descriptions are in `outputs/tables/data_dictionary.csv`.

<div id="tbl-features">

Table 7: The 42 features of UNSW-NB15, grouped (after Moustafa and Slay,
2015).

| Group | Features | Meaning |
|:---|:---|:---|
| Connection | `dur`, `proto`, `service`, `state` | Duration (s); transport protocol; application service (`-` if none identified); connection state, e.g. FIN, INT, CON |
| Connection | `rate` | Not documented by the dataset authors; most likely packets per second |
| Volume | `spkts`, `dpkts`; `sbytes`, `dbytes` | Packets and bytes sent by each side |
| Volume | `sload`, `dload`; `smean`, `dmean` | Bits per second and mean packet size of each side |
| Volume | `sloss`, `dloss` | Packets retransmitted or dropped by each side |
| Timing | `sinpkt`, `dinpkt`; `sjit`, `djit` | Mean time between packets and its jitter (ms), each side |
| Timing | `synack`, `ackdat`, `tcprtt` | TCP handshake: SYN to SYN-ACK, SYN-ACK to ACK, and their sum (round-trip time) |
| Header | `sttl`, `dttl` | Time-to-live of each side’s packets; depends on the sender’s operating system and hop count |
| Header | `swin`, `dwin`; `stcpb`, `dtcpb` | TCP window size; TCP initial sequence number (effectively random) |
| Content | `trans_depth`, `response_body_len`, `ct_flw_http_mthd` | HTTP: pipelined requests, size of the server’s response, flows using methods such as GET and POST |
| Content | `is_ftp_login`, `ct_ftp_cmd` | FTP: 1 if a user and password were used (a few rows exceed 1); flows with an FTP command |
| Counts | `ct_srv_src`, `ct_srv_dst` | Of the last 100 connections, how many share this service and source / destination address |
| Counts | `ct_src_ltm`, `ct_dst_ltm`, `ct_dst_src_ltm` | … share the source address / destination address / both |
| Counts | `ct_src_dport_ltm`, `ct_dst_sport_ltm` | … share the source address and destination port / destination address and source port |
| Counts | `ct_state_ttl`, `is_sm_ips_ports` | Count by connection state within TTL ranges; 1 if source and destination address and port are identical |

</div>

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
