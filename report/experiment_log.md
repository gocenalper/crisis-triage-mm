# Experiment log

This log was compiled from the log files and the commands that were run. The "Alper's decision" column lists the decisions that are on record.

| Date (UTC+3) | What was done | What was observed | Alper's decision |
|---|---|---|---|
| 2026-11-29 01:30 | Set up the Python environment | Installation finished without errors (`logs/install.log`) | |
| 2026-11-29 01:33 | Ran the tests on synthetic data | 5/5 passed (`logs/pytest.log`) | |
| 2026-11-29 01:35 | Started downloading CrisisMMD from the official site | Connection dropped at 01:58, leaving an incomplete archive (`logs/download.log`) | |
| 2026-11-29 02:15 | Changed the source: images from QCRI's Hugging Face repository, splits from an Internet Archive copy | The image download was incomplete, which was only noticed on 2026-12-19 | |
| 2026-11-29 02:17 | Fixed a bug in `run_experiments.py`: the E4 and E5 models overwrote the E1 model | Tests passed again, 5/5 (`logs/pytest_after_fix.log`) | |
| 2026-11-29 02:27-03:11 | Machine-translated 16,058 tweets into Turkish | Translation complete, 2 translations are empty (`logs/pretranslate.log`) | |
| 2026-12-19 17:30 | Audited the data | 1,000 images of the Sri Lanka floods were missing; in the `damage` task, training and test share 62 tweets | Run the experiments |
| 2026-12-19 17:32 | Downloaded the 1,000 missing images and compared the size of all 18,082 files with the repository listing | No missing files and no wrong sizes | Approved downloading the missing images |
| 2026-12-19 | Added two measurements to E5: each earthquake separately, and both models on the same official test rows | The earlier design scored the two models on different rows | |
| 2026-12-19 17:31-17:47 | Extracted features for all 18,082 pairs | No missing images (`logs/extract_full.log`) | |
| 2026-12-19 | Ran E1-E5 on 3 tasks with 5 seeds | Fusion helped on `humanitarian` and `informative`, but not on `damage` (`results/summary_stats.txt`) | |
| 2026-12-19 | Re-ran `damage` without the tweets shared between splits | Mean macro-F1 fell from 56.6 to 55.1; the conclusion did not change | |
| 2026-12-19 | Scored test rows with conflicting text and image labels separately | On `informative`, fusion accuracy is about 92% where the labels agree and about 50% where they differ | |
| 2026-12-19 | Drafted the report | `report/report.pdf` | Asked for everything to be in English |
| 2026-12-19 | Moved the report to the IEEE conference format | 5 pages; the results did not change | Asked for the IEEE format |
| 2026-12-19 | Published the project to a new GitHub repository | Dataset, features and translations left out | Asked for a new repository under his name |
| 2026-12-19 | Cloned the repository and ran all experiments again with the existing environment, data and features | All 9,780 records identical to the committed ones | Asked whether the project had been tested |
