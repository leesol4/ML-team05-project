# ML Team 05: Website Fingerprinting on Tor

This repository has two projects. Each folder has its own README with results, method and a complete step-by-step guide to reproduce them.

| Folder | Project | Headline result (Test) |
|---|---|---|
| [`main_project/`](main_project/README.md) | Multi-view LightGBM ensemble with a geometric-mean combination rule, on the course dataset (95 monitored sites + unmonitored traffic) | S1 Closed95 accuracy 70.11% (from 68.63%); S0 Closed95 94.74%; S1 Open96 TPR(site) 57.74% at 2.60% FPR |
| [`extra_credit/`](extra_credit/README.md) | Attack on traffic protected by the TrafficSliver defense (BigEnough XL, BWR splitting) | Closed95 accuracy 21.92% (baseline 13.35%); Binary F1 66.91% (baseline 57.63%) |

Both projects were retrained from the raw data on a Linux server, and the results matched the reported values closely (main project: largest difference 0.14 pp; extra credit: 0.84 pp). The details are in section 5.5 of each README.

Raw datasets are not included. Each README says which files to get from the course data and where to put them.

```bash
git clone https://github.com/leesol4/ML-team05-project.git
cd ML-team05-project/main_project      # or: cd ML-team05-project/extra_credit
```
