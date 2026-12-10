# Planning

The project follows an **iterative-incremental** process model: four working increments, each passing through plan, design, build, test and review. It runs from 13 October 2026 to the final presentation on 11 December 2026.

![Iterative-incremental process model](../diagrams/process-model.png)

## Project board

Tasks are tracked on the [Hidden Twin - CCA Project Board](https://github.com/users/Sohanpai/projects/5) (GitHub Projects). Each card is a repository issue (#5 to #26) with an owner label and a milestone (M1 to M5).

![Project board, 10 Dec 2026](project-board.jpg)

## Increments

| Increment | Goal | Demonstrable output |
| --- | --- | --- |
| 1. Crowd forecaster | Predict a daily crowd index for any place and date | `python -m src.crowd_model forecast coorg 2026-12-24 2026-12-31`; MAE vs baseline |
| 2. Twin retrieval | Find places that feel similar | TF-IDF embeddings + FAISS search; precision@3 vs hand-labelled twins |
| 3. Ranker and app | Combine similarity, crowd relief and distance in a usable UI | Streamlit app with forecast chart, twin cards and map |
| 4. Multimodal and evaluation | Add photos to embeddings and measure load-balancing | CLIP backend, Gini and crowd-drop simulation, final report and demo |

## Schedule

![Gantt chart, Oct–Dec 2026](../diagrams/gantt-chart.png)

## Milestones

| ID | Milestone | Planned date |
| --- | --- | --- |
| M1 | Requirements and scope agreed | 19 Oct 2026 |
| M2 | Forecaster beats baseline | 9 Nov 2026 |
| M3 | App works end to end (lite mode) | 30 Nov 2026 |
| M4 | Code published on GitHub | 9 Dec 2026 |
| M5 | Final report and presentation | 11 Dec 2026 |

## Responsibility allocation (RACI)

R = responsible, A = accountable, C = consulted.

| Work package | Vansh | Sohan | Satyam | Aditya |
| --- | --- | --- | --- | --- |
| 1. Project management | R, A | C | C | C |
| 2. Requirements and process model | R | C | C | A |
| 3. Crowd forecaster | C | R, A | — | C |
| 4. Twin retrieval | — | C | R, A | C |
| 5. Ranker and app | C | C | R | R, A |
| 6. Multimodal and evaluation | — | C | R | R, A |
| 7. Design models | R, A | C | C | C |
| 8. Report and presentation | R, A | R | R | R |

## Risks

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| No real daily footfall data | High | High | Synthetic generator with realistic effects; same CSV format so real data can be swapped in |
| CLIP model (~350 MB) or photo download fails | Medium | Medium | `--lite` TF-IDF mode runs the full pipeline without torch |
| Wikimedia images off-topic or wrongly licensed | Medium | Medium | Manual spot-check; licence check before publication |
| Recommended twins become new hotspots | Medium | High | Overload filter drops twins with crowd ≥ 80; per-twin routing cap proposed |
| Team member unavailable during exams | Medium | Medium | Second member consulted per module; work tracked on the board |
| Scope creep | Medium | Medium | Scope fixed in the report (Section 1.3); new ideas go to the backlog |
| Merge conflicts on shared files | Low | Low | Branch per feature, pull request review before merge |

Full work breakdown structure: [CCA report, Section 4](../report/).
