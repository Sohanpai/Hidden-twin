# Requirements

Hidden Twin has 10 functional and 8 non-functional requirements. Each one traces to a module in this repository so it can be demonstrated and tested.

## Functional requirements

| ID | Requirement | Module |
| --- | --- | --- |
| FR1 | The user selects a destination from the list of 35 places. | `app.py` |
| FR2 | The user selects a travel date range, the number of alternatives (1–8) and, optionally, the ranking weights. | `app.py` |
| FR3 | The system forecasts a daily crowd index (0–100) for the destination and its candidates over the chosen dates. | `src/crowd_model.py` |
| FR4 | The system converts each crowd index into a capacity label: low (<35), moderate (35–59), high (60–79), overloaded (≥80). | `src/config.py` |
| FR5 | The system builds an embedding for every place from its photos and text (CLIP), or from text only (TF-IDF lite mode). | `src/embeddings.py` |
| FR6 | The system retrieves the 20 most similar candidates by cosine similarity. | `src/index.py` |
| FR7 | The system re-ranks candidates by score = 0.6 × similarity + 0.3 × crowd relief − 0.1 × distance, and drops candidates that are overloaded or weakly similar. | `src/ranker.py` |
| FR8 | The system explains each twin: shared tags, crowd drop (%), distance (km) and similarity score. | `src/ranker.py`, `app.py` |
| FR9 | The system shows a forecast chart (dates ±14 days), twin cards and a map. | `app.py` |
| FR10 | The developer can regenerate data, retrain the model, rebuild embeddings and run the evaluation with one command. | `run_all.py`, `src/evaluate.py` |

## Non-functional requirements

| ID | Category | Requirement |
| --- | --- | --- |
| NFR1 | Performance | A search returns results in under 2 seconds on a student laptop after models are loaded (cached with `st.cache_resource`). |
| NFR2 | Accuracy | The crowd forecast beats the seasonal-profile baseline on MAE for the held-out year. |
| NFR3 | Portability | Runs on Windows, macOS and Linux with Python 3.10+; no GPU required in lite mode. |
| NFR4 | Usability | A first-time user gets recommendations in three inputs: place, dates, number of alternatives. |
| NFR5 | Maintainability | All settings (weights, thresholds, date ranges, model names) live in `src/config.py`. |
| NFR6 | Replaceability | Synthetic data can be replaced by real data with the same columns (`place_id, date, crowd, rain_mm`) without code changes. |
| NFR7 | Privacy | No personal data is collected or stored; the app has no login. |
| NFR8 | Licensing | Only openly licensed images and open-source libraries are used, with sources acknowledged. |

## Stakeholders

| Stakeholder | Interest in the system |
| --- | --- |
| Travellers and families | Avoid crowds and find a comparable trip on their dates |
| Residents of popular destinations | Less congestion, waste and pressure on water and roads |
| Communities near lesser-known places | More visitors and local income, within carrying capacity |
| State tourism departments | A tool to spread demand and plan for peak periods |
| Homestay, hotel and tour operators | Better-balanced bookings across the year |
| Environmental and forest authorities | Lower pressure on sensitive ecosystems and wildlife areas |
| Development team and faculty guide | Build, assess and maintain the system |

## How requirements were gathered

From the team's own travel experience, news coverage of peak-season congestion in hill stations, and discussion of what a traveller needs before choosing an alternative (similar feel, lower crowd, reasonable distance). The gold list of similar places used in evaluation was hand-labelled by the team.

Full details: [CCA report, Sections 1–2](../report/).
