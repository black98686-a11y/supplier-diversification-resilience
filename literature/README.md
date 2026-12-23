# Literature review: protocol, matrix and gap synthesis

This folder backs Section 2 of the paper. `matrix.csv` is the study-level evidence table:
**214 studies**, each with authors, year, outlet, method, theme, a one-line finding, a
`verified` flag and, where the record was retrieved live, a source URL.

## Search protocol (what was actually done)

- **Sources:** web index (publisher pages: INFORMS, Elsevier, Springer, Wiley, Taylor & Francis,
  Emerald, Sage, MDPI, Nature/PLOS, Cambridge), plus OECD, IEA, JRC, World Bank and central-bank
  publications.
- **Rounds:** 28 searches, 3 query strings each (84 query strings, with overlap between rounds).
  The first 10 searches (30 strings) built the original corpus of 96; 18 further searches
  (54 strings) extended it to 214 in three batches: sourcing-and-resilience empirics; correlated
  and regional disruption models plus robust/DRO optimisation; metrics and reviews; propagation
  and network evidence; lead-time and dual-sourcing inventory theory; empirical concentration and
  firm performance; ripple effect and viability; supplier selection under risk; concentration
  measurement; relocation/reshoring; survey-based resilience studies; stochastic network design;
  risk pooling.
- **Example strings:** *supplier diversification supply chain resilience empirical*; *dual sourcing
  supply disruption stochastic model journal*; *correlated supply disruptions regional global
  sourcing model*; *distributionally robust optimization supply chain disruption sourcing*;
  *supply chain resilience metrics review measurement*; *COVID-19 supply chain disruption empirical
  evidence firm*; *capacity reservation backup supplier contract supply disruption*; *supply chain
  propagation natural disaster firm-level evidence*; *dual sourcing lead time uncertainty inventory
  model*; *supplier concentration cost of capital firm value empirical*; *ripple effect supply chain
  disruption viability Ivanov Dolgui*; *supplier selection risk multi-criteria decision making*;
  *effective number of suppliers diversification index measurement*; *option contract flexible
  capacity procurement supply disruption*; *global sourcing country selection cost risk trade-off
  offshoring*; *two-stage stochastic programming resilient supply chain network design disruption*;
  *inventory risk pooling correlated demand bullwhip supply chain*; *single sourcing relationship
  commitment supplier partnership vs multiple sourcing*.
- **Inclusion:** peer-reviewed work on (i) sourcing under supply disruption, (ii) resilience
  measurement or quantification, (iii) robust/stochastic optimisation with disruption,
  (iv) concentration/exposure measurement (including policy statistics), (v) propagation evidence,
  (vi) empirical links between supply-base structure and firm outcomes.
- **Exclusion:** purely qualitative resilience frameworks with no measurable construct; work on
  financial-portfolio diversification with no sourcing analogue; vendor white papers.
- **De-duplication:** rows are merged on a normalised title key; 13 candidate rows were dropped as
  duplicates of studies already in the table (for example Dong and Geng 2022, Behzadi et al. 2020,
  Sawik 2021). Ids and titles are unique across all 214 rows.

## Coverage, stated honestly

`matrix.csv` contains **214 studies**: **167** recovered from a live search with a citable record
(49 of these were retrieved in the earlier project round without a saved permalink, so 118 rows
carry a URL), and **47** canonical works in the sourcing/disruption/robust-optimisation canon that
were added from prior knowledge of the field and are marked `canonical`. Nothing was invented to
reach a round number: where an author list could not be read from retrieved metadata, the authors
field is `-` and the row is checkable through its title and URL.

This is a curated evidence table, not a PRISMA census. A formal census would require Scopus/WoS
export, documented screening decisions at title, abstract and full-text stages, and an
inter-rater agreement statistic; none of that was done, and no such claim is made in the paper.
What the table supports is a defensible statement about which streams exist, what each
establishes and which questions remain open.

## Corpus composition (counted from `matrix.csv`)

| Method group | n |
|---|---|
| Empirical (firm, industry or trade data; includes survey SEM/PLS) | 61 |
| Analytical (closed-form models; includes theory) | 43 |
| Stochastic, robust and distributionally robust optimisation | 30 |
| Optimisation and simulation studies (MILP, MIP, system dynamics, ABM) | 23 |
| Reviews and conceptual papers | 22 |
| Network and input-output measurement | 9 |
| Policy and practitioner analyses | 6 |
| Multi-criteria decision models and other | 20 |

163 of the 214 studies are from 2015 or later and 133 from 2020 or later, so the table is not
weighted towards the older canon.

## Six streams and what each establishes

| Stream | What it establishes | What it does not |
|---|---|---|
| Unreliable-supplier newsvendor and dual sourcing | Diversification has value via risk pooling; a single strategy (inventory vs sourcing) is often optimal; rare-long favours sourcing | Correlation is a parameter, not a generated structure |
| Correlated and regional disruption models | Regional and global scenarios are modelable; CVaR-based portfolio selection; correlated yields can make sole-sourcing optimal | No economic threshold in terms of the correlation structure; buffers usually exogenous |
| Resilience concepts and metrics | Absorb-adapt-recover; TTR/TTS; hundreds of metrics catalogued | Metrics are not tied to a portfolio decision; HHI used uncritically in policy |
| Robust / DRO optimisation | Tractable ambiguity sets (moment, phi-divergence, Wasserstein); CVaR linearisation; SAA bounds | Ambiguity used to robustify demand, rarely the disruption correlation matrix; almost never evaluated out of sample |
| Empirical concentration, resilience and firm outcomes | Concentration helps and hurts depending on phase, region and relationship; diversification effects are heterogeneous | No ex-ante construct that predicts which regime a firm is in |
| Network exposure and propagation | Exposure is a network property; shocks propagate via input specificity | Firm-level decisions (portfolio, buffer, option) are absent |

## Seven gaps, and which ones this paper closes

1. **Correlation is exogenous.** Most sourcing models take pairwise correlation as given.
   *Closed:* correlation is generated by a global/regional/idiosyncratic shock process (Def. 1),
   so it responds to geography and hazard rates.
2. **No closed-form threshold in terms of correlation structure.** *Closed:* Propositions 1–2 give
   the marginal value of the n-th source and the cross-region premium
   $(1-u)w(1-w)(1-v)^2$.
3. **HHI used as a resilience metric without justification.** *Closed:* Proposition 3 shows HHI is
   ESC at zero correlation; Corollary 1 shows rankings are not invariant to the risk environment;
   Table 7 holds weights fixed while tail risk triples.
4. **Buffers, options and portfolio treated separately.** *Closed:* one MILP chooses supplier set,
   contracted volume under incremental discounts, buffer and emergency option jointly.
5. **In-sample evaluation.** *Open in most of the literature; closed here:* every policy is
   evaluated on 3,000 independent years, and the optimiser–simulator gap (~24%) is reported.
6. **Ambiguity applied to demand only.** *Partly closed:* ε-contamination on the scenario
   distribution shows robustification *increases* diversification and can be free out of sample.
7. **No ex-ante predictor of when concentration is defensible.** *Partly closed:* the λ* rule and
   the break-even premium give decision thresholds; a full empirical test across firms is future work.

## Where the paper's claims come from

Every quantitative claim in the paper traces to `results/*.csv`, generated by `src/experiments.py`.
The matrix is used for positioning and for the gap table, not as a source of numbers. The paper
cites ~57 of the 214 studies: the subset that bears directly on the argument.
