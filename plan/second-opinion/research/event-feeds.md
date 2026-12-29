> **v5 background copy.** Research input for the v5 spec, copied into `research/` as background only; where it and the spec files differ, the spec files win. Paths such as `/tmp/v4/build/` and `/tmp/v5/` refer to the research workspace; in this folder, v4's files are the spec files beside `research/`, and `/tmp/v5/mockup.html` is `VIEW-MOCKUP.html`.

# Official event feeds for the second opinion (research, Dec 17, 2026)

Topic: free, official, machine-readable feeds that report material company events that SEC filings report late or not at all, so the second-opinion view can show them. The trial missed DexCom's Dec 3 Medicare coverage proposal (TRIAL-READS.md finding 8).

How this was checked. This sandbox's shell could not reach any of these hosts (the proxy refused api.fda.gov, saferproducts.gov, courtlistener.com, api.gdeltproject.org and others). Every live query below ran through a fetch tool that summarises the response. So the counts, field names and records are as that tool reported them on Dec 17, 2026. Milestone work must re-run each query in code and save the raw JSON as a fixture before relying on it. Anything I could not open or run is marked **not verified**.

---

## 1. The DexCom miss, traced

| Question | Answer | Source opened |
|---|---|---|
| What was it? | A **proposed Local Coverage Determination (LCD)**, "Glucose Monitors", **DL33822**, from the two DME MACs (CGS and Noridian). It would limit Medicare CGM coverage for non-insulin type 2 patients to those not at glycemic goal after ≥3 months on other drugs. | Noridian JD DME notice "Posted December 3, 2026", comments close Jan 16, 2027, open meeting Jan 6, 2027: https://med.noridianmedicare.com/web/jddme/policies/dmd-articles/2026/proposed-lcd-released-for-comment-glucose-monitors |
| Market reaction | DXCM fell more than 15% on Dec 3; Abbott fell more than 3% | https://www.mddionline.com/diabetes/medicare-s-narrow-cgm-proposal-sends-dexcom-abbott-shares-tumbling |
| Was it in the Federal Register? | **No.** LCDs are contractor documents published in the Medicare Coverage Database (MCD), not in the Federal Register. A Federal Register search for "continuous glucose" returned FDA and CMS documents, but not this one (see section 3.3). | FR query in 3.3 |
| Did DexCom file an 8-K about it? | **Not found.** EDGAR full-text search for "glucose" in DexCom's own 8-Ks, Nov 25 to Dec 17, 2026, returned 0 hits. The EFTS index can lag by a day or so, so treat this as "none found as of Dec 17". | https://efts.sec.gov/LATEST/search-index?q=%22glucose%22&dateRange=custom&startdt=2026-11-25&enddt=2026-12-17&forms=8-K&ciks=0001093557 |
| Which free feed has it? | **The CMS Coverage API, proposed-LCD report.** No key and no license token are needed for the report endpoints. | https://api.coverage.cms.gov/v1/reports/local-coverage-proposed-lcds returned 99 records. The DL33822 row: `document_display_id: DL33822`, `title: Glucose Monitors`, `note: (Comments End 01/16/2027)`, `contractor_name_type: CGS Administrators, LLC (DME MAC) / Noridian Healthcare Solutions, LLC (DME MAC)`, `updated_on: 11/24/2026`, `url: https://www.cms.gov/medicare-coverage-database/view/lcd.aspx?lcdid=40282&ver=13` |

Two lessons for the design:
- **The most damaging event for a device maker was a payer document that names no company.** Matching by company name would have missed it. Each ticker needs a short list of topic terms, such as "glucose monitor", alongside its names.
- **The record's own date (`updated_on` 11/24/2026) is earlier than its public posting (Dec 3).** The module must date an event by when our code first saw it, and keep the agency's dates only as labels. I could not verify whether the API listed DL33822 before Dec 3.

A related gap in the filings path. DexCom's March 2025 FDA warning letter reached EDGAR only as an 8-K under **Items 7.01 and 8.01**: https://www.sec.gov/Archives/edgar/data/1093557/000109355725000047/dxcm-20250304.htm. BUILD-SPEC.md section 5.6 treats 7.01 and 8.01 8-Ks as routine, so they never change the vintage and are not in the flag rules (10.1). A code keyword scan of 7.01 and 8.01 8-K text is the cheapest event source of all, because the pipeline already fetches those filings (see 3.2).

---

## 2. Ranking by value per effort

"Value" means how likely a feed is to surface a material event for the current top 25 that the filings read did not carry. "Effort" covers code, matching upkeep and terms risk.

| Rank | Feed | Names it serves in the Dec 16 top 25 | Value | Effort | Key / terms | Verdict for v1 |
|---|---|---|---|---|---|---|
| 1 | CMS Coverage API: proposed LCDs, plus national coverage reports | DXCM (any device or health-care name) | High | Very low: 1–3 requests a night, topic-term match | No key for reports | **Build** |
| 2 | Keyword scan of 8-K Items 7.01 and 8.01 (SEC data already fetched) | All 25 | High | Low: code only, no new host | Existing SEC UA | **Build** |
| 3 | Federal Register API: documents and public inspection | DXCM (CMS, FDA), MU/SNDK/NTAP (BIS export rules), EXPE (FTC), EVRG/ED/ES (FERC notices), EXPD/DECK/TPR/BBY (tariff/CBP), refiners (EPA) | High breadth, noisy | Low code; medium term-list upkeep | No key | **Build**, with agency, type and term filters |
| 4 | openFDA device recall + enforcement (+510(k)/PMA) | DXCM | High for DXCM | Very low | No key at our volume (1,000 a day per IP) | **Build** |
| 5 | CPSC Recalls API (saferproducts.gov) | SWK, MAS, BBY (own brand), and rarely DECK/TPR | Medium | Low; match on company fields only | No key | **Build** |
| 6 | EDGAR full-text search for mentions in **other** companies' filings | All, mostly counterparties (customers, partners, acquirers) | Medium | Medium: noise filtering | Undocumented endpoint, so terms unclear; SEC fair-access limits apply | v1.1 |
| 7 | OpenFEMA disaster declarations + USGS quake feed + NHC storms | ACGL, EG, ALL (sector context) | Medium as context | Low | No key | v1.1, as one sector line for insurers only |
| 8 | SEC litigation releases RSS | All (rare hits, high severity) | Low hit rate | Trivial | No key | **Build** (cheap) |
| 9 | DOJ press-release API | All (rare hits) | Low | Low–medium (title noise) | No key; ≤4 req/s | v1.1 |
| 10 | CourtListener RECAP (federal dockets) | All (securities class actions, antitrust) | Medium | Medium; needs a free account token, and the free rate was cut in 2026 | Token; terms not read | Later; owner must create the account |
| 11 | FDA warning letters | DXCM | Medium | High: no open API (Data Dashboard API needs credentials) | Registration | Skip; often 8-K'd anyway (DXCM 2025) |
| 12 | regulations.gov API | Same as FR, plus comment dockets | Low added value | Medium | api.data.gov key | Skip (FR covers it) |
| 13 | FCC ECFS API | CMCSA | Low–medium | Medium | Free key | Later |
| 14 | EIA API v2 | VLO, MPC, PSX, APA, EOG | Context, not events | Medium | Free key | Skip for events |
| 15 | State utility commission dockets (NY DPS DMM, MO PSC EFIS, CT PURA, KS KCC) | ED, ES, EVRG | High in principle | High: HTML only, no feeds; terms unread | — | Skip v1; rely on 8-Ks and FR FERC notices |
| 16 | NRC reactor status / event reports | EVRG (Wolf Creek) | Low | Medium (HTML; monthly TXT) | — | Skip |
| 17 | USITC EDIS web service | CF (trade cases), MU/SNDK (Section 337) | Low | Medium (XML, anonymous metadata only) | Anonymous OK | Skip |
| 18 | USPTO PTAB (ODP) | MU, SNDK, NTAP | Low | Medium | Key (details **not verified**) | Skip |
| 19 | FINRA short interest | — | Not an event | — | Public credential "Limited"; non-commercial use language | Skip |
| 20 | WARN notices | — | Low | High (state by state; no federal API) | — | Skip |
| 21 | NHTSA recalls | None (no automakers in top 25) | — | — | **not verified** (host blocked here) | Skip |
| 22 | GDELT | All | Already in spec (10.2) | — | Free; citation and link required | Keep as is |
| 23 | Company IR RSS feeds | All | Duplicates wire services and 8-Ks | Medium (one URL per company) | **not verified** | Skip |

---

## 3. Feed tables

Each table gives: what it is, the API/URL, auth, rate limits, terms, ticker mapping, latency, the top-25 names it would help, and a real record I saw.

### 3.1 CMS Coverage API (Medicare Coverage Database)

| Field | Detail |
|---|---|
| What | Proposed and final LCDs (local contractor coverage rules), billing articles, NCDs, national coverage analyses (NCAs), MEDCAC meetings, technology assessments |
| API | Base `https://api.coverage.cms.gov/`. Reports: `v1/reports/local-coverage-proposed-lcds`, `v1/reports/local-coverage-final-lcds`, `v1/reports/local-coverage-articles`, `v1/reports/national-coverage-ncd/`, `v1/reports/national-coverage-ncacal/`, `v1/reports/national-coverage-medcac-meetings/` (release notes: https://api.coverage.cms.gov/docs/release_notes) |
| Auth | "Anyone can access the Coverage API, and without an API key" (https://api.coverage.cms.gov/). **LCD and Article data endpoints (`/v1/data/lcd/...`) need a one-hour license token.** You get it by calling `/v1/metadata/license-agreement/`, which accepts the AMA/ADA/AHA licences (CPT and CDT codes). **Use the report endpoints only.** They return titles, ids, dates and URLs, which is all the view needs, and accepting code licences is the owner's decision. |
| Rate limits | "10,000 requests per second" across all clients. We need 2–4 requests a night. |
| Terms | No separate terms page found beyond the licence agreements above. Public CMS data. |
| Ticker mapping | **By topic, not company name.** LCDs name products by category. A tracked file maps a ticker to terms, for example DXCM: "glucose monitor", "continuous glucose", "CGM"; Abbott would share the same terms. A match on the title or note fields gives an event for every ticker that lists that term. |
| Latency | Same day as posting, assuming the report updates on release. **Not verified:** whether rows appear before the public notice (`updated_on` was 11/24 for a Dec 3 posting). |
| Would have helped | **DXCM** (Dec 3, 2026). |
| Real record | DL33822 "Glucose Monitors", note "(Comments End 01/16/2027)", 99 proposed LCDs in the report on Dec 17 (https://api.coverage.cms.gov/v1/reports/local-coverage-proposed-lcds). |

### 3.2 8-K Items 7.01 and 8.01 keyword scan (no new host)

| Field | Detail |
|---|---|
| What | Code reads the text (and EX-99.1) of every 7.01/8.01 8-K in the last 90 days for the 25 names and flags event keywords. Fixed keyword list: `warning letter`, `recall`, `Form 483`, `subpoena`, `civil investigative demand`, `Department of Justice`, `Federal Trade Commission`, `consent decree`, `coverage determination`, `CMS`, `rate case`, `rate order`, `Notice of Proposed`, `cybersecurity incident`, `class action`, `strike`, `outage`, `force majeure`, `explosion`, `fire at`. Each keyword must be in the body, not negated within 40 characters, using the same negation style as 10.1. |
| API | `https://www.sec.gov/Archives/...`, already fetched for flags (BUILD-SPEC.md 4.2, rule 4: "every 8-K in the last 24 months") |
| Auth / limits / terms | Existing declared User-Agent, ≤8 req/s (SEC: "Current max request rate: 10 requests/second", https://www.sec.gov/os/accessing-edgar-data) |
| Ticker mapping | CIK from the existing `insider_activity.ticker_map` |
| Latency | Same as the 8-K: usually within 4 business days of the event |
| Would have helped | **DXCM** March 2025 warning letter: 8-K Items 7.01 and 8.01, https://www.sec.gov/Archives/edgar/data/1093557/000109355725000047/dxcm-20250304.htm. Today that filing is "routine" and changes nothing. |
| Real record | The 8-K above: "received a warning letter from the U.S. Food and Drug Administration" on March 4, 2025, after inspections in San Diego and Mesa, Arizona. |

### 3.3 Federal Register API

| Field | Detail |
|---|---|
| What | Every rule, proposed rule and notice from federal agencies, plus documents on public inspection, which are viewable the business day before publication |
| API | `https://www.federalregister.gov/api/v1/documents.json` with `conditions[term]`, `conditions[agencies][]`, `conditions[type][]` (RULE, PRORULE, NOTICE), `conditions[publication_date][gte]`, `order=newest`, `per_page`. Public-inspection search and current endpoints exist (https://www.federalregister.gov/reader-aids/developer-resources/rest-api). |
| Auth | "No API keys are needed" |
| Rate limits | None stated; paging is capped at the first 2,000 results, so narrow by date. Self-impose 1 req/s. |
| Terms | Republishers may not use NARA/OFR logos or seals. No other restriction found. |
| Ticker mapping | Two routes. (a) **Company-name term**, exact phrase, with agency filter. This is noisy: "Expedia" returned 34 documents, mostly old FTC premerger notices. (b) **Topic term + agency** per ticker, for example DXCM: CMS and FDA with "continuous glucose"; MU/SNDK: BIS with "semiconductor", "memory", "Entity List"; EXPD: CBP and USTR with "tariff"; EVRG: FERC with "Evergy". The module shows only documents typed RULE or PRORULE, plus NOTICEs from a short per-ticker agency allowlist. |
| Latency | Publication day, or one day earlier through public inspection |
| Would have helped | DXCM (CMS and FDA rules), EXPE (FTC fee rule), EVRG (FERC notices), MU/SNDK/NTAP (BIS). **It would not have caught DL33822** (see section 1). |
| Real records | `conditions[term]="continuous glucose"` returned 89 documents. Newest: FDA class II classification order for an integrated CGM system with a dexamethasone-containing sensor, 2026-12-17, doc 2026-25662 (which company's product is not verified). CMS "CY 2027 Home Health PPS ... DMEPOS" rule, 2026-11-09, doc 2026-22750. FERC with term "Evergy": 256 documents; e.g. 2026-11-24 doc 2026-23894, "Notice of Schedule for the Preparation of an Environmental Assessment for the Evergy Mcnew Power Plant Delivery Project". "Expedia": FTC "Trade Regulation Rule on Unfair or Deceptive Fees", 2025-01-10, doc 2024-30293. BIS RULE: 747 documents; newest 2026-09-24 doc 2026-19537 (polysilicon stockpiling measures). Queries: https://www.federalregister.gov/api/v1/documents.json?conditions[term]=%22continuous+glucose%22&order=newest&per_page=5 and the agency variants shown in section 6. |

### 3.4 openFDA device endpoints

| Field | Detail |
|---|---|
| What | `device/recall` (per-product recall records, with `res_event_number` grouping), `device/enforcement` (weekly enforcement report, with Class I/II/III), `device/510k`, `device/pma`, `device/event` (MAUDE adverse events; huge and noisy for CGMs, so use counts only, if at all) |
| API | `https://api.fda.gov/device/recall.json?search=recalling_firm:dexcom&sort=event_date_posted:desc&limit=5` |
| Auth / limits | No key: 240 requests a minute and 1,000 a day per IP. A free key raises the daily cap to 120,000 (https://open.fda.gov/apis/authentication). No key is needed here. |
| Terms | Public domain US government data. The enforcement response notes the data is unvalidated and not for medical decisions on its own. |
| Ticker mapping | `recalling_firm` / `applicant` exact firm names per ticker in the tracked mapping file ("Dexcom, Inc."). Optionally add `openfda.k_number` or product codes. |
| Latency | Recall initiation to posting was about 4 weeks for DexCom's records (2026-05-27 → 2026-06-24; 2026-04-14 → 2026-05-11). Enforcement report rows came a further 1–3 weeks later. `meta.last_updated` was 2026-12-12 (recall) and 2026-12-09 (enforcement) when checked on Dec 17. |
| Would have helped | **DXCM.** These recalls are often below 8-K materiality. |
| Real records | Recall endpoint, 29 DexCom records. res_event 98968: G7 US retail sensor 1-pack. Initiated 2026-05-27, posted 2026-06-24, enforcement Class II, report date 2026-07-01. The reason was scrap sensors stolen during destruction and resold, with some lots not properly sterilized. res_event 98639: G7 iOS/watchOS and ONE+ iOS apps, a software defect that delayed readings and alerts. Initiated 2026-04-14, posted 2026-05-11, Class II. res_event 97607: G6 Android app crash, Class I, report date 2025-11-05. Enforcement query: https://api.fda.gov/device/enforcement.json?search=recalling_firm:dexcom&sort=report_date:desc&limit=5 |

### 3.5 CPSC Recalls API

| Field | Detail |
|---|---|
| What | Every CPSC recall, with Manufacturers, Importers, Distributors and Retailers as separate lists, unit counts, hazards and remedies |
| API | `https://www.saferproducts.gov/RestWebServices/Recall?format=json&...`. Parameters include `RecallDateStart`, `RecallDateEnd`, `LastPublishDateStart`, `Manufacturer`, `Importer`, `Distributor`, `Retailer`, `RecallTitle` (programmer's guide: https://www.cpsc.gov/s3fs-public/RecallRetrievalWebServicesProgrammersGuide20180917.pdf). A misspelled parameter returns **all** records, so the client must check the parameter names. |
| Auth / limits | None stated |
| Terms | None stated beyond the public-service description. **Read cpsc.gov's site policies before build** (the API information page refused the fetch). |
| Ticker mapping | **Company fields only, never the title.** "Delta" in a title matched EcoFlow "Delta Max", Delta Cycle and Delta Enterprise; only one of the five was Masco's. Per ticker, list legal entities: SWK = "Stanley Black", "Black & Decker", "DEWALT Industrial Tool"; MAS = "Masco", "Delta Faucet", "Behr" (Behr **not verified**); BBY = "Best Buy Purchasing" (own-brand importer). **Retailer-only matches** (Best Buy sold someone else's recalled product) go to the log and are not shown. |
| Latency | Same day as the CPSC announcement |
| Would have helped | BBY, SWK, MAS |
| Real records | BBY: 2026-07-09, Insignia gas ranges (fire hazard), importer Best Buy Purchasing LLC, about 3,820 units. 11 records list Best Buy as a retailer since 2025-06-01 (query `Retailer=Best Buy&RecallDateStart=2025-06-01`). SWK: 2025-07-03 DEWALT grinder flap discs (importer DEWALT Industrial Tool Co.), and 2023-04-20 sledgehammers (2.2 million units). MAS: 2025-05-08 Delta gas ball valves (manufacturer Masco Canada, importer Delta Faucet Co.). |

### 3.6 EDGAR full-text search (mentions in other companies' filings)

| Field | Detail |
|---|---|
| What | Finds a company's name inside filings by **other** registrants: customer and supplier 8-Ks, merger documents, partners' press releases |
| API | `https://efts.sec.gov/LATEST/search-index?q="<name>"&dateRange=custom&startdt=YYYY-MM-DD&enddt=YYYY-MM-DD&forms=8-K,10-Q,10-K` (+ `ciks=` to restrict to one filer). The response has `hits.hits[]._source` with `display_names`, `form`, `file_date`, `adsh`, and aggregations `entity_filter`, `sic_filter`, `form_filter`. |
| Auth / limits / terms | Same SEC fair-access rules (declared UA, ≤10 req/s). **The endpoint is undocumented**: the SEC's access page names only the human "Full Text Search". Treat it as best-effort, and stop at the first refusal. |
| Ticker mapping | Exact quoted legal or short name, then drop hits where the filer CIK is the company's own, and drop forms NPORT-P, 13F-HR, 4, SC 13G, 497K and similar fund and holder forms. Keep 8-K, 10-Q and 10-K from operating companies. |
| Latency | Filing day, plus indexing lag (**not measured**) |
| Would have helped | Counterparty events, e.g. a partner announcing a deal with DXCM. A plain "Dexcom" search, Nov 1 to Dec 17, returned 3,198 hits, dominated by fund holdings. The first operating-company 8-K was Guardant Health's 2026-11-03 8-K and EX-99.1 mentioning Dexcom (context **not verified**). EXPD 8-K search over Nov 15 to Dec 17 returned only EXPD's own 2026-11-18 8-K. |

### 3.7 Catastrophe context for insurers: OpenFEMA, USGS, NHC

| Field | Detail |
|---|---|
| What | Federal disaster declarations (OpenFEMA), global earthquakes with USGS PAGER alert level, and active Atlantic/Pacific storms (NHC JSON) |
| API | OpenFEMA `https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries?$filter=declarationDate ge '2026-11-01'&$orderby=declarationDate desc&$top=10`. USGS `https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_week.geojson`. NHC status JSON (field reference: https://www.nhc.noaa.gov/productexamples/NHC_Tropical_Cyclone_Status_JSON_File_Reference.pdf; file name **not verified**; archive at https://www.nhc.noaa.gov/archive/activeJson/) |
| Auth / limits | OpenFEMA: "free of charge and does not currently have user registration requirements", 1,000 records per call (max 10,000) (https://fema.gov/about/openfema/developer-resources). USGS: no key. |
| Terms | OpenFEMA requires a citation (its terms page refused the fetch; **not verified**). USGS and NOAA are public domain. |
| Ticker mapping | **Sector, not company.** The line shows only for tickers with SubIndustry in the reinsurance or P&C insurance group from `sp500_tickers.json` (ACGL, EG, ALL). Losses by company are not public until the company reports them. |
| Latency | Declarations follow the event by weeks (incident 2026-07-16, declared 2026-12-01). Quakes arrive in minutes; storms in hours. |
| Note | NOAA's billion-dollar disaster database was retired with no updates after 2024 (https://www.nesdis.noaa.gov/about/documents-reports/notice-of-changes/2025-notice-of-changes/billion-dollar-weather-and-climate-disasters). |
| Real records | FEMA DR-4967 NJ coastal storm, declared 2026-12-02. DR-4966 CO flooding, 2026-12-01. DR-4964 NM flooding associated with Hurricane Polo, 2026-12-01. DR-4961 and DR-4962 WA wildfires, 2026-12-01. USGS: 114 M4.5+ quakes in the week to Dec 16; one yellow PAGER alert, M5.4 near Dingxi, China, 2026-12-13. |

### 3.8 SEC litigation releases (RSS)

| Field | Detail |
|---|---|
| What | SEC civil actions. The releases cross-reference AAERs and administrative proceedings. |
| API | `https://www.sec.gov/enforcement-litigation/litigation-releases/rss` |
| Auth / limits / terms | SEC fair access, declared UA |
| Ticker mapping | Respondent names in the item title against the ticker's legal names (exact, case-insensitive, word-bounded) |
| Latency | Same day |
| Would have helped | No top-25 name in the latest 10 items (Dec 7–8, 2026; mostly individuals and small firms). Kept because one request a night covers all 25 names. |

### 3.9 DOJ press releases API

| Field | Detail |
|---|---|
| API | `https://www.justice.gov/api/v1/press_releases.json?pagesize=50&sort=date&direction=DESC` (+ `parameters[title]=`); page size max 50 (https://www.justice.gov/developer/api-documentation/api_v1) |
| Auth / limits | No key; ">4 requests per second ... can be blocked" |
| Ticker mapping | Legal-name match in title, then body. Expect noise: the newest 10 on Dec 15 were all individual prosecutions. Total count 277,717. |
| Verdict | v1.1. Low hit rate; most corporate resolutions also reach 8-Ks. |

### 3.10 Others checked (not recommended for v1)

| Feed | What I found | Source |
|---|---|---|
| CourtListener / RECAP | Free API still available with an account token. The default free rate was lowered in 2026 (new number not stated). The unauthenticated search fetch failed. | https://free.law/2026/05/07/api-included-in-memberships/ ; https://wiki.free.law/c/courtlistener/help/api/rest/v4/search |
| FDA warning letters | Data Dashboard compliance-actions API needs credentials through FDA's unified logon. Datasets update weekly, final actions only. data.gov lists a weekly XML (ODbL) with no direct URL shown. | https://datadashboard.fda.gov/ora/cd/complianceactions.htm ; https://catalog.data.gov/dataset/warning-letters |
| regulations.gov v4 | api.data.gov key required (DEMO_KEY only for exploring); `filter[searchTerm]`, `filter[postedDate]` | https://open.gsa.gov/api/regulationsgov/ |
| FCC ECFS | Free key required | https://www.fcc.gov/reports-research/developers |
| EIA API v2 | Free key. JSON max 5,000 rows; keep under about 5 req/s burst. The refinery-outage report page shows a 2018 edition, regional only (no company or refinery detail). | https://www.eia.gov/opendata/documentation.php ; https://www.eia.gov/opendata/faqs.php ; https://www.eia.gov/petroleum/refinery/outage/ |
| MO PSC EFIS | HTML only, no RSS/JSON/export. Example: Evergy Missouri West FAC case ER-2026-0375, Commission order 2026-08-19. | https://www.efis.psc.mo.gov/Case/Display/106839 |
| NY DPS DMM | HTML only. ConEd electric case 25-E-0072 page lists 977 documents; no feed. A Jan 22, 2026 DPS news item titled "PSC dramatically reduces Con Edison's rate request nearly 90 percent" was seen as a search-result title only (**not opened**). | https://documents.dps.ny.gov/public/MatterManagement/CaseMaster.aspx?MatterSeq=75507 |
| FERC eLibrary | No API or RSS described in the FAQ (eSubscription is email after login). FERC filings do reach the Federal Register as notices (3.3). | https://www.ferc.gov/elibrary-frequently-asked-questions-faqs |
| EPA ECHO | REST services (incl. Enforcement Case) with no key mentioned; refresh frequency not stated; parent-company search not confirmed | https://echo.epa.gov/tools/web-services |
| DOL OSHA/WHD | Bulk downloads; API and frequency not stated | https://enforcedata.dol.gov/views/data_catalogs.php |
| NRC | Power reactor status is HTML, daily. Event notifications as a monthly pipe-delimited TXT. Wolf Creek 1 at 100% on Dec 17. | https://www.nrc.gov/reading-rm/doc-collections/event-status/index.html ; https://catalog.data.gov/dataset/event-reports-for-operating-reactors |
| USITC EDIS | `https://edis.usitc.gov/data`, XML. Anonymous access gives metadata only; `firmOrg` filter; no date filter | https://www.usitc.gov/docket_services/documents/EDIS3WebServiceGuide.pdf |
| FINRA short interest | Twice monthly, published 7 business days after settlement. The Public API credential is "Limited", and short interest is not shown as public. Not an event. | https://www.finra.org/finra-data/browse-catalog/equity-short-interest ; https://developer.finra.org/fees |
| WARN notices | State dashboards (NY: Tableau, PDFs); no federal API | https://dol.ny.gov/warn-dashboard |
| GDELT | Free for any use; "must include a citation to the GDELT Project and a link". Already in BUILD-SPEC.md 10.2. The test fetch errored. | https://www.gdeltproject.org/about.html |
| USPTO PTAB | Moved to the Open Data Portal; key terms **not verified** (page redirected to a shell) | https://developer.uspto.gov/api-catalog/ptab-api-v3-data-odp |
| NHTSA, company IR RSS | **Not verified.** NHTSA was blocked here, and no top-25 name is an automaker. IR RSS would need one URL per company and duplicates wires and 8-Ks. | — |

---

## 4. Ticker mapping

One tracked file, `second_opinion/event_entities.yaml`, written by hand and reviewed when the top 25 changes. No model writes it. A new name that enters the top 25 without an entry gets the line "Official records: not set up for this company yet." until the owner's Claude Code session adds one. The entry is a 2-minute job with the fields below. Each entry:

```yaml
DXCM:
  cik: 1093557                   # from insider_activity.ticker_map; checked by test
  names: ["DexCom", "Dexcom, Inc."]           # FR term, EFTS, SEC/DOJ title match
  fda_firms: ["Dexcom, Inc."]                 # openFDA recalling_firm / applicant
  cpsc_entities: []                           # Manufacturer/Importer/Distributor
  coverage_terms: ["glucose monitor", "continuous glucose"]   # CMS MCD title/note
  fr:                                         # Federal Register
    - {agencies: [centers-for-medicare-medicaid-services, food-and-drug-administration],
       terms: ["continuous glucose"], types: [RULE, PRORULE]}
  sector_lines: []                            # e.g. [catastrophe] for ACGL/EG/ALL
BBY:
  cik: 764478                    # value to be checked in code
  names: ["Best Buy"]
  cpsc_entities: ["Best Buy Purchasing"]      # own-brand importer; retailer-only hits are logged, not shown
```

Rules:
- **Exact, word-bounded, case-insensitive matches only.** No fuzzy matching, and no model matching. The Dec 16 list has common-word tickers and names (APA, ALL, CF, ED, ES, HST, MAS, SWK). The same caution as 10.2 applies: names, never bare tickers, and the legal name for short ones.
- **Every source field has a fixed role.** Company fields (CPSC Importer, openFDA recalling_firm, SEC respondent) can make a company event. Topic terms (CMS, FR) make a "rule or coverage" event, and the line says so ("names no company").
- Tests check each entry: the CIK matches `ticker_map`, every list is present, and no term is shorter than 4 characters.

---

## 5. Design: the `events` module

### 5.1 Where it sits

`second_opinion/events/` with one adapter per feed (`cms_coverage.py`, `fedreg.py`, `openfda.py`, `cpsc.py`, `sec_8k_scan.py`, `sec_litigation.py`; later `efts_mentions.py`, `catastrophe.py`). It runs in stage A of the evening job (BUILD-SPEC.md 6.3), after the SEC refresh. It makes **no model calls**, so it does not touch the 150-call budget. The request budget is about 40–70 a night: CMS 2, FR about 30, openFDA 2–4, CPSC about 6, SEC RSS 1, and the 8-K scan reuses cached filings. Each host is serial with its own pace: FR 1/s, openFDA 1/s, CPSC 1/s, SEC ≤8/s shared with the existing client. There is a 120-second total budget. On any error, retry once after 30 s, then mark that source `not_checked` for the night.

### 5.2 Record shape (append-only log)

`data/second_opinion/events/events.jsonl` (untracked, like the rest of `data/second_opinion/`):

```json
{"event_key": "cms_lcd:DL33822:v13", "source": "cms_coverage", "kind": "coverage_proposal",
 "tickers": ["DXCM"], "match": {"field": "title", "term": "glucose monitor", "type": "topic"},
 "source_id": "DL33822", "title": "Glucose Monitors", "agency_dates": {"updated_on": "2026-11-24",
 "comment_end": "2027-01-16"}, "first_seen_utc": "2026-12-03T22:15:00Z",
 "url": "https://www.cms.gov/medicare-coverage-database/view/lcd.aspx?lcdid=40282&ver=13",
 "raw_sha256": "…", "in_filings": "no|yes|not_checked"}
```

### 5.3 Dating

- **`first_seen_utc` is the event's date of record** for display order, the "since the last read" test and any evaluation. It is written once, never moved, and is point-in-time by construction. This matters because CMS `updated_on` (11/24) was earlier than the public posting (12/3), and openFDA posts recalls weeks after initiation.
- Agency dates are kept as labels (`recall initiated`, `posted`, `comments close`) and shown only with their label.
- Backfill: the first run loads 12 months of each feed with `first_seen_utc = null` and `backfill: true`. Backfilled events are shown as "before tracking began" and are excluded from any point-in-time use.

### 5.4 De-duplication

- **Within a source**, by a stable key: openFDA `res_event_number` (one event across many product rows; recall and enforcement rows merge on it); CPSC `RecallNumber`; FR `document_number` (public-inspection and published versions merge on it); CMS `document_display_id` + version (a new version is a new event only when the note or status changes); FEMA `disasterNumber`; SEC release number; 8-K accession.
- **Across sources**, conservatively: an 8-K-scan event and an agency event for the same ticker within 10 days, sharing an id string (recall number, LCD id, FR doc number) or the same keyword class, are shown as one line with both links. Without a shared id they stay separate. A false merge hides an event, which is worse than a duplicate line.
- `in_filings`: code searches the cached text of the ticker's 10-Q/10-K/8-Ks filed **after** `first_seen_utc` for the source id or title. Found gives `yes`; no later filing yet gives `no`; text not cached gives `not_checked`. No model decides this.

### 5.5 What the page shows (never scored)

Each card gets one block, **"Official records"**, below News, at most 3 lines, newest first, from the last 90 days. All copy is code-written from fixed templates. Source free text (recall reasons, FR abstracts) is **never shown**, because it can carry words such as "resold" or "sale" and is not ours to summarise. Only a short title is shown, after the word check; a hit drops the title and keeps the template. Templates:

- `Medicare coverage proposal posted, {first_seen}: "{title}" ({id}); comments close {comment_end}. Names no company; listed here for its product category. Not in the filings read; not weighed.`
- `FDA device recall posted, {posted} (Class {c}, {n} product records). Not in the filings read; not weighed.`
- `Federal Register {rule|proposed rule}, {date}, {agency}: "{title}".` (+ in-filings phrase)
- `Consumer product recall, {date}: {company field} listed as {importer|manufacturer}.`
- `Current report (8-K Item {7.01|8.01}), {date}, mentions: {keyword class}.`
- Insurers only: `Federal disaster declarations, last 30 days: {n} ({types}).`

Each line links to its official URL. The page credits each source used, the way 10.2 credits GDELT. The coverage line gains `{k} not checked for official records` when a source failed. Every line runs through `words.find_banned` (10.2 practice); a hit in fixed copy is a bug and raises in tests.

There is no colour, no icon for good or bad, no count, no total and no ordering effect. Events are never in a pack, never a reread trigger and never reach the composite. They follow the same rule as news in 10.2, which keeps the post-cutoff test's "filings_only" mode clean. If the owner later wants events to inform the debate, that would be a v2 "top25"-mode source with its own evaluation. It is not proposed here.

Payload: `so[t].events = [{"text", "url", "source", "first_seen"}]` in `dashboard_second_opinion.js` only. The main payloads stay byte-identical (an existing test extends to cover it).

### 5.6 Tests (no network, no clock)

| Test | Checks |
|---|---|
| `test_events_cms_dexcom_replay` | Fixture = the proposed-LCD report as of Dec 3 (with DL33822). With `as_of=2026-12-03`, DXCM's card shows the coverage line with "comments close Jan 16, 2027". A fixture without the row shows nothing. |
| `test_events_cms_uses_reports_only` | No adapter calls `/v1/data/lcd` or `/v1/metadata/license-agreement`; asserted on the fake HTTP client's URL log |
| `test_events_openfda_groups_res_event` | Three product rows with res_event 98639 give one event; the recall and enforcement rows merge |
| `test_events_cpsc_company_fields_only` | The "Delta" fixture gives Masco only for the Delta Faucet/Masco Canada record; EcoFlow "Delta Max" and Delta Cycle give nothing. A BBY retailer-only record is logged, not shown; the Insignia importer record is shown. |
| `test_events_cpsc_param_guard` | A misspelled parameter raises before any request (the API would return all records) |
| `test_events_fr_filters` | Type and agency filters applied; an FTC premerger notice naming Expedia is dropped (NOTICE type not allow-listed) |
| `test_events_8k_scan` | The DXCM 2025 8-K fixture ("received a warning letter") fires; a negated phrase ("no warning letter") does not |
| `test_events_dating` | `first_seen_utc` is set once and never moves on re-fetch; backfill rows are labelled and excluded from point-in-time use |
| `test_events_dedupe_cross_source` | 8-K and FDA rows sharing a recall number merge; rows without a shared id do not |
| `test_events_words` | Every template, filled with fixture titles containing "Sale"/"resold", passes the word check (titles dropped, template kept) |
| `test_events_failure_paths` | 500, timeout, non-JSON 200 and an empty body each give `not_checked` and the coverage line; nothing raises out of stage A |
| `test_event_entities_yaml` | Each top-25 ticker has an entry or the "not set up" line; the CIK matches `ticker_map`; no term under 4 characters |
| `test_events_display_only` | Main payloads are byte-identical with events on and off; no event field reaches pack text, selection reasons, Q or places |

Live check (one milestone step, the owner's PC): run each adapter once for the 25 names. Save raw responses as fixtures. Report requests made, hits per source, and every shown line for the owner to read before `PUBLISH_VIEW`.

### 5.7 Logging

Per night: requests, refusals and bytes per host; events new, merged and shown; and sources `not_checked`. These go into the run JSON next to `"news"` (BUILD-SPEC.md 6.4).

---

## 6. Queries actually run (Dec 17, 2026, through the fetch tool)

- https://api.coverage.cms.gov/v1/reports/local-coverage-proposed-lcds
- https://api.fda.gov/device/recall.json?search=recalling_firm:dexcom&sort=event_date_posted:desc&limit=5
- https://api.fda.gov/device/enforcement.json?search=recalling_firm:dexcom&sort=report_date:desc&limit=5
- https://api.fda.gov/device/recall.json?search=product_code:FOZ&limit=1
- https://www.federalregister.gov/api/v1/documents.json?conditions[term]=%22continuous+glucose%22&order=newest&per_page=5
- https://www.federalregister.gov/api/v1/documents.json?conditions[term]=%22Expedia%22&order=newest&per_page=5
- https://www.federalregister.gov/api/v1/documents.json?conditions[agencies][]=federal-energy-regulatory-commission&conditions[term]=%22Evergy%22&order=newest&per_page=5
- https://www.federalregister.gov/api/v1/documents.json?conditions[agencies][]=industry-and-security-bureau&conditions[type][]=RULE&order=newest&per_page=5
- https://www.saferproducts.gov/RestWebServices/Recall?format=json&Retailer=Best%20Buy&RecallDateStart=2025-06-01
- https://www.saferproducts.gov/RestWebServices/Recall?format=json&Manufacturer=Stanley&RecallDateStart=2024-01-01
- https://www.saferproducts.gov/RestWebServices/Recall?format=json&RecallTitle=DeWALT&RecallDateStart=2023-01-01
- https://www.saferproducts.gov/RestWebServices/Recall?format=json&RecallTitle=Delta&RecallDateStart=2023-01-01
- https://efts.sec.gov/LATEST/search-index?q=%22Dexcom%22&dateRange=custom&startdt=2026-11-01&enddt=2026-12-17
- https://efts.sec.gov/LATEST/search-index?q=%22Expeditors%22&dateRange=custom&startdt=2026-11-15&enddt=2026-12-17&forms=8-K
- https://efts.sec.gov/LATEST/search-index?q=%22glucose%22&dateRange=custom&startdt=2026-11-25&enddt=2026-12-17&forms=8-K&ciks=0001093557
- https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries?$filter=declarationDate%20ge%20'2026-11-01'&$orderby=declarationDate%20desc&$top=10
- https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_week.geojson
- https://www.sec.gov/enforcement-litigation/litigation-releases/rss
- https://www.justice.gov/api/v1/press_releases.json?pagesize=10&sort=date&direction=DESC

Failed or refused: the CourtListener v4 search (unauthenticated), the GDELT DOC query, the FR single-document JSON for 2026-22750, and the cpsc.gov API information page and fema.gov terms page.
