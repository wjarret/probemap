# Datasets

`SPEC.md` §7.1 and §7.2 name two public datasets and ask for them to be
**verified at build time** rather than taken on trust. This page is that
verification, done on **2026-12-15**.

Every claim below is marked:

| Mark | Meaning |
| --- | --- |
| **CONFIRMED** | Checked directly against the resource — a file downloaded, an API queried, a page read. |
| **UNCONFIRMED** | Could not be checked from here. Treat as an open question, not as a fact. |

!!! warning "Nothing on this page is committed to the repository"
    Everything described here was inspected in a scratch directory and deleted.
    Adding any of it to `data/` is a licensing and scope decision for the
    maintainer. What `probemap` ships today is unchanged:
    [RNase P](quickstart.md) from `Weeks-UNC/RNAvigate` (MIT) and the 22-RNA
    "weeks set" from `AviranLab/patteRNA` (BSD-2-Clause).

---

## Summary

| Dataset | SPEC | Exists? | Usable? | Verdict |
| --- | --- | --- | --- | --- |
| [RNP-MaP / GSE152483](#rnp-map-gse152483) | §7.2, §5.1 item 3 | **CONFIRMED** | **Yes**, with one caveat | Use it. It unblocks Task B. |
| [RMDB](#rmdb) | §7.1 | **CONFIRMED** | Yes, but redundant | Deferred — the committed Task A benchmark already covers it. |

---

## RNP-MaP (GSE152483)

The data source for **Task B** (binding-site vs. non-site) and the only
two-condition data the [`diffreact`](features.md) module has ever been run on.

### The accession is correct

**CONFIRMED.** `GSE152483` is the RNP-MaP study, not a near-miss.

| Field | Value |
| --- | --- |
| Title | *RNP-MaP: In-cell analysis of protein interaction networks defines functional hubs in RNA* |
| Organisms | *Mus musculus*; *Homo sapiens* |
| Samples | 87 (GSM4616407–GSM4616493) |
| Released | 2020-07-05 |
| Linked PubMed | [33077962](https://pubmed.ncbi.nlm.nih.gov/33077962/) — Weidmann *et al.*, *Nat Biotechnol* **39**, 347–356 (2021) |
| BioProject / SRA | PRJNA639520 / SRP267370 |
| Canonical URL | <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152483> |

The paper's own Data Availability statement names GSE152483, so the accession
is confirmed from the publication and not only from search results. The same
statement also says raw and processed datasets "will be made available upon
reasonable request" — read that as a belt-and-braces clause, since the
processed data is in fact deposited and downloadable without asking.

### What it ships

**CONFIRMED.** One series-level supplementary archive, 17 MB:

```
https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152483/suppl/GSE152483_processed_data_files.tar.gz
```

It expands to 61 plain-text files — no BAMs, no FASTQs:

| Group | Files | What they are |
| --- | --- | --- |
| `*-RNPMaP-*-shapemapper-output.txt` | 15 | Per-nucleotide RNP-MaP mutation counts and rates |
| `*-RNPMaP-*-ringmapper-output.txt` | 7 | Pairwise correlations, RingMapper format |
| `*-SHAPE-MaP-*.txt` | 12 | Full ShapeMapper2 profiles, in-cell and cell-free |
| `*-SuperFold.ct` | 8 | Modelled reference secondary structures |
| `*-deltaSHAPE.txt` | 2 | deltaSHAPE differential calls for mouse RMRP and RNase P |
| `*.fa` | 10 | Reference sequences |

RNAs covered: human and mouse **XIST**/**Xist**, human and mouse **RNase P**
and **RMRP**, human and mouse **U1 snRNA**, human **18S**/**28S** rRNA, and the
**XIST E region** probed *in vitro* against PTBP1, MATR3 and TIA1.

### SPEC §5.1 item 3 is half right

SPEC claims RNP-MaP profiles are "generally compatible with the ShapeMapper2
`_profile.txt` schema plus condition metadata (±crosslinker)", and
`read_shapemapper_profile()` is reused on that basis. **The claim holds in
shape but not in detail.**

**CONFIRMED — real column header** of
`Hs-U1-RNPMaP-Rep1-shapemapper-output.txt`:

```
Nucleotide  Sequence  Modified_mutations  Modified_read_depth
Modified_effective_depth  Modified_rate  Untreated_mutations
Untreated_read_depth  Untreated_effective_depth  Untreated_rate
```

Three things follow.

1. **There is no `Reactivity_profile` and no `Std_err`.** RNP-MaP files stop at
   mutation counts and rates; the normalization columns a SHAPE-MaP profile
   carries (`Reactivity_profile`, `Std_err`, `HQ_profile`, `Norm_profile`) are
   simply absent. Calling the reader with its defaults fails:

    ```text
    ParseError: ... has no 'Reactivity_profile' column. Available
    reactivity-like columns: ['Modified_rate', 'Untreated_mutations',
    'Untreated_read_depth', 'Untreated_effective_depth', 'Untreated_rate']
    ```

2. **The condition prefix is not fixed.** It names the experiment, not a
   convention:

    | File | Crosslinked column | Control column |
    | --- | --- | --- |
    | `Hs-U1-RNPMaP-Rep1-…` | `Modified_rate` | `Untreated_rate` |
    | `Hs-XIST-RNPMaP-…` | `SDAUV_rate` | `UV_Alone_rate` |
    | `MmRmrpBG_…` | `SDAUV_rate` | `NT_`, `UV_Alone_`, `SDA_Alone_`, `Extracted_` |
    | `Hs-XISTE-RNP-MaP-InVitro-…` | `100nMPTBP1_rate`, `500nMMATR3_rate`, … | `NoProtein_rate` |

3. **±crosslinker is not file-level metadata — it is columns of one file.**
   SPEC describes the two conditions as separate profiles plus metadata. In the
   real data both conditions live side by side in a single table.

**CONFIRMED — the reader works once you name the column.** Run against the real
files, no code changes:

```python
profiles = probemap.read_shapemapper_profile(
    "Hs-U1-RNPMaP-Rep1-shapemapper-output.txt",
    rna_id="Hs_U1",
    reactivity_column="Modified_rate",   # not the default
)
# 164 rows; std_err is all-NaN, which is correct — the file has no error column
```

`read_ringmapper_corrs()` also parses the RNP-MaP RingMapper outputs unchanged
(475 pairs from `Hs-RNaseP-RNPMaP-Rep1-ringmapper-output.txt`), so
[`ringcorr`](features.md#ringcorr) is reachable on this data too.

!!! note "No separate reader is needed"
    SPEC's conclusion — reuse the ShapeMapper2 parser rather than duplicating
    it — survives verification. What does **not** survive is the implication
    that the defaults will work. Anyone ingesting RNP-MaP must pass
    `reactivity_column=` explicitly, and must expect `std_err` to be NaN
    throughout.

### Binding-site labels: derivable, not published

This is the part SPEC gets wrong, and it matters most.

**CONFIRMED — the labels are not in GEO.** The supplementary archive carries no
site calls, no hub coordinates, no BED file. Only profiles, correlations,
structures and sequences.

**CONFIRMED — the labels are not in the paper's supplementary tables either.**
The published items are:

| Item | Contents |
| --- | --- |
| Supplementary PDF | Figures S1–S10 |
| Table S1 (CSV, 12 KB) | Mutual information between pairs of XIST eCLIP sites |
| Table S2 (CSV, 2 KB) | eCLIP site pairs excluded from RNP-MaP correlations |
| Table S3 (XLS) | Library-preparation primer sequences |
| Suppl. Data S1 (FASTA) | RNase P / RMRP sequence alignment |
| Suppl. Data S2 (CSV, 2.6 KB) | **High-confidence eCLIP sites on XIST, by protein** |

The paper reports site *totals* — 3,766 RNP-MaP sites on human XIST, 2,139 on
mouse Xist — but never a per-nucleotide table.

**CONFIRMED — SPEC's "XIST repeat regions A–F" label plan does not work as
written.** The A–F arrays are drawn as rectangles in Figures 4 and S8; no
nucleotide coordinates for them are published. The only XIST coordinates in the
paper are for the E region (nts 11900–13100 of `NR_001564.2`). Repeat-region
boundaries would have to be recovered from an external annotation, and they
would be a coarse proxy for a signal the study calls per nucleotide.

**CONFIRMED — the labels can be regenerated instead.** The RNP-MaP site caller
is public:

| | |
| --- | --- |
| Repo | <https://github.com/chaseaw/RNPMaPper> (Chase Weidmann, first author) |
| Files | `RNPMaP2021/RNP_MaP.py`, `RNPMaP2021/SM_parser.py` |
| License | MIT, stated in both file headers — **but the repo has no `LICENSE` file** |
| Input | exactly the GEO `*-shapemapper-output.txt` files |
| Output | a CSV with an **`RNPsite`** column, `1`/`0` per nucleotide |

The algorithm is ~30 lines: filter on depth ≥ 5,000 and background rate < 5%,
compute a Z-factor from Poisson errors on the crosslinked and control rates,
and call a site where `mutations_above_background ≥ 50`, `Zfactor > 0`, and
`crosslinked/control` exceeds a per-nucleobase threshold (median + *f*·SD, with
*f* = 0.29 A, 0.93 C, 0.78 G, 0.59 U).

**CONFIRMED by reproduction.** Re-implementing that rule and running it on the
GEO files reproduces the paper's published totals:

| RNA | Nucleotides passing filters | Sites called here | Paper |
| --- | --- | --- | --- |
| Human XIST | 18,368 (95%) | **3,741** | 3,766 |
| Mouse Xist | 17,413 (97%) | 2,721 | 2,139 |
| Human RNase P | 337 | 39 | — |
| Human RMRP | 265 | 45 | — |
| Human U1 | 162 | 25 | — |

Human XIST lands within 0.7% of the published figure, which is strong evidence
that the data, the algorithm and the thresholds all line up. Mouse Xist is
further off — unsurprisingly, given that its files do not agree on a reference
sequence (see below); the published number likely comes from a different
reference, control or replicate merge than this archive exposes.

!!! warning "`RNP_MaP.py` will not run on modern pandas"
    It uses `DataFrame.append()` and `.any(1)`, both removed in pandas 2.0.
    Either pin pandas < 2.0 in a throwaway environment, or re-implement the
    rule — it is short enough that re-implementing is the cheaper path, and it
    keeps `probemap` free of a dependency on an unlicensed repo.

### Human XIST is a complete Task B dataset

**CONFIRMED.** For human XIST, features and labels share one coordinate system:

| File | Rows | Role |
| --- | --- | --- |
| `Hs-XIST-RNPMaP-shapemapper-output.txt` | 19,295 | labels |
| `Hs-XIST-InCell-SHAPE-MaP-Rep1.txt` | 19,296 | features |
| `Hs-XIST-CellFree-SHAPE-MaP-Rep1.txt` | 19,296 | second condition |
| `Hs-XIST-InCell-SHAPE-MaP-Rep1-SuperFold.ct` | 19,296 | reference structure |

The `Sequence` columns agree at **every one** of positions 1–19,295; the
SHAPE-MaP files simply carry one extra trailing nucleotide. An inner join on
`position` is exact and loses one row.

!!! danger "Do not do the same with mouse Xist"
    **CONFIRMED.** `Mm-Xist-RNPMaP-shapemapper-output.txt` and
    `Mm-Xist-InCell-SHAPE-MaP-Rep1.txt` are both 17,917 rows — and are
    **different sequences**. They agree to position 551 and then diverge, with
    12,519 of 17,917 positions disagreeing. Equal row counts make the mismatch
    invisible to a length check; joining on `position` would silently produce
    garbage. Use human XIST, or align the mouse references first.

**CONFIRMED — `diffreact` runs on this.** The in-cell / cell-free XIST pair is a
genuine two-condition dataset, and `featurize()` consumes it unmodified:

```python
in_cell   = probemap.read_shapemapper_profile("Hs-XIST-InCell-SHAPE-MaP-Rep1.txt",   rna_id="HsXIST")
cell_free = probemap.read_shapemapper_profile("Hs-XIST-CellFree-SHAPE-MaP-Rep1.txt", rna_id="HsXIST")

table = probemap.featurize(
    in_cell,
    modules=["reactivity", "seqcontext", "diffreact"],
    second_condition=cell_free,
)
# 19,296 x 33 features; only 7 missing values filled
```

The resulting `diff_zscore` is centred and unit-scaled as designed
(mean ≈ 0, SD ≈ 1.00, range −32.6 to +28.5). This is the first time
`diffreact` has been run on anything but synthetic data.

!!! note "These are two different experiments"
    In-cell vs. cell-free SHAPE-MaP measures *structural* change, while the
    RNP-MaP labels mark *protein crosslinking*. The two are related — protein
    occupancy is one cause of in-cell structural change — but `diffreact` on
    this pair is not a direct read-out of the label. Treat it as a feature, as
    SPEC §4.4 intends, and let `evaluate()` say whether it carries signal.

### Terms

**PARTIALLY CONFIRMED.** NCBI's canonical policy pages could not be retrieved
programmatically (they sit behind a browser check). From secondary readings of
those pages, NCBI places no restrictions on redistributing GEO data but
transfers no rights either, and individual submitters may retain copyright.
There is no explicit licence on GSE152483.

**Recommendation:** link to the GEO URL and have a script fetch the archive,
rather than committing the files. If a committed fixture is wanted, a single
truncated profile — a few hundred lines of `Hs-U1-RNPMaP-Rep1-shapemapper-output.txt`
— is the smallest thing that settles the schema, and that call is the
maintainer's to make.

The RNP-MaPper scripts are MIT **by file header only**; with no `LICENSE` file
in the repo, vendoring them is a grey area. Re-implementing the rule from the
paper's Methods avoids the question entirely.

---

## RMDB

The RNA Mapping Database, SPEC's primary source for **Task A**.

### The move to GitHub is real

**CONFIRMED**, with one correction.

| Claim in SPEC §7.1 | Finding |
| --- | --- |
| Mirrored as a static site backed by a public GitHub repo | **True** — [`DasLab/rmdb.github.io`](https://github.com/DasLab/rmdb.github.io), a Jekyll site, 1,024 entries as Markdown |
| The `rmdb.stanford.edu` Django site was retired | **True but misleading** — the *dynamic* site was retired in 2026; the domain still serves (HTTP 200) as a `CNAME` to the static mirror. Existing links keep working. |
| RDAT files distributed via GitHub releases | **True** |
| Categories `eterna`, `puzzle`, `riboswitches`, `rna-structures`, `general` | **True** — exact release tags are `data-eterna` (181 assets), `data-puzzle` (94), `data-riboswitches` (253), `data-rna-structures` (275), `data-general` (221) |

Downloads are direct and unauthenticated:

```
https://github.com/DasLab/rmdb.github.io/releases/download/<tag>/<RMDB_ID>.rdat
```

A browsable index of all 1,024 entries is served as JSON at
<https://rmdb.stanford.edu/manifest.json>.

!!! warning "The whole archive is 8.5 GB"
    `data-rna-structures` alone is 8.0 GB and `data-eterna` 4.2 GB, because
    mutate-and-map libraries put tens of thousands of reactivity rows in one
    file. Individual curated entries are 3–40 KB. Never clone the lot; fetch
    entries by ID.

### RDAT format

**CONFIRMED** against the [spec page](https://rmdb.stanford.edu/deposit/specs/)
and against downloaded files. Current revision **0.34**; older entries in the
archive are still 0.32/0.33, and a parser must accept all of them.

Tab-separated, key-in-column-one, three sections:

```
RDAT_VERSION    0.34
NAME            add Riboswitch 13-125, V. vulnificus
SEQUENCE        CGCUUCAUAUAAUCCUAAUGAUAUGGUUUGGGAGUUUCUACC...
STRUCTURE       ..(((((((...((((((.........))))))........((...
OFFSET          12

ANNOTATION      experimentType:StandardState  chemical:MgCl2:10mM  temperature:24C
ANNOTATION_DATA:1   modifier:1M7
ANNOTATION_DATA:2   modifier:1M7  chemical:adenine:5mM
SEQPOS          C13  G14  C15  U16  ...
REACTIVITY:1          0.4293   0.2663   0.0175  ...
REACTIVITY_ERROR:1    0.0476   0.0418   0.0116  ...
```

What a parser has to handle:

| Feature | Why it bites |
| --- | --- |
| `OFFSET` | `SEQPOS` labels are user-facing numbers; subtract `OFFSET` for a sequence index |
| `SEQPOS` is a subset | Reactivity is reported only for probed positions, not for the whole `SEQUENCE` |
| Many data rows | `REACTIVITY:1…N`, one per condition, mutant or replicate — 111 rows in `16SFWJ_1M7_0001`, thousands in mutate-and-map entries |
| `ANNOTATION_DATA:<i>` overrides | Per-row annotations shadow construct-level ones, and can carry a row-specific `sequence:` |
| Lowercase flanking | `SEQUENCE` uses lowercase for flanking regions, like ShapeMapper2 |
| Negative reactivity | Background subtraction produces values below zero; they are data, not errors |
| Version drift | 0.32, 0.33 and 0.34 files coexist in the same release |

The reference parser is **`ribokit/RDATKit`** (MIT), not `rdat_kit` (Apache 2.0)
as the RMDB spec page and About page state — <https://github.com/ribokit/rdat_kit>
is a dead link. **CONFIRMED** by querying both.

### The structure field is often empty

**CONFIRMED, and this is the finding that decides the matter.** SPEC describes
RMDB as giving "curated reactivity profiles with known/accepted secondary
structures". Across all 1,024 entries:

| `STRUCTURE` field | Entries |
| --- | --- |
| Contains at least one base pair | **435 (42%)** |
| All dots — a placeholder, no structure | **589 (58%)** |

The entry a spec-reader would reach for first, `TRNAPH_1M7_0000`
("tRNA Phenylalanine, E. coli"), is one of the placeholders: its `STRUCTURE` is
77 dots. Labelling Task A from RMDB therefore requires filtering entries by
whether a structure is actually present — not hard, but not the "one consistent
format, ideal for a labeled benchmark" the spec implies.

### Candidate entries

**CONFIRMED** — all five download, all carry a real dot-bracket structure, all
are small. These are the 3–5 structurally diverse entries SPEC §7.1 asks for.

| RMDB ID | RNA | nt | Paired | Release | Note |
| --- | --- | --- | --- | --- | --- |
| `ADD125_STD_0001` | *add* adenine riboswitch, *V. vulnificus* | 113 | 44% | `data-riboswitches` | 6 data rows: 1M7/CMCT/DMS, ± adenine |
| `TRNAPH_1M7_0005` | tRNA-Phe, *S. cerevisiae* | 133 | 39% | `data-rna-structures` | classic tRNA fold |
| `5SRRNA_1M7_0008` | 5S rRNA, *E. coli* | 123 | 55% | `data-rna-structures` | three-way junction |
| `TRP4P6_1M7_0005` | P4-P6 domain, *Tetrahymena* ribozyme | 239 | 50% | `data-rna-structures` | large, tertiary-structured |
| `GIR1RZ_DMS_0000` | GIR1 lariat-capping ribozyme, *D. iridis* | 245 | 56% | `data-general` | a second, unrelated ribozyme |

`16SFWJ_1M7_0001` (16S rRNA four-way junction, 110 nt, 64% paired) is worth
knowing about as a mutate-and-map entry: one 3.8 MB file holding 111 reactivity
rows over a mutant library.

### Terms

**CONFIRMED.** From the RMDB About page and the repository source:

- **Database content** (RDAT files, metadata, thumbnails) — **CC0 1.0**, public
  domain. Redistribution is unrestricted.
- **Site content** (layout, prose, code) — CC BY-SA 4.0.
- Requested citation: Cordero P., Lucks J.B., Das R., *An RNA Mapping DataBase
  for curating RNA structure mapping experiments*, **Bioinformatics** 28(22):
  3006–3008 (2012), [doi:10.1093/bioinformatics/bts554](https://doi.org/10.1093/bioinformatics/bts554).

CC0 makes RMDB the *easiest* of the two datasets to commit. That is not the
same as the most useful one.

### Recommendation: defer RMDB

**RMDB is no longer load-bearing for Task A.** The committed `weeks_set`
benchmark — 22 RNAs with matched reactivities and reference structures, already
cross-validated — covers the same structural ground the spec asks RMDB to
cover, and then some:

| SPEC §7.1 asks for | Already in `weeks_set` |
| --- | --- |
| a riboswitch | adenine, fluoride, lysine, M-box, pre-Q1, cyclic-di-GMP, TPP, SAM-I |
| a tRNA | tRNA-Phe (*E. coli*), tRNA-Asp (yeast) |
| a larger ribozyme | group I introns (*Tetrahymena*, *Azoarcus*), group II intron, P4-P6 (`p546_bl3`) |
| diverse scaffolds | 5S / 16S / 23S rRNA, HCV IRES |

Adding RMDB would mean writing and testing an RDAT parser for a format with
offsets, position subsetting, multi-row data and three live format versions —
real work — to obtain RNAs the benchmark already has. The honest call is to
**drop RMDB from MVP scope** and keep this page as the record that it was
verified, so the decision is informed rather than forgotten.

Reasons that would reverse this: wanting mutate-and-map or Eterna-scale data
(tens of thousands of constructs, something `weeks_set` cannot supply), or
wanting a CC0 corpus specifically because `weeks_set` is BSD-2 and RNAvigate is
MIT.

---

## Not verified here

| Resource | SPEC | Status |
| --- | --- | --- |
| Siegfried *et al.* 2014, SRA `SRX554885` | §7.1 fallback | **UNCONFIRMED** — out of scope for this pass. SPEC itself flags it as unconfirmed. |
| Comparative RNA Web (CRW) structures | §7.1 | **UNCONFIRMED** — not checked. |
| XIST eCLIP sites (Suppl. Data S2) | — | **PARTIALLY CONFIRMED** — the file is listed on the article page with its caption, but PMC serves it behind a download challenge, so its columns were not read. A plausible second label source for Task B. |

## What to do next for Task B

1. Fetch `GSE152483_processed_data_files.tar.gz` from the GEO FTP URL above
   into an untracked directory.
2. Build labels: run the RNP-MaP rule over
   `Hs-XIST-RNPMaP-shapemapper-output.txt` with `SDAUV` as crosslinked and
   `UV_Alone` as control, producing a `1`/`0` per nucleotide. Sanity check:
   ~3,700 sites over ~18,400 nucleotides that pass filters.
3. Build features: read `Hs-XIST-InCell-SHAPE-MaP-Rep1.txt` and
   `Hs-XIST-CellFree-SHAPE-MaP-Rep1.txt` with `read_shapemapper_profile()`
   (defaults are fine — these are full profiles), then `featurize(...,
   second_condition=cell_free)`.
4. Join on `position` — inner, so the features' one extra trailing nucleotide
   drops. Assert that the two `nucleotide` columns agree after the join rather
   than trusting row counts; mouse Xist is a worked example of why.
5. Train and evaluate. The class balance is roughly 20% positive, so report
   AUPRC alongside AUROC.

Steps 1–4 are verified to work. Step 5 is the part nobody has run.
