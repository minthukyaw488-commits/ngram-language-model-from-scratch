# Stage 11.1 publication copy privacy audit

**Status: PASS for the audited publication copy.** The scope is the proposed repository ZIP and its separate five-page public-facing PDF. The local research copies were examined to identify items that should stay local. Locations below are relative to the corresponding research or publication root. Findings contain categories and counts.

## Local research findings

Counts are per file. The two email columns are nested classifiers. The broader match allows more punctuation around the address-shaped token. The stricter column is a subset of the broader one. Phone-like counts use a formatted-number check. These are format matches.

| Local research file | Email-like, broad | Email-shaped, strict | Phone-like | Publication treatment |
| --- | ---: | ---: | ---: | --- |
| `vocab.json` | 9 | 7 | 3 | Omitted. The documented local rebuild reproduces the exact SHA-256. |
| `vocab_candidates/min_freq_1/vocab.json` | 63 | 58 | 70 | Omitted. |
| `vocab_candidates/min_freq_2/vocab.json` | 16 | 14 | 18 | Omitted. |
| `unigram_model.json` | 9 | 7 | 3 | Omitted. The model embeds the canonical token list. |
| `bigram_model.json` | 9 | 7 | 3 | Omitted. The model embeds the canonical token list. |
| `trigram_model.json` | 9 | 7 | 3 | Omitted. The model embeds the canonical token list. |

The three model files repeat the canonical token list. The six files yielded zero matches for the credential and machine-path patterns used on their token text.

| Other local location | Category and count | Publication treatment |
| --- | --- | --- |
| `results/error_examples.csv` | 10 distinct full source sentences, 10 distinct original record identifiers, and 2 name-like reference targets selected for withholding | Replaced for publication by `results/error_cases_public.csv`. All ten cases and 30 case-by-model numeric rows remain represented. |
| `reports/error_analysis.md` | 2 reference names selected for withholding and 1 matched machine-specific path | The publication report uses screened contexts, case labels, aggregate counts, and relative links. |

The frozen source, vocabulary, trained artifacts, and archived experiment results remain in the original local research tree. The local raw corpus contains the original source material and is outside the publication package.

## Publication copy findings

| Location | Result |
| --- | --- |
| Project source, Markdown, configuration, archived CSV/JSON, and case examples | 0 flagged email, phone, credential, machine-path, retained screened name, original record ID, or full source sentence matches. Public attribution names are retained as citations. |
| `assets/demo_desktop.png`, `assets/demo_mobile.png`, and 9 chart PNGs in `results/figures/` | OCR and image metadata checks flagged 0 matches. Visual inspection of both screenshots confirmed that the visible input is the original demonstration prompt and that the images show the application. |
| Companion academic PDF, pp. 1–5 | Text, rendered-page OCR, visible references, link destinations, and document metadata were reviewed. The scan flagged 0 matches. The PDF has 0 embedded attachments. |
| ZIP file inventory and Git history | 0 raw dataset files, vocabulary or model JSONs, raw error exports, virtual environments, caches, credential files, symlinks, or Git administrative paths. No Git history was present in the checked publication or local research trees. |

Pattern matching and OCR can miss unconventional or context-dependent identifiers. Exact comparisons against the two withheld reference names, source identifiers, and full source sentences supplemented the pattern check. The case details above describe the explicit redactions.

Vocabulary regeneration is a proposed submission method pending professor approval. The assignment’s GitHub vocabulary-artifact requirement remains **PENDING**. [Submission checklist](submission_checklist.md) · [Reproduction record](reproducibility.md)

## Stage 11.2 vocabulary release decision

The follow-up traced email-like and phone-like tokens to integer-ID `FORM` rows in the checksum-verified official training split. The source context shows historical contact use. It includes one name-form employer email address from the email subset and addresses retained in newsgroup message context. Three number tokens appear in rows labeled as fax contacts in one source document. Present-day ownership and reachability remain unverified. The original vocabulary and trained artifacts retain these values locally.

Upstream CC BY-SA 4.0 applies to the annotations and database rights. The UD release distinguishes the underlying source texts, which have mixed copyright status. The license addresses rights the licensor can grant and treats privacy rights separately. This review found insufficient clearance to publish the intact token list, and the contact details make it unsuitable for this public ZIP. [UD English EWT v2.15 license notice](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.15/README.md#licensecopyright) · [Original English Web Treebank source](https://catalog.ldc.upenn.edu/LDC2012T13) · [CC BY-SA 4.0 legal code](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en)

**Decision:** Keep the original file outside the public archive. The vocabulary and its IDs were preserved byte for byte. Professor approval for substituting local regeneration remains pending. [Assignment checklist](submission_checklist.md) · [Exact rebuild and SHA-256](reproducibility.md)

## Stage 11.3 final release verification

The student approved keeping the original vocabulary and generated models local. The canonical vocabulary and all three model JSONs still match their original SHA-256 fingerprints. The archive and initial audit commit tree contain neither those files nor raw data, raw diagnostics, credential files, or environments. The Git audit used a fresh repository initialized from the publication files. Its one local audit commit was inspected, and the release ZIP carries the publication files without Git history. The existing research directory was outside that Git history.

The final scan checked the publication text and image assets for email and phone patterns, credential patterns, machine-specific paths, and previously withheld source values. It reported zero flagged matches. The ignore rules were verified against the locally rebuilt artifacts and representative nested output paths. Use a fresh extraction for the GitHub initial commit. [Publication commands](reproducibility.md#initial-github-publication-record)

Professor acceptance of the rebuild as a substitute for the repository vocabulary artifact remains pending. [Submission checklist](submission_checklist.md)
