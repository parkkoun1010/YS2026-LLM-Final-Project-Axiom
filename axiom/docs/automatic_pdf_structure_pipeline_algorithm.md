# Automatic PDF Structure Pipeline

This section is the report-ready explanation for the final pivot: the system is not a fixed QA demo over three known files, but an automatic PDF onboarding pipeline that diagnoses each new PDF and chooses a structure strategy before retrieval.

## Figure: Algorithm

```mermaid
flowchart TD
    A["User attaches a PDF"] --> B["Text-layer probe"]
    B --> C{"Enough extractable text?"}
    C -- "Yes" --> D["Digital textbook path"]
    C -- "No" --> E["Scanned PDF path"]
    D --> F["Extract page text"]
    F --> G["Route by document features"]
    G --> H{"Dense numeric textbook?"}
    H -- "Yes" --> I["book_numeric chunks<br/>chapter, section, heading"]
    H -- "No" --> J["slide_heading chunks<br/>page heading, bullet structure"]
    E --> K["Selective OCR sample"]
    K --> L["OCR page chunks"]
    L --> M["IDF anchor induction<br/>page-distinctive terms"]
    I --> N["Unified chunk registry"]
    J --> N
    M --> N
    N --> O["TF-IDF retrieval plus metadata reranking"]
    O --> P["Claim and support verifier"]
    P --> Q{"Enough grounded support?"}
    Q -- "Yes" --> R["Answer with citations and evidence"]
    Q -- "No" --> S["Refuse with no citation"]
```

## Algorithm

1. Receive a PDF from the web UI.
2. Probe whether page text is extractable with normal PDF parsing.
3. If the text layer is usable, extract all pages and classify the document with lightweight layout features.
4. If the document looks like a dense textbook, build `book_numeric` chunks using numeric section and heading structure.
5. If the document looks like slides or reports, build `slide_heading` chunks using page-level heading/bullet structure.
6. If no text layer is available, mark the document `ocr_required`, run selective OCR, and build page-level OCR chunks.
7. For OCR chunks, induce page-distinctive anchor terms with IDF filtering instead of trusting frequent noisy OCR terms.
8. Store all chunks in one registry so the QA view can search all documents or a selected document.
9. Retrieve candidate evidence, rerank with structural metadata, and verify that query terms and asserted claim terms are supported.
10. Answer only when grounded evidence exists; otherwise refuse without fake citations.

## Why Walpole and Atkins Need Different Paths

| Input PDF | Observed property | Automatic diagnosis | Structure strategy | Why this path is needed |
| --- | --- | --- | --- | --- |
| Walpole probability/statistics textbook | 811 of 812 pages have extractable text; average text page is long enough for parsing | `text_layer_available` | `book_numeric` | The system can use the PDF's embedded text and recover chapter/section style structure directly. OCR would waste time and may introduce noise. |
| Atkins physical chemistry PDF | 0 of 744 pages have extractable text under PyMuPDF | `ocr_required` | `ocr_page_anchor` after selective OCR | The file is image-only, so direct text parsing returns an empty corpus. OCR is necessary before any RAG structure can exist. |

## Bottleneck and Fix Sequence

| Version | Bottleneck exposed | Fix | Measured result |
| --- | --- | --- | --- |
| v99 | A new PDF can be either text-layer or image-only, so one parser path is not enough | Text-layer probe plus separate text/OCR onboarding paths | Walpole routed as `book_numeric`; Atkins correctly flagged `ocr_required` |
| v101 | Atkins OCR coverage was too small | Expand selective OCR from 5 to 24 spread-out pages | Top-page match improved from 0.208 to 0.958; pass rate from 0.240 to 0.920 |
| v102 | OCR text contains generic/noisy tokens, so naive anchors still fail | IDF-weighted OCR anchor induction with formula/OCR-glue filtering | Top-page match, answer terms, and pass rate reached 1.000 on the bounded OCR-anchor audit |
| v103 | Promoting OCR anchors to the web can over-answer if a true anchor is mixed with an unsupported personal claim | High-risk missing-claim guard | Personal unsupported anchor trap refused |
| v104 | A hand-written high-risk list is too narrow | Assertive-claim decomposition guard over missing claim terms | Moonstone, unicorn, and cryptocurrency anchored traps refused while answerable questions still passed |

## Report Claim

The defensible final claim is:

> A small/local RAG system becomes more reliable when the PDF is first converted into a structure-aware registry. The key step is automatic document diagnosis: text-layer textbooks should be section-chunked directly, while scanned PDFs need OCR-gated page anchors before retrieval. The final QA layer must verify claim support instead of answering whenever a few real anchor terms are present.

## Current Limit

The prototype does not claim full production OCR for every page of every scanned textbook. Atkins currently demonstrates OCR-gated structuring on a 24-page selective subset. This is enough to show the bottleneck and the targeted repair, but full-book OCR and multimodal table/figure parsing remain future work.
