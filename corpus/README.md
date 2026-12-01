# Sample corpus

The PDFs used to build and tune the pipeline. They are third-party documents, so they are not committed; download them into this folder (the file names below are the ones the notes in `core/config.py` refer to), or use your own files.

Each was picked to stress one part of the parser:

| File | What it tests | Source |
|---|---|---|
| `paper_attention.pdf` | two-column paper, figures, formulas | arXiv [1706.03762](https://arxiv.org/abs/1706.03762) |
| `paper_bert.pdf` | tables, figures | arXiv [1810.04805](https://arxiv.org/abs/1810.04805) |
| `paper_gpt3.pdf` | long paper (75 pp), many tables and charts | arXiv [2005.14165](https://arxiv.org/abs/2005.14165) |
| `paper_llama2.pdf` | long paper (77 pp), charts | arXiv [2307.09288](https://arxiv.org/abs/2307.09288) |
| `paper_rag.pdf` | tables, appendix | arXiv [2005.11401](https://arxiv.org/abs/2005.11401) |
| `paper_resnet.pdf` | two-column, vector charts | arXiv [1512.03385](https://arxiv.org/abs/1512.03385) |
| `paper_tracemonkey_twocolumn.pdf` | two-column, code | pdf.js demo file, [compressed.tracemonkey-pldi-09.pdf](https://github.com/mozilla/pdf.js/blob/master/web/compressed.tracemonkey-pldi-09.pdf) |
| `form_irs_1040.pdf` | form fields, dense layout | IRS [f1040.pdf](https://www.irs.gov/pub/irs-pdf/f1040.pdf) |
| `form_irs_w9.pdf` | form plus instructions | IRS [fw9.pdf](https://www.irs.gov/pub/irs-pdf/fw9.pdf) |
| `gov_us_constitution_transcript.pdf` | long plain text, section numbering | House Document 110-50, *The Constitution of the United States* (govinfo.gov) |
| `spec_nist_csf2.pdf` | spec with tables | NIST [CSWP 29](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf) (CSF 2.0) |
| `manual_raspberrypi_pico_datasheet.pdf` | datasheet: pinout diagrams, tables | [Raspberry Pi Pico datasheet](https://datasheets.raspberrypi.com/pico/pico-datasheet.pdf) |
| `spec_pdf_reference_sample.pdf` | one tagged data table | any one-page PDF with a simple table |
| `report_berkshire_2023.pdf` | 152-page annual report, financial tables | Berkshire Hathaway 2023 Annual Report (berkshirehathaway.com) |
| `report_nvidia_10k_2024.pdf` | 187-page annual review + 10-K | NVIDIA 2024 Annual Review / Form 10-K (investor.nvidia.com) |
| `report_tesla_q4_2023_update.pdf` | slide deck, charts | Tesla Q4 and FY 2023 Update (ir.tesla.com) |
| `scanned_cia_reading_room_03258180.pdf` | scanned typed pages, no text layer | CIA FOIA Reading Room, document 03258180 (cia.gov/readingroom) |
| `handwritten_frank_stephens_field_notes_1891.pdf` | handwriting (OCR fails, VLM reads it) | *Frank Stephens field notes, 1891* (public-domain archive scan) |
| `handwritten_sydamerika_language_notes.pdf` | handwriting, 442 pages | *Expeditionsdata och andra anteckningar om Sydamerikas infödingsspråk* (public-domain archive scan) |
