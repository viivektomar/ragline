PROMPT_VERSION = "1"  # bump when PROMPT changes, so cached answers from the old prompt aren't reused
PROMPT = ("Transcribe the handwritten or printed text in this image exactly as written, line by line. "
          "Keep original spelling, abbreviations and punctuation; do not correct or modernise anything. "
          "If a word is illegible, write [illegible] instead of guessing. Output only the transcription.")
FIGURE_PROMPT = """Figure from document "{title}", section "{section}", caption "{caption}".
Report only what is visible; never guess or interpret. Copy printed text exactly; write [illegible] if unreadable.
- Table: one Markdown table with every row and cell, then any footnotes.
- Chart: title, axis labels with units, legend. If the value axis has printed numbers, add a Markdown table
  of the data: printed values exact, values read off the plot prefixed ~. Otherwise give no numbers.
- Diagram: each node, then each connection as "A -> B".
- Anything else: 1-3 sentences on what it shows, plus any printed text.
Output plain Markdown only: no preamble, no LaTeX (write 10^8, µg)."""
