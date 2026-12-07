# Specifications

This directory holds the specification catalog of draive: documents that state what a system or a
change must do, precisely enough to build, test and accept it without guessing.

## Kinds and directories

- Technical design specifications, prefix `TDS`, in [design/](design/README.md): components,
    interfaces, data models and behavior of a subsystem.

A new kind gets its own directory with a `README.md` index and an entry in the list above.

## Naming and numbering

- One file per specification, named `<KIND>-NNN-<short-name>.md`: `KIND` is the prefix of its kind,
    `NNN` three digits, the next free number in its directory, `<short-name>` lower-case words
    joined by `-`.
- Numbers are never reused, also after a specification is withdrawn or superseded.
- The first line is `# <KIND>-NNN — <Title>`. The ID of the document is `<KIND>-NNN`; its
    requirements are cited from outside as `<KIND>-NNN FR-1`.

## Header

The header is the bullet list directly under the title, not a heading of its own. It holds, in this
order:

- `Status:` one of `draft`, `proposed`, `accepted`, `implemented`, `superseded by <ID>`,
    `withdrawn`;
- `Version:` the version of the document;
- `Date:` the date of the last change, `YYYY-MM-DD`;
- `Author:` as given by the brief of the document;
- `Grounded at:` the short commit hash the citations of the current system were read at, with a note
    on uncommitted changes;
- `Related:` relative links to related documents, or `none`.

A specification stays `draft` while it has blocking open questions. A specification that replaces
another says `Supersedes <ID>` in `Related:`, and the old one becomes `superseded by <ID>` in the
same change.

## Sections

After the header, `##` sections in this order: Purpose, Normative language, Glossary, Decisions,
Context and scope, Components and responsibilities, Interfaces, Data model, Behavior requirements,
Security and failure modes, Compatibility and migration, Coverage, Open questions, Unverified,
Traceability, References. A section that cannot apply holds one line saying why.

## Requirements and questions

- Functional requirements are `FR-n`, non-functional requirements `NFR-n`, open questions `OQ-n`,
    decisions `D-n`. IDs are never renumbered; a removed requirement keeps its heading marked
    `(withdrawn)`.
- Every requirement is its own `###` heading, `### FR-1 — <Title>`, with the labelled blocks
    `**Statement:**`, `**Rationale:**`, `**Acceptance:**`, `**Source:**`, then `**Depends on:**`
    when it has dependencies, always in this order. The statement uses exactly one RFC 2119 keyword
    in capitals; the acceptance criteria are a numbered list.
- Every open question is its own `###` heading, `### OQ-1 — <Title>`, with the question, why it
    matters, its options with their consequences and a recommendation only when cited facts favor
    one. An answered question stays in place, marked resolved with a link to its decision.

## Links and format

- Relative links only, to files and heading anchors that exist, with anchors as GitHub computes
    them.
- Citations of the code are `path:line` at the `Grounded at:` commit. No checker verifies them; they
    go stale as the code moves and are refreshed with the document.
- Markdown wrapped at 100 columns, checked with `uv run --frozen mdformat --wrap 100 --check specs`
    and `uv run --frozen pymarkdown --config .pymarkdown.json scan specs`.
