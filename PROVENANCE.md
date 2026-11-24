# Provenance

This repository was assembled on 2026-11-24 from four recorded sources. No git
history was carried over.

| Key | Repository | Commit | Content taken |
| --- | --- | --- | --- |
| `muss` | MUSS research repository | `acaac9c4de11a5806a6f75c5a6439c6b393eadb5` | Simulator package, native sources, tools, tests, example, manual, license |
| `muss` (fix) | same repository | `76c7a3db73044127e3dc3df2ceb60fbeb949891c` | `src/muss/sim/_layered_facet_v2_geometry.py` (near-collinear planar crossing classification) |
| `muss` (legacy) | same repository | `31af6cbe698e45abce5125af0bbc3ec9de5d4e48` | Mesh generators and `tools/facet_v2_validation/` |
| `muss-facet-v2` | Manuscript repository | `6090ea0f1292df06bb1c016589b159efdfcdd1dc` | `scripts/` |

`provenance/manifest.tsv` has one row per file:

| Column | Meaning |
| --- | --- |
| `path` | Path in this repository |
| `status` | `verbatim` (byte-identical to the source), `modified` (source plus recorded changes), `new` (written for this repository) |
| `source_repo`, `source_commit`, `source_path` | Origin of a copied file |
| `source_sha256` | SHA-256 of the source file |
| `patch` | Unified diff against the source for `modified` files |

Line endings are stored exactly as in the sources (`.gitattributes` disables
conversion), so the SHA-256 of a file in a checkout equals `source_sha256` for
every `verbatim` row.
