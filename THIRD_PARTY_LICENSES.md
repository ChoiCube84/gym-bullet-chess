# Third-Party Notices

The project source is distributed under GPL-3.0-or-later. Runtime dependencies
are installed separately by the Python package manager and retain their own
licenses.

| Component | Purpose | License | Authoritative source |
| --- | --- | --- | --- |
| python-chess (`chess`) | Legal move generation, validation, outcomes, FEN and UCI | GPL-3.0-or-later | https://python-chess.readthedocs.io/en/latest/ |
| Gymnasium | Environment and wrapper API | MIT | https://github.com/Farama-Foundation/Gymnasium |
| NumPy | Observation arrays | BSD-3-Clause | https://github.com/numpy/numpy |
| Pillow | Headless PNG compositing | MIT-CMU | https://github.com/python-pillow/Pillow/blob/main/LICENSE |
| Cburnett chess pieces | VLM and RGB board rendering | BSD-3-Clause selected from the upstream multi-license | `src/gym_bullet_chess/assets/ATTRIBUTION.md` |

No chess engine is bundled or called by this package. In particular, Stockfish
is not a runtime or evaluation dependency.
