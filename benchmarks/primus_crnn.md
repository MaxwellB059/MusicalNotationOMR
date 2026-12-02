# Real-image benchmark: trained CRNN vs geometry pipeline

500 held-out **test** pieces of Camera-PrIMuS (never trained on; split by piece hash), scored through the
app's own path (`omr.recognize` -> MusicXML -> `omr.score`). `clean` = the PrIMuS render, `camera` = its
simulated phone-camera distortion. Lines with symbols the tokenizer can't write (39% of PrIMuS: grace notes,
tuplets, fermatas, ...) are excluded, so these numbers overstate accuracy on arbitrary real music.
Regenerate: `modal run tools/modal_train.py::eval_only` (CPU, ~$0.15).

| metric | CRNN clean | CRNN camera | geometry clean | geometry camera |
|---|---|---|---|---|
| note_f1 | 0.996 | 0.987 | 0.356 | 0.197 |
| pitch_acc | 0.996 | 0.983 | 0.185 | 0.093 |
| duration_acc | 0.994 | 0.988 | 0.364 | 0.183 |
| rest_recall | 1.000 | 0.992 | 0.524 | 0.406 |
| clef_ok | 1.000 | 1.000 | 0.604 | 0.504 |
| key_ok | 1.000 | 0.992 | 0.466 | 0.268 |
| time_ok | 0.998 | 0.996 | 0.130 | 0.056 |
| exact | 0.970 | 0.900 | 0.002 | 0.000 |

## Validation split (all of it)

Every supported PrIMuS line in the **validation** pieces: 2,734 lines (1,699 more were skipped as unsupported).
Validation was used to pick the best epoch, so it is slightly optimistic; the test table above is the one to cite.
`modal run tools/modal_train.py::eval_only --split val --n 5000 --no-geometry` -> `benchmarks/primus_crnn_val.json`.

| metric | CRNN clean | CRNN camera |
|---|---|---|
| note_f1 | 0.994 | 0.990 |
| pitch_acc | 0.994 | 0.987 |
| duration_acc | 0.994 | 0.991 |
| clef_ok / key_ok / time_ok | 0.998 / 1.000 / 0.998 | 0.998 / 0.996 / 0.991 |
| exact (whole line right) | 0.963 | 0.901 |

Geometry pipeline errors (no staff / no notes found): 26 clean, 93 camera of 500. CRNN: 0.
