# Forge Lab leaderboard

Sorted by `quality`. See docs/11-evals.md for what each column means.
The cluster deploys a version only if its quality is within 0.10 of stable's and its `val_ppl`
is at most 1.5x stable's: high quality with high perplexity (rhymer_v1, rhymer_v2) means the
model games the form metrics while its language degrades (docs 14 and 17).

| name | quality | rhyme_rate | sound_variety | meter_rate | distinct3 | stop_rate | val_ppl | voice_ppl |
|---|---|---|---|---|---|---|---|---|
| rhymer_v2 | 0.9387 | 0.5176 | 0.4762 | 0.9206 | 0.9994 | 1.0 | 38.019 | - |
| rhymer_v1 | 0.8587 | 0.9171 | 0.2539 | 0.9016 | 0.9955 | 1.0 | 60.103 | - |
| main_rhymer | 0.7898 | 0.0234 | 0.9643 | 0.9184 | 0.9994 | 0.9792 | 29.96 | - |
| rhymer | 0.7898 | 0.0234 | 0.9643 | 0.9184 | 0.9994 | 0.9792 | 29.96 | - |
| villain | 0.7479 | 0.0 | 0.9909 | 0.9 | 0.9792 | 0.9167 | - | 11.676 |
| shrew | 0.7325 | 0.0 | 0.9904 | 0.8173 | 0.9792 | 0.9375 | - | 23.543 |
| base | 0.6849 | 0.0 | 0.992 | 0.752 | 0.9792 | 0.8125 | 25.303 | - |
| main_v1_no_dropout | 0.6809 | 0.0 | 0.9756 | 0.7154 | 0.9792 | 0.8333 | 28.254 | - |
| tempest | 0.6639 | 0.0 | 1.0 | 0.5648 | 0.9783 | 0.9167 | - | 24.746 |
| main_broken | 0.3331 | 0.0082 | 0.9859 | 0.1479 | 0.9688 | 0.0 | 9427.702 | - |
