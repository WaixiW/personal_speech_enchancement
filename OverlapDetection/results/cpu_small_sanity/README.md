# Synthetic sanity run (`configs/osd_4ch_cpu_small.yaml`)

Command:

```bash
python -m osd.train --config configs/osd_4ch_cpu_small.yaml --out runs/cpu_small --device cpu
```

0.22 M parameters, 512 simulated 4 s sessions, 6 epochs, ~80 s per epoch on 4 CPU
threads. `train_log.jsonl` has one record per epoch (training loss terms plus
metrics on the natural, loudness-flattened and anti-correlated validation sets);
`audit.txt` is the shortcut audit of the selected checkpoint.

These files are kept as evidence that the pipeline trains and that the
anti-shortcut properties hold end to end. They are **not** performance results: the
speech is synthetic (`SyntheticVoiceBank`) and the RIRs come from the bundled
image-source model, so nothing here transfers to AMI, AliMeeting or CHiME-6.

What to look at:

- `val_natural/average_precision` rising from 0.219 to 0.415 against an overlap
  prior of 0.135.
- `val_anticorrelated/best_f1` (0.442) staying next to `val_natural/best_f1`
  (0.463): loudness inversion does not break the detector.
- `train/consistency` staying at ~1e-3: the gain-consistency guard never fires.
- `gain_sweep/max_prob_deviation` = 3.2e-4 in `audit.txt` over -24..+24 dB.
- `rms_stratified/loudness_matched/average_precision` = 0.767 at a prior of 0.50.
