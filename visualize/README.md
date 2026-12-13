# Deployment plots

Run from the repository root with the project venv:

```bash
venv/bin/python -m visualize.deployment --runs results/<deployment-run>
```

Plots and summary CSVs are written to that run's `plots/` directory. Deployment
also calls the plotter once at the end, after RouteRL finishes writing records.

Compare runs as separate curves:

```bash
venv/bin/python -m visualize.deployment \
    --runs results/<run-a> results/<run-b> \
    --labels "Previous" "Updated" \
    --output .local/deployment-comparison
```

Without `--output`, comparisons go to the first run's `plots/comparison/` directory.
Labels are optional and follow the order of the run directories.
Short labels keep comparison legends readable.

## Outputs

- `av_penetration.png`: AV users divided by all travelers in each saved episode.
- `travel_times.png`: mean system, AV, and human travel times in minutes.
- `relative_travel_times.png`: mean traveler-level change from human warmup.
- `av_action_shares.png`: share of AV decisions selecting each route slot.
- `opinions.png`: mean experience and WOM opinions for MoMaS runs.
- `experience_saturation.png`: shares of MoMaS experience opinions near their bounds.
- `deployment_summary.csv` and, for MoMaS, `mode_choice_summary.csv`: plotted values.

The human reference is each traveler's mean travel time in the last five saved
warmup episodes. Relative change is `travel_time / human_reference - 1`; negative
values mean shorter trips. This comparison removes differences in baseline trip
length but is not a causal estimate of adopting AV routing.

Curves use the actual saved days, subtracting the configured warmup length.
There is no smoothing, filling of missing-day values, or seed aggregation.
Empty AV or human groups produce gaps in their mean curves. All plotted lines
show means or shares; they do not have confidence bands.

MoMaS opinions retain their own snapshot dates. Older snapshots with list-valued
`cost` use zero-based deployment counters; these are translated to deployment
days. New snapshots with `cost_h` use absolute episode numbers. Opinions are
never silently joined to a different day's traffic records.

The saturation panel uses a half-unit rounding tolerance: experience >=0.9895
or <=0.0105. Periodic snapshots are saved to three decimals, so exact saturation
cannot be distinguished from values that round to a bound.

Counts of all AV-use days and daily switching rates cannot be reconstructed
from sparse saved episodes. They are outside this first plot set.
