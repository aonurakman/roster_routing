MAT uses the shared training and deployment flow in `train/ippo.py` and
`deploy/ippo.py`, through the small `mat.py` entry scripts. Humans, fleet
sampling, route masks, mode choice, logging, and deployment plots use the same
code as IPPO.

Sources:

- [Original MAT](https://github.com/PKU-MARL/Multi-Agent-Transformer), Wen et al.,
  [NeurIPS 2022](https://arxiv.org/abs/2205.14953), commit `be3ff49`.
- [URB route-choice adaptation](https://github.com/COeXISTENCE-PROJECT/URB/blob/mat/scripts/mat.py),
  commit `dfe944a`. Reference clones are in `.local/MAT` and `.local/URB-mat`.
  The imported architecture is covered by the accompanying `mat.LICENSE`.

The encoder sees the fleet snapshot returned by reset: known trips, route
masks, and initial travel-time estimates. Reset already prepares the first
departure's observation. Later live observations enter after fleet attention,
only when that traveler's departure is reached. The causal decoder conditions
on previous routes in RouteRL's `(departure time, traveler ID)` order.
This is centralized execution, with access to the participating fleet's trips.
The per-fleet feature scaling and live-observation projection come from URB.

Implementation choices:

- Fleet sizes and identities change between days. Each complete day is kept
  intact; only days are shuffled for PPO. No padding or fixed agent slots.
- As in URB, average the terminal AV rewards into one fleet return, shared by
  every action. For our collaborative rewards this is negative mean AV travel
  time. Earlier routes can affect later assignments and outcomes, so they need
  credit for that shared outcome. IPPO retains individual collaborative credit.
  Each MAT action keeps its own pre-action critic baseline.
- The critic fits direct one-day rewards with half mean squared error, as in
  IPPO, instead of URB's ValueNorm and clipped Huber loss. No reward or value
  is carried into the next day. Actor and critic share the encoder.
- Finished rollouts are stored on CPU. `batch_size` counts whole days; days
  within a minibatch are processed separately and weighted by their number
  of real decisions before the optimizer step.
  This reproduces a mean loss over the real decisions in that minibatch.
  MAT's batch size counts days; IPPO's counts individual decisions.

The one-day MSE critic is a deliberate simplification. Otherwise `config1`
retains URB's learning settings, including eight-day minibatches, with a
4,000-day budget matching IPPO. These are starting settings, not tuned
parameters. Processing each day's gradients separately limits attention
memory without changing the minibatch size. Full-fleet attention still grows
quadratically with fleet size. No new dependencies are needed.

This remains a route-choice adaptation: assignments occur at successive
departure times, with newly observed traffic entering during the sequence.
We do not claim the original MAT improvement guarantees for this setting.

Example commands (not launched):

```bash
venv/bin/python train/mat.py --id mat_pilot --net ingolstadt21_10_30 --env-conf one_hot --task-conf momas --alg-conf config1 --skip-metrics
venv/bin/python deploy/mat.py --id mat_pilot_momas --training-run mat_pilot_train --task-conf momas --action-selection sample --skip-metrics
```
