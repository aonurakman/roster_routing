One-step PC3D keeps the token teacher, personalized context distillation, and
gated FiLM policy conditioning from [PC3D](https://arxiv.org/abs/2605.10377).
Reference code is in `.local/PC3D` (`20e6118`) and
[PIMAC v6](https://github.com/aonurakman/pimac/blob/main/algorithms/pimac_v6.py)
(`03c21eb`). The older OpenURB PIMAC has uncertainty and hypernetwork components
that are not part of this implementation.

The actor replaces the recurrent features with an MLP because each traveler
acts once per day. Its current local observation predicts a context and a
clipped reliance score. A learned sigmoid gate controls how strongly the
context scales and shifts the policy features. Both training and deployment
always act through this student context. There is no state shared between
travelers or carried across days, and no fleet-derived actor preprocessing.

The training-only teacher uses learned queries to compress the active fleet's
reset snapshot into coordination tokens. Each traveler's embedding from
that same snapshot queries the tokens to obtain a personalized target,
following the original teacher's shared-input construction. Later live
observations do not enter the teacher. The student still receives its actual
departure observation and learns to predict its initial teacher context.

The critic consumes flattened tokens and `log(1 + fleet size)` to predict the
shared terminal fleet return. The count distinguishes otherwise identical
roster distributions; logarithmic scaling accommodates urban fleet sizes.
The value-loss gradient trains the online teacher. An EMA copy supplies
detached smooth-L1 context targets and updates after each optimizer step.
`teacher_ema_tau` is a positive update weight, not a switch for disabling EMA.
The actor's reliance gate receives policy gradients, not distillation targets.

The daily return is mean AV reward, as in the original shared-reward method.
With our collaborative reward this equals negative mean AV travel time.
The reset critic value is an action-independent baseline. Returns are direct
one-day outcomes, with no discounting, GAE, or next-day bootstrap. The critic
uses half squared error, consistent with our other one-day learners.

Finished days stay on CPU. Every decision is used each epoch; only whole days
are shuffled. Policy, entropy, and distillation losses average real decisions;
the team value loss averages days. Days are processed separately within each
minibatch, so no padding is needed. Advantages are normalized across collected
days, except a single-day tail whose one advantage must not be centered away.
Loss records also include policy/value loss, distillation loss/MSE, and mean
gate strength.

`config1` uses small shared MLP widths and untuned starting parameters. The
context recovery quality and routing benefit still need experiments: one
local observation cannot identify arbitrary fleet compositions. Teacher
contexts summarize planned fleet conditions, rather than evolving traffic.
The existing context-recovery ticket tracks this follow-up assessment.
Run configs identify this implementation as `pc3d_variant: one_step`.

```bash
venv/bin/python train/pc3d.py --id pc3d_pilot --net ingolstadt21_10_30 --env-conf one_hot --task-conf momas --alg-conf config1 --skip-metrics
venv/bin/python deploy/pc3d.py --id pc3d_pilot_momas --training-run pc3d_pilot_train --task-conf momas --action-selection sample --skip-metrics
```
