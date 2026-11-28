# Pretrained-policy teacher for PPO

`curriculum_experiment --teacher-checkpoint PATH` enables imitation of a fixed
PPO checkpoint without human demonstration data. With `--teacher-initialize`,
the learner starts from the teacher's policy weights; its PPO optimizer and
training counters are new. Observation and action spaces must match exactly.

The learner samples stochastic actions and collects its own on-policy
rollouts. After every configured number of completed PPO updates, the teacher
labels up to a configured number of observations sampled from the most recent
learner rollout, using deterministic actions. A separate Adam optimizer makes
one pass over those labels; no PPO update reuses a rollout after its policy
has been changed by imitation. The teacher is frozen and no human or recorded
demonstration is loaded. PPO's and the imitation optimizer's independent
momentum estimates are an experimental tradeoff.

The protocol records the teacher checkpoint SHA-256 and hyperparameters;
`teacher_updates.jsonl` logs sample counts, label distributions, agreement
before and after updates, and loss. Training checkpoints exclude the teacher
and its imitation optimizer. They can be loaded as ordinary PPO policies, but
do not automatically resume the exact teacher optimizer state or schedule.

The selected `poke_125829120_steps.zip` checkpoint previously reached
Viridian zero times in three deterministic 300-action trials from the same
post-starter Pallet save. It is therefore a source of policy guidance, not a
validated navigation expert. Accuracy on the learner's own sampled states is
not a measure of game progress. Evaluate the resulting policy on fixed starts
and compare it with a matched PPO-only control before claiming improvement.

The optional adaptive reset curriculum, exploration and experience rewards,
and heuristic wild-battle handoff retain their documented limitations. In
particular, the heuristic does not switch Pokémon or train a battle policy.
