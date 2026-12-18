# Experience and spatial/visual novelty rewards

`curriculum_experiment --battle-handoff --reward-features` enables an opt-in
reward experiment. The existing coordinate exploration bonus is set to zero;
other base rewards remain active. The curriculum ranks eligible episodes by
the resulting combined reward, although the historical field name in episode
records is `original_return`. `training.jsonl` separately records cumulative
base, novelty, and experience reward components.

For overworld movement, the novelty key hashes map ID, local x and y, and a
12-by-10 quantized sample of the current screen. A new key pays 0.025, at most
four distinct keys per coordinate per episode. The initial key is recorded
without a bonus, and stationary screen changes pay nothing. Counts reset at
episode boundaries, including adaptive starts. The limits reduce, but cannot
rule out, reward farming from animation or repeated episodes.

For a supported battle, party experience is read before and after each
controller decision. An unchanged party member gaining XP receives
`0.1 * log1p(XP) * exp(-abs(level - opponent_level) / 5)`, summed and capped
at 0.5 per handoff. A Pokémon at least five levels above its opponent receives
no additional experience bonus. Party identity/order changes suppress credit
rather than guessing which Pokémon gained XP. The levels are measured before
the decision, and the battle log contains the raw XP events.

The battle controller immediately uses the first available legal move. It is
a heuristic for one-Pokémon wild battles, not a trained battle policy, and
cannot switch party members. Unsupported battles and controller failures
truncate episodes. Consequently these rewards do not train a switching policy,
and they do not guarantee against farming loops. PPO's transition counter
counts world decisions; battle controller inputs and emulator frames are logged
separately. The 300-world-action episode limit does not include those inputs.

The new reward settings apply only to newly started processes. Evaluate goal
completion, battle outcomes, reward components, and repeated visits separately
from aggregate reward. The smoke test checks integration, not learning quality.
