# Sweeps

Selection by dev regret after 50 steps (PREREGISTRATION.md §10). Filled in by task K6.

| Condition | Config | lr | λ | δ | Dev regret | Selected |
|---|---|---|---|---|---|---|
| RL | sweeps/rl_lr1e-5.yaml | 1e-5 | | | | |
| RL | sweeps/rl_lr2e-5.yaml | 2e-5 | | | | |
| RL | sweeps/rl_lr5e-5.yaml | 5e-5 | | | | |
| RL+Target | sweeps/rl_target_lambda0.1.yaml | RL best | 0.1 | | | |
| RL+Target | sweeps/rl_target_lambda0.3.yaml | RL best | 0.3 | | | |
| RL+Target | sweeps/rl_target_lambda1.0.yaml | RL best | 1.0 | | | |
| RL+Bonus | sweeps/rl_bonus_calibrated.yaml | RL best | | calibrated | | |
