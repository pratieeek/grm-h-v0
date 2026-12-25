# GRM-H v0.3 — tasks

- [x] Planning doc, order decided (Lorenz first, tips mapped)
- [x] Step 1 Lorenz: RK4 generator, stability/divergence,
      prediction horizons 1/5/10/20, observation noise
      0 / 0.01 / 0.05, baselines persistence + raw linear ridge,
      HDC features + ridge readout (readout training disclosed)
- [x] Tests for Lorenz (23/23 suite) (deterministic, finite, divergence grows)
- [x] Charts + terminal output saved in output/v0.3/
- [x] Report doc updated, errors logged
- [x] Hardening pass: fuzz/edge validation, no silent NaN, size caps, 44/44 tests, results unchanged (docs/v0.3/04-hardening.md)
- [ ] Step 2: 5 variants LOO / accumulative
- [ ] Step 3: gym CartPole, vision-head decision note
- [ ] Step 4: action + observation noise in gym
- [x] Pushed to main as v0.3 (dev branch untouched)
