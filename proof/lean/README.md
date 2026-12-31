# Eighth-power law in Lean 4

`EighthPower.Patch.Green.crossSection_eighth_power` in [`EighthPower/Main.lean`](EighthPower/Main.lean) states that the total scattering cross section of the finite patch in [`eighth_power.pdf`](../eighth_power.pdf) is `C k^8 + o(k^8)` with `C > 0`, for every direction and transverse polarization of the incident wave.

The proof has no `sorry` and uses the axioms `propext`, `Classical.choice` and `Quot.sound` only. Lean 4.37.1, Mathlib v4.37.1:

```bash
lake exe cache get
lake build
```

| file | contents |
|---|---|
| `Defs.lean` | patch, operators, far field, cross section |
| `Obstacle.lean` | moments and energy of `u`, moments of the excess polarization, sign of the averaged coefficient |
| `Operator.lean` | static solution, expansion of the solution operator |
| `Main.lean` | expansion of the amplitude and the theorem |

## What is assumed

The assumptions are the fields of two structures in `Defs.lean`. They are proved in the text, not in Lean.

* `Patch`: the solution `u` of the obstacle problem is continuously differentiable with a Lipschitz continuous gradient, positive on a bounded nonempty set `Ω` and zero outside, has the Hessian `-b I` in the particles, and `Δu = f` in the rest of `Ω`.
* `Patch.Green`: the operator `G k` of the volume integral equation has the expansion `G0 + k² G2 + O(k³)`, `-G0` lies between 0 and 1, and `G0` and `G2` act on the fields `(∇²u) p` and `(∇²u - Δu) p` as the Green function of Maxwell's equations does.

The far field is defined by its integral formula. The existence and the convexity of the particles are proved in the text only.
