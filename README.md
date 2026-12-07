# DiffELM

ELM's photosynthesis and, above it, its canopy fluxes, translated to
NumPy and ported to JAX by machine, and held against the Fortran on the
model's own run.

Write-up: [ELM at Blodgett](https://a85tract.github.io/diffELM/), a month of
ELM differentiated and fitted to a flux tower.

The Fortran is `PhotosynthesisMod.F90` and `CanopyFluxesMod.F90` of the
E3SM Land Model (`components/elm/src/biogeophys/`, E3SM at `e508436e45`),
read and never modified; it is not redistributed here (no `.F90`, no
staged copies). The translation was produced by RecastEngine, a
Fortran-to-Python translation engine, under an ELM-specific extension
(`recast-elm`); no generated file was written or edited by hand. The
photosynthesis module's three paths and its caller are covered, each on a
single-point ELM case that exercises it:

| routine | what | case | flags |
|---|---|---|---|
| `Photosynthesis` | Farquhar photosynthesis with the `hybrid`/`brent` root finder for `ci` and Ball-Berry stomata, called for sunlit and shaded leaves in `CanopyFluxes`' leaf-temperature iteration | `brazil_sp` | satellite phenology (`use_cn = .false.`) |
| `Photosynthesis`, nutrient-limited branch (`nu_com_leaf_physiology`) | `vcmax25` from leaf N and P instead of `flnr` | `brazil_bgc` | CN/ECA (`use_cn`, `nu_com = 'ECA'`), the full C-N-P branch |
| `PhotosynthesisHydraulicStress` | the plant-hydraulics variant: a Newton solve for leaf water potential, `hybrid_PHS`/`brent_PHS` for sunlit and shaded `ci` together | `brazil_sp_phs` | `use_hydrstress = .true.` with the PHS parameter file |
| `PhotosynthesisTotal` | the canopy sums, `fpsn = psnsun·laisun + psnsha·laisha` (GPP) | `brazil_sp` | — |
| `CanopyFluxes` | the caller of all of the above: the leaf-temperature iteration with both `Photosynthesis` calls, `QSat`, `FrictionVelocity` / `MoninObukIni`, the root moisture stress, the canopy energy and water fluxes and `PhotosynthesisTotal`, as one unit probed from `elm_driver` | `brazil_sp` | satellite phenology |

Two versions exist of each:

- **NumPy** (`*_numpy.py`): loop-for-loop Python that reproduces the
  Fortran bit for bit. It is the reference the JAX version is measured
  against.
- **JAX** (`*_jax.py`): the same physics as jit-compilable kernels
  (`photosynthesis_flat`, `photosynthesishydraulicstress_flat`,
  `photosynthesistotal_flat`, `canopyfluxes_flat`), differentiable in both
  modes: the root finders and the leaf-temperature iteration are
  fixed-count loops, so `jax.grad` goes through them.

## 1. What was run, and what came out

### The method

Every routine here takes ELM's derived types -- the grid, the `*DataType`
instances, `veg_vp` -- so there is no standalone Fortran an f2py wrapper
could call on generated inputs. Everything is therefore **recorded**: a copy
of ELM is instrumented so that every call of the routine writes its inputs
and outputs to a file, the real single-point case is run, and the generated
code replays each call and is compared with the recorded outputs. The
recorder's window is the model's step counter, so a recording is one to
three steps of the leaf-temperature iteration (96 calls) or, for the
diurnal recording, a whole day.

The verdict counts every floating-point value of every output. "Bit-exact"
means every value is identical to the Fortran's. For the JAX side, whose
`exp`, `erf` and friends are XLA's own implementations, the gate is: every
*dominant* element (within 1e-3 of the largest in its row) within **32
ULP** of the Fortran, every element within 1e-12 relative. When a kernel
misses that and the unit is ill-conditioned, the verifier asks a second
question: it perturbs the reference's own transcendentals by the
backend's measured envelope (how far XLA's `exp` sits from libm, drawn up
and down and at random) and passes the kernel as **toleranced** only if
its spread is inside the reference's own. `CanopyFluxes` is the case.

### The cases

All three are the same point (1x1_brazil, 7°S 55°W: tropical broadleaf
evergreen 74.8 %, deciduous 24.6 %, C4 grass 0.5 %, C3 crop 0.1 %) under
year-2000 Qian forcing, one land task, gfortran with `-ffp-contract=off`
(the engine's reference rounding), built and run on a laptop.

| case | compset | spin-up | recorded windows |
|---|---|---|---|
| `brazil_sp` | `2000_DATM%QIA_ELM%SP_…` | 12 months from 0001-07-01 | step 17521 (0002-07-01 00:30, night), 17553 (16 UTC, local noon), 18193 (0002-07-15 00:30); noon again with `PhotosynthesisTotal` probed; **the whole first day, steps 17521–17568** (`recorded.day1.diurnal`, 800 calls of `Photosynthesis`, 48 of `PhotosynthesisTotal`, every dump stamped with its step); noon again with `CanopyFluxes` probed from `elm_driver` (`recorded.cf.noon`, one call per step, 327 inputs, 131 outputs) |
| `brazil_sp_phs` | as above, `-hydrstress` | 12 months | steps 17553 and 18193 |
| `brazil_bgc` | `2000_DATM%QIA_ELM%CNPECACTCBC_…` | ten years of accelerated decomposition from a cold start (no initial dataset for this point under BGC, and the surface dataset carries no P pools to leave it) | step 175233 (year 11, 16 UTC) |
| `us_ha1_gswp3` | `2000_SATM_ELM%SP_…` on `ELM_USRDAT`, ELM built with `-DCPL_BYPASS`: the land model reads its own GSWP3 v2 forcing for the US-Ha1 cell (287.75°E 42.75°N, Harvard Forest), real calendar years | 12 months from 1994-07-01, cold start | **the whole of July 1995, steps 17521–19008** (`recorded.ha1_gswp3.july`, 1488 calls of `CanopyFluxes`) |
| `us_blo_gswp3` | as above, the US-Blo row (239.25°E 38.75°N, Blodgett Forest) of the 42-site GSWP3 files | 12 months from 2003-07-01, cold start | **the whole of July 2004, steps 17521–19008** (`recorded.blo_gswp3.july`, 1488 calls) |

The BGC column is what a cold BGC start makes of a tropical point: ELAI
0.31, leaf N 0.5 gN/m², noon GPP 2.7 µmol/m²/s. Its recording is the
model's own run through the nutrient-limited branch, not an equilibrium.

### NumPy results: bit-exact throughout

| recording | routine | points | verdict |
|---|---|---|---|
| `brazil_sp` day 1, noon, day 15 | `Photosynthesis` | 129,024 each (42 outputs × 96 calls × 32 patches) | bit-exact |
| `brazil_sp` noon | `Photosynthesis` + `PhotosynthesisTotal` | 162,816 | bit-exact, both routines |
| `brazil_sp_phs` noon, day 15 | `PhotosynthesisHydraulicStress` | 267,264 each | bit-exact |
| `brazil_bgc` noon | `Photosynthesis` (C-N-P branch) | 129,024 | bit-exact |
| `brazil_sp` noon, from `elm_driver` | `CanopyFluxes` (with both `Photosynthesis` calls, `PhotosynthesisTotal`, `QSat`, `FrictionVelocity`, the root moisture stress inside it) | 6,706 (131 outputs × 1 call, 4 active patches of 16) | bit-exact |

`static.rwset` (the read/write-set check between the Fortran and the
translation) matches on 93 blocks on every recording, with 5 waived by name.

On the diurnal recording, the column's GPP rebuilt from the recorded leaf
values -- each patch's converged call: the leaf-temperature iteration drops
a patch from the filter once it converges, so a patch's values are in the
last call whose filter still holds it -- reproduces the model's own
history (`FPSN`) at every one of the 48 steps to the printed digits.

### JAX results

| recording | routine | verdict (gate 32 ULP) |
|---|---|---|
| `brazil_sp` day 1 | `Photosynthesis` | every point within 10 ULP |
| `brazil_sp` noon | `Photosynthesis` | 101,616 dominant points within 21 ULP; the tail is at values of zero |
| `brazil_sp` day 15 | `Photosynthesis` | every point within 9 ULP |
| `brazil_sp` noon | + `PhotosynthesisTotal` | 131,608 dominant within 21 ULP, the same tail: the canopy sums add no residual |
| `brazil_sp_phs` noon | `PhotosynthesisHydraulicStress` | every point within 23 ULP |
| `brazil_sp_phs` day 15 | `PhotosynthesisHydraulicStress` | 236,000 dominant within 8 ULP; the tail a signed zero |
| `brazil_bgc` noon | `Photosynthesis` (C-N-P) | 98,736 dominant within 31 ULP; tail at values of zero |
| `brazil_sp` noon | `CanopyFluxes` | **toleranced**: 6,447 of 6,706 points bit-exact, leaf temperature within 1 ULP; the canopy-water residual `h2ocan` (a difference of near-equal quantities through the iteration) is 954,368 ULP off at a relative difference of 1.5e-11, inside the reference's own spread under the measured envelope (6,422,528 ULP, 2.7e-11): the unit's conditioning, not a defect |

On the noon recording re-gated on RecastEngine `main` after the engine
rules below were merged (2026-09-06), the same tail reaches 31 ULP at a
relative difference of 2.7e-15.

Re-gated again on 2026-09-08 at engine `fb5c51f` (after a large external
merge had, for a while, refused every one of these units at the
transform), all six gates -- both recipes on the three noon recordings --
give the same numbers as above: 129,024 points bit-exact on `brazil_sp`
and `brazil_bgc`, 267,264 on `brazil_sp_phs`; 31 ULP dominant on the two
JAX kernels, every point in bound on the hydraulic-stress one. The
`gate_*.engine-fb5c51f.log` files are those runs, and
`recast-elm/case/translate_diff.py` compares the engine's current output
against whatever the last accepted gate accepted, byte for byte.

`CanopyFluxes` was added 2026-09-10/11 with PR #57's seventeen engine
rules (constant setter state, internal module state seeded from its
default, filter slices as call actuals, generic dispatch by arity,
own-module state as kernel closure, integer division dtypes, the
conditioning check).

**Re-gated 2026-09-13 at engine `405f13d`, on `main`.** The candidates here
are that engine's and the ten runs behind them are the
`gate_*.engine-405f13d.log` files: both recipes on the three Photosynthesis
noon recordings, on the CanopyFluxes noon recording, and on a **diurnal
CanopyFluxes recording** -- 48 half-hourly calls of `brazil_sp`, nstep
17521 to 17568 (`output/recorded.cf.diurnal`), which is here for the first
time.

Three things moved, and they are not the same kind of thing.

**The translations are bit-exact, on a whole day.** 82,192 points on the
diurnal recording, every one of them; 129,024 on `brazil_sp` and
`brazil_bgc`, 267,264 on `brazil_sp_phs`, 6,706 on the CanopyFluxes noon
call. The day found a real defect on the way: `uaf(p)**2._r8` is a real
power, and the emitter called `pow` where gfortran folds the multiplication
(RecastEngine-Pro #80). Two points of 321,888 differed by 1 ULP -- too rare
for a single recorded call to see, which is why the noon recording had
passed for weeks.

**The point counts fell, because they were overstated.** ELM allocates a
patch array over every subgrid slot a gridcell could hold and writes
`spval` into the unused ones; those compare equal on both sides and were
counted as points a translation had been verified on. Declared as a fill
(#83), they are out of the count and out of the gate's scale: the diurnal
translation reports 82,192 where it would have said 321,888, and the noon
Photosynthesis port 44,928 where it said 101,616. Nothing was verified that
was not verified before; the number says what it means now.

**Three port gates are red, and none of them is a defect.** With the fill no
longer setting the scale, the ULP tier fires on these arrays for the first
time, and ELM's kernels do not meet 32 ULP per element:

| recording | dominant ULP | max_rel (gate 1e-12) | measured envelope | verdict |
|---|---|---|---|---|
| `brazil_sp_phs` noon | 23 | -- | -- | passes, `ulp_bounded` |
| CanopyFluxes noon | 1,115 | 4.4e-14 | inside it | passes, `conditioning` |
| `brazil_sp` noon | 144 | 1.9e-14 | 18 ULP | **red**, ULP tier only |
| `brazil_bgc` noon | 185 | 2.3e-14 | 25 ULP | **red**, ULP tier only |
| CanopyFluxes diurnal | 246,788 | 1.1e-12 | 460 ULP | **red**, ULP tier only |

The relative tier is never what fails: this port agrees to 1.9e-14 to
4.4e-14, two orders inside the gate that was set for it. What fails is a
32-ULP bound, about 3.5e-15 relative, measured on CLUBB and carried here
unargued -- and CLUBB's kernels are algebra where ELM's CanopyFluxes is
forty-one passes of a leaf-temperature solve over about 125 transcendental
sites. The diurnal outlier is arithmetic, not translation: `u10 = ur -
ustar/vkc*(...)` subtracts two quantities of order 1.44 and leaves 0.0053,
so an ordinary 1.5e-13 relative error on the subtrahend is the whole of the
residual's 2.1e-13. Every quantity it is formed from has a bit-exact NumPy
translation. The open question is on RecastEngine-Pro #81; the gates are
left red against it rather than green behind a measure that could not fire.

One verdict did improve: the CanopyFluxes noon port was toleranced at
954,368 ULP and 1.5e-11 before, and is 1,115 ULP and 4.4e-14 now. Canopy
water is a state minus two near-equal fluxes, and judging that residue
against the value it updated rather than against itself (#84) is the
difference.

**Re-gated 2026-09-15 at engine `9b1a3b7`, on two whole months.** The
`CanopyFluxes` kernels here are that engine's (the Photosynthesis kernels
were not regenerated and stay at `405f13d`); the runs are the
`*.engine-9b1a3b7.*` files. Two things changed in the engine on the way,
both found by the first month:

- **The derivative had a NaN the value gate could not see.** On seven
  afternoon steps of US-Blo (BTRAN about 0.3) the value of every output
  was right and the Jacobian was NaN: the hybrid ci step puts sunlit ci
  below the compensation point, both rates vanish, the co-limitation
  quadratic's discriminant is exactly zero, and `jnp.sqrt`'s derivative
  at zero is `inf` times a zero tangent (RecastEngine-Pro #88). The
  generated runtime's `_f_sqrt` now carries a `custom_jvp` with tangent
  zero at zero (#89), and a **finite-derivative gate** -- forward mode
  along a random direction on every recorded step, finite wherever the
  value is (#90) -- is the second gate a port must pass (`derivatives:
  true` on the recipe).
- **The step counters are traced.** `timeinfoMod`'s `nstep` and
  `secs_curr` were static arguments of the jitted kernel, so a recording
  of N steps compiled the kernel N times: a 1488-step month took 30
  minutes at the value gate and 4.5 hours at the derivative gate, and the
  first unbounded derivative run was killed by the OS at 12.8 GB. Traced
  (recast-elm `2e9f58a`), the month is one compile: the value gate on the
  whole month runs in **22 s** and the derivative gate in **22 s**
  (`gate_port-elm_recorded.blo_gswp3.july.engine-9b1a3b7.log`,
  `gate_derivative_recorded.blo_gswp3.july.engine-9b1a3b7.log`). The
  static-counter run is `port-elm_recorded.blo_gswp3.july.engine-9b1a3b7.json`
  and its evidence `b53a680c…`, same verdict, candidate `639bbcc9…`; the
  traced candidate is `de196045…`.

| recording | gate | points | verdict |
|---|---|---|---|
| `us_ha1_gswp3` July 1995 | NumPy translation (`405f13d`) | 2,276,590 | bit-exact, every point |
| `us_blo_gswp3` July 2004 | NumPy translation (`405f13d`) | 2,139,744 | bit-exact, every point |
| `us_blo_gswp3` July 2004 | JAX derivative (`9b1a3b7`) | 1,993,920 | every forward-mode derivative finite; 254 inputs differentiated, 48 static |
| `brazil_sp` noon | JAX value (`9b1a3b7`) | 1,714 | 1,455 bit-exact, 1,115 dominant ULP, 4.4e-14: `conditioning`, unchanged from `405f13d` |
| `us_blo_gswp3` July 2004 | JAX value (`9b1a3b7`) | 2,139,744 | 2,069,656 bit-exact; **red** on `veg_ws__h2ocan`, 100 of 1488 steps |

**The month's red gate is not a defect, and it is not the same shape as
the diurnal one.** The canopy at Blodgett is dry for the whole of July:
`h2ocan` is exactly zero on 1395 of the 1488 steps and never exceeds
6e-18 kg/m². The update is

```fortran
h2ocan(p) = max(0._r8, h2ocan(p) + (qflx_tran_veg(p) - qflx_evap_veg(p))*dtime)
```

and on a dry canopy the two fluxes are equal to within rounding, both
5e-4 to 5e-2 kg/m² per step, so what `max(0, ·)` keeps is either exactly
zero or the rounding residue of that subtraction, 1e-19 to 1e-17. Which
side lands on zero depends on the last bit of the fluxes, and Fortran and
JAX disagree on that bit on 100 steps, in both directions. Where one side
is exactly zero the ULP distance is the integer view of the other side's
1e-19 -- 4.35e18 -- and the relative difference is 1e-19 over the
verifier's 1e-300 floor. Nothing that has landed reaches it: judging the
collapsed state against the value it updated (#84) fires on 60 of the 93
residue steps and finds a prior that is itself a residue; the array's
maximum is 6e-18, so `rel_scale: array` and the dominance bar see only
residues; the conditioning envelope measures the same 4.3e18 because the
perturbation flips the same last bit. Unlike `u10`, the operands of the
cancellation are not locals: `qflx_tran_veg` and `qflx_evap_veg` are OUT
arguments of the same flat kernel, both agreeing to ordinary ULP on every
step, and against them the 1e-19 is 1e-16. What is missing is the link
from the element to the statement that produced it -- RecastEngine-Pro
#81, where this month is filed as the second measured case. On the other
1388 steps the port's number is the one worth reading: dominant ULP
median 77, p99 3,491, max 61,443; `max_rel` in the 1e-14 class as before.
`tools/h2ocan_scan.py` is the scan of the Fortran dumps behind these
counts.

Until #81 lands, a whole month of a water-limited site is gated on its
derivatives and on its NumPy translation, and its JAX value gate is left
red here.

**Re-gated 2026-09-18 at engine `70d8fe5`, both units.** Every candidate
here is that engine's, regenerated from the same staged tree, and the
runs are the `*.engine-70d8fe5.log` files. Between `9b1a3b7` and
`70d8fe5` the engine landed the whole-step work (RecastEngine-Pro #91,
#92, #94, #98, #99, #103): bare external `dgbsv` bound and ported,
invariant scalars hoisted out of column loops, loop axes taken from the
widest subscript, single-precision routines refused, and every
argument-less framework function a kernel calls (`get_step_size`,
`get_nstep`) recorded as an input instead of answered by a stand-in.
`case/translate_diff.py` saw 93 of 150 port files and 53 of 92 translation
files move; read file by file, every move is one of those rules -- the
`__getattr__` guard on the 14 stub modules, `landunit_varcon`'s constants
inlined, `column_varcon`'s `icol_*` resolved (a `# SKIPPED` line gone),
`sco` hoisted out of the `ci` loop, `pftvarcon`'s CFT count iterating
from the array's own lower bound, the `_f_sqrt` derivative rule in every
runtime header -- and none is a value. The gates agree:

| recording | gate | points | verdict at `70d8fe5` | at the last gate |
|---|---|---|---|---|
| `brazil_sp` noon | NumPy | 44,928 | bit-exact | same |
| `brazil_sp_phs` noon | NumPy | 72,960 | bit-exact | same |
| `brazil_bgc` noon | NumPy | 44,928 | bit-exact | same |
| `brazil_sp` noon (CanopyFluxes) | NumPy | 1,714 | bit-exact | same |
| `brazil_sp` diurnal (CanopyFluxes) | NumPy | 82,192 | bit-exact | same |
| `brazil_sp_phs` noon | JAX value | 72,960 | every point within 23 ULP | same |
| `brazil_sp` noon | JAX value | 44,928 | **red**, 144 dominant ULP, 1.9e-14 | same (#81) |
| `brazil_bgc` noon | JAX value | 44,928 | **red**, 185 dominant ULP, 2.3e-14 | same (#81) |
| `brazil_sp` noon (CanopyFluxes) | JAX value | 1,714 | 1,115 dominant ULP, 4.4e-14, `conditioning` | same |
| `brazil_sp` diurnal (CanopyFluxes) | JAX value | 82,192 | **red**, 246,788 dominant ULP | same (#81) |
| `us_blo_gswp3` July 2004 | JAX value | 2,139,744 | 2,069,656 bit-exact; **red** on `veg_ws__h2ocan` | same (#81) |
| `us_blo_gswp3` July 2004 | JAX derivative | 1,993,920 | every forward-mode derivative finite; 254 differentiated, 49 static | same (48 static) |

The CanopyFluxes recordings had to be made again (`recorded.cf.noon.fw`,
`recorded.cf.diurnal.fw`, `recorded.blo_gswp3.july.fw`; `fw` for
framework inputs): the kernel now takes `elm_time_manager__get_step_size`
as its 328th argument and a replay does not invent a value the dump did
not record. The new dumps differ from the old ones by that one line and
nothing else, so the old recordings stay here as they were gated. The
49th static input is that step size. One thing to know about the
derivative gate: `recast run` places it after the value gate and stops
at the first red verdict, so on a month whose value gate is red it never
runs; the log here is from the verifier called directly on the candidate
(`differential.finite-derivative`, the same code), as the `9b1a3b7` run
was.

### Derivatives

Checked with `recast-elm/case/gradients.py`: forward mode (`jax.jvp`)
against a central finite difference of the bit-exact NumPy version on the
same recording, reverse mode (`jax.grad`) against forward mode.

| kernel | `grad` vs `jvp` | `jvp` vs finite differences | derivatives per patch |
|---|---|---|---|
| `Photosynthesis` (noon) | exact over 88 inputs | 2.1e-7 (relative steps) | d(leaf psn)/d(`flnr`, `slatop`, `leafcn`, `btran`, `dayl_factor`, `cair`, `par`, …), the FvCB signs |
| `PhotosynthesisHydraulicStress` (noon) | exact over 125 inputs | the disagreement is the NumPy anchor's own solver noise, shown by a step sweep (`gradients_phs_step*.log`) | |
| `Photosynthesis` C-N-P (`brazil_bgc` noon) | exact over 94 inputs | 1.7e-6 | d(psn)/d(`leafn`), d(psn)/d(`leafp`) per PFT: +0.13/−24.4/+0.06/+10.0 and +39.6/+123.8/+45.2/+26.9 for the evergreen tree, the deciduous tree, the C4 grass and the crop (`gradients_bgc.log`) |
| `CanopyFluxes` (noon) | exact over 243 inputs | 4e-4 at step 1e-5, except `forc_hgt_t`, where ELM's `temp2 = temp1` equality shortcut makes the model itself non-differentiable | d(GPP, transpiration, vegetation sensible heat)/d(`flnr`, `slatop`, `qe`, `theta_cj`, `dleaf`, `z0mv`, `rootfr`, forcing humidity, …) with the stomatal feedback inside the energy balance: d(`eflx_sh_veg`)/d(`flnr`) = −2766 and d(`fpsn`)/d(`flnr`) = +675 summed over the active patches (`recast-elm/docs/canopyfluxes.md`, `gradients_cf.log`) |

### What the comparison taught us

**ELM reads `fnr` and `act25` for the last patch only.** They are scalar
locals assigned inside the first patch loop (`PhotosynthesisMod.F90:468-472`)
and used in the second (`:558`), so every patch computes with the values of
the last patch in the filter -- the C3 crop when it is active, the C4 grass
when it is not; the same holds for every temperature-response parameter
(`vcmaxha`, `vcmaxhd`, `jmaxha`, `jmaxhd`, `tpuha`, `tpuhd`, `lmrha`,
`lmrhd`, `lmrse`). With the shipped parameter file these are the same for
every PFT, so no default run is affected; a per-PFT perturbation of any of
them moves the wrong PFTs. The derivative found it: the evergreen tree's
photosynthesis has elasticity 0 to its own `act25` and +0.95 to the crop's.

**A patch's converged values are not in the step's last call.** See the
diurnal check above; a reader of the recordings that takes the last call
per step gets stale values for the patches that converged early.

**The kernel's partial derivative is the model's total derivative where
the effect is local, and not where it runs through leaf temperature.** A
sweep of the real model at this point (each parameter ±10 %, 31 days,
121 runs) against the kernel's partials on the recorded day: the
leaf-nitrogen group and the activation energies agree to 2 %; the
high-temperature deactivation parameters (`vcmaxhd`, `jmaxhd`, `tpuhd`)
are amplified 1.5 to 4 times by the loop of stomata, transpiration and leaf
temperature that lives in `CanopyFluxes`, outside this module. The record
is `ilamb_agent`'s `doc/parameter_pipeline.md` and
`diagnostics/gpp/kernel/kernel_vs_model.md`.

### What is not covered

- `nlevcan = 1`: one canopy layer, the default. The multi-layer arms carry
  no code under it.
- Under satellite phenology there are no carbon pools; the BGC column is
  barely vegetated. The C13/C14 fractionation path (`use_c13`) is never
  taken on any case.
- One gridcell, four vegetated patches. `use_fates`, `use_crop`, `use_lch4`
  are all off.
- For the photosynthesis kernels the stomatal feedback is outside: leaf
  temperature, humidity and `btran` are inputs. The `CanopyFluxes` kernel
  closes that loop; above it there is only `elm_driver`'s sequence of
  units. Its own dead arms (`use_fates`, `implicit_stress`) are stubs
  that raise if reached.

### Where the evidence is

`output/evidence/fortran_photosynthesismod/*.json` and
`output/evidence/fortran_canopyfluxesmod/*.json`, one file per gate
verdict as the verifier stored it (the `CanopyFluxes` directory keeps every
cycle, the failed ones included), with the metrics, the oracle's key and
the device for the JAX verdicts. `output/gate_*.log` are the gate runs,
`output/record*.log` the recordings, `output/gradients*.log` the derivative
checks. Each recording directory carries a `RECORDING.md` naming the case,
compiler, window and probes. The two whole-month recordings
(`recorded.ha1_gswp3.july`, `recorded.blo_gswp3.july`) keep their
`RECORDING.md` and gate config here but not their dumps -- 1488 calls are
770 MB each; `recast-elm/case/record.py --case <case>` regenerates them
from the case.

## 2. Where the generated code is, and how it maps to upstream

`output/port-elm/fortran_photosynthesismod/candidate/` holds the module
and its use-closure as the port emitted them (28 JAX modules, 43 NumPy);
`output/translate-elm/fortran_photosynthesismod/candidate/` the NumPy
translation alone. `output/port-elm/fortran_canopyfluxesmod/candidate/`
(54 JAX, 85 NumPy) and `output/translate-elm/fortran_canopyfluxesmod/candidate/`
are the same for `CanopyFluxes`, whose closure contains the photosynthesis
module. Per upstream source file:

| upstream `components/elm/src/**/<Module>.F90` | generated |
|---|---|
| the module | `<module>_numpy.py` (NumPy) and `<module>_jax.py` (JAX) |
| its `parameter` constants | `<module>_constants.py` |
| constants it `use`s from other modules | `<module>_use_constants.py` |
| — | `<module>_jax_runtime.py`: the `_f_*` shims (Fortran intrinsics over `jax.numpy`) |

Module and subroutine names are the Fortran's, lower-cased. Inside a
subroutine:

- Every block of statements carries its origin: a comment like
  `# B004 <- L783-L791` names lines of the staged source, which differs from
  upstream only by preprocessing.
- Array indices are 0-based; a Fortran `x(p,iv)` is `x[p - 1, iv - 1]`.
  Arrays keep the Fortran's dimension order (`order="F"`).
- Derived types: the NumPy version carries them as record objects
  (`veg_vp.flnr`, `photosyns_vars.psnsun_z_patch`). The kernels flatten
  them: `photosynthesis_flat` takes one argument per component the routine
  reads, named `veg_vp__flnr`, `photosyns_vars__psnsun_z_patch`, 120
  arguments in all, and returns the 42 it writes as a tuple; the
  hydraulic-stress kernel takes 159 and returns 50; `PhotosynthesisTotal`
  36 and 11; `canopyfluxes_flat` 327 and 131. Module state the routine
  reads (`elm_varctl`'s flags, `allocationmod__nu_com_leaf_physiology`,
  `timeinfomod__dtime_mod`) is passed the same way; private module state a
  unit writes before it reads (`SoilMoistStressMod`'s `perchroot`) starts
  at its declared default inside the kernel.
- `_SIGNATURES` at the top of each module lists every routine's arguments
  with intent, dtype and dimensions; it is what the verifier and
  `tools/run_call.py` use to build calls.
- Framework calls are stand-ins: `endrun` raises, history and netCDF calls
  are `pass`, module constants keep their values. A patch outside the
  filter is untouched; ELM's `spval` (1e36) marks it in the recordings.
- `veg_vp` is the parameter-file type: every `veg_vp__*` argument is a
  paramfile variable of the same name (`flnr`, `mbbopt`, `vcmaxhd`, …),
  indexed by PFT.

The files are not meant to be edited: a change goes into the engine or the
extension and the code is regenerated and re-verified.

## 3. How to run the generated code

Requirements: Python 3.11 or newer, `numpy`, `scipy`, and `jax` (tested
with jax 0.10.2 on CPU; the runtime enables 64-bit floats). No part of the
translation engine is needed to run or compare.

```bash
pip install numpy scipy jax
python tools/run_call.py examples/brazil_sp_noon_photosynthesis_flat_0033.txt
python tools/run_call.py examples/brazil_sp_noon_canopyfluxes_flat_0001.txt
```

`examples/` holds one recorded call per case and routine (inputs before the
call, outputs after it, one value per line). The runner parses one, picks
the module from the kernel's name, calls the NumPy and the JAX version on
the recorded inputs, and prints how far each output is from the Fortran's:

```
brazil_sp_noon_photosynthesis_flat_0033.txt: photosynthesis_flat fn=4 phase=sun np_=32 -- 120 arguments, 42 outputs
NumPy (the anchor): 40 outputs, 468 values, 0.0 s
  bit-exact outputs: 40/40; max ULP distance 0, max relative difference 0.00e+00
JAX (jitted): 40 outputs, 468 values, 0.9 s
  bit-exact outputs: 19/40; max ULP distance 90, max relative difference 1.08e-14
  furthest outputs:
    photosyns_vars__ap_patch                     90 ULP   1.08e-14 rel
  second call (compiled): 0.00 s
```

The runner reports the plain maximum ULP over every finite value; the 90
ULP on `ap` (the product-limited rate) is a value near zero at a relative
difference of 1e-14, the tail the gate's dominance rule sets aside. On the
four examples the NumPy version is bit-exact on every output; the JAX
version is within 22 ULP (`brazil_bgc`), 13 ULP (hydraulic stress), and
bit-exact on the canopy sums.

Calling it from your own code:

```python
import sys
sys.path.insert(0, "output/port-elm/fortran_photosynthesismod/candidate")
sys.path.insert(0, "tools")

import jax, jax.numpy as jnp, numpy as np
from run_call import parse_dump, arguments
import photosynthesismod_numpy as anchor
import photosynthesismod_jax as kernel

inputs, recorded = parse_dump(open("examples/brazil_sp_noon_photosynthesis_flat_0033.txt").read())
sig = anchor._SIGNATURES["photosynthesis_flat"]
args = arguments(sig, inputs)                        # positional, in sig["args"] order
outputs = [a["name"] for a in sig["args"] if a["intent"] != "IN"]

out = anchor.photosynthesis_flat(*args)              # NumPy: a tuple, one entry per name in `outputs`
out = kernel.photosynthesis_flat(*[jnp.asarray(v) if isinstance(v, np.ndarray) else v for v in args])
```

Integers, logicals and the `phase` string are static under jit: pass
Python scalars, and each distinct combination compiles once (a second or
so for `Photosynthesis`).

Derivatives, in either mode. The leaf photosynthesis of the active patches
against the parameter-file entries, by reverse mode:

```python
names = [a["name"] for a in sig["args"]]
i_flnr, o_psn = names.index("veg_vp__flnr"), outputs.index("photosyns_vars__psnsun_z_patch")
fn = int(inputs["fn"]); patches = [int(p) - 1 for p in np.asarray(inputs["filterp"])[:fn]]

def psn_of(flnr):
    a = list(args); a[i_flnr] = flnr
    return kernel.photosynthesis_flat(*a)[o_psn][patches, 0].sum()

g = jax.grad(psn_of)(jnp.asarray(args[i_flnr]))     # d(sum psn)/d(flnr[pft]), one entry per PFT
```

`jax.grad` agrees with `jax.jvp` exactly on these kernels (the root finders
are fixed-count loops, not `while_loop`); the derivative record is in
section 1. A calibration built on this -- GPP over the diurnal recording,
bounded least squares on the parameter-file entries, the Jacobian's
singular values for what a day of GPP can and cannot identify -- lives in
`ilamb_agent` (`tools/attributionbasedonsourcecode/hypothesis/kernel_calibrate.py`),
because using a kernel to tune is not the recasting's business.

### Reproducing the verification

`recast-elm/case/stage.py`, `record.py`, the two `recast run` recipes and
`case/gradients.py` are the pipeline that produced everything above; the
commands are in `recast-elm/docs/photosynthesis.md` and, for
`CanopyFluxes` (staged with `--entry CanopyFluxesMod --also elm_driver
elm_initializeMod`, probed from `elm_driver`), `recast-elm/docs/canopyfluxes.md`. The three cases are
built from `recast-elm/case/brazil_sp/create.sh` and its siblings
(`docs/local-case.md` is what it took on a laptop). The engine rules the
three units forced (thirty-five of them) were merged into RecastEngine
`main` as PR #34 on 2026-09-06; the generated code here is from that
branch's worktree, and the noon recording re-gated on `main` is bit-exact
again. To copy a fresh run in:

```bash
rsync -a --exclude __pycache__ --exclude staged --exclude '*.f90' --exclude '*.F90' \
    ../../recast-elm/output/translate-elm ../../recast-elm/output/port-elm \
    ../../recast-elm/output/evidence ../../recast-elm/output/recorded* \
    ../../recast-elm/output/fortran_photosynthesismod.plans.json ../../recast-elm/output/*.log output/
```

**Re-gated 2026-09-20 at engine `2da8398`, on the fixed model at both
sites.** RecastEngine-Pro #106 (a companion port carried one flat argument
fewer than the unit's own; the cause was a module-record cache keyed on the
path alone) landed that day; `translate_diff.py` at `2da8398` finds every
candidate here byte-identical to the baseline (151 + 93 files), so the
Photosynthesis and CanopyFluxes verdicts above stand unchanged. The new
gates are on two recordings of ELM with its radiation calendar day fixed
and the towers' own meteorology (recast-elm `case/us_blo_gswp3/NOTES.md`,
"The towers' own weather, and a bug in the model's sun"):
`recorded.blo_fix_tower.july` (US-Blo, July 2004, near-uniform roots, steps
87601-89088) and `recorded.ha1_fix_tower.july` (US-Ha1, July 1995, steps
17521-19008), seven probes each on the whole-step tree, 1488 calls per
probe. Both were recorded twice: the first pair had lost the calendar-day
SourceMod to the recorder's installation (recast-elm PR #2) and is
discarded. Reading each recording run's own July against its spin-up's
turned up a second ELM bypass-mode finding, measured in the same notes:
**a run restarted mid-year reads the bypass forcing one hour earlier than
the continuous run did** (`lnd_import_export.F90`'s `nstep .gt. 3` guard
skips the first index advances at a cold start). The gates below are
kernel-against-recording and unaffected; the recorded model is the
restarted one.

| recording | routine | gate | points | verdict |
|---|---|---|---|---|
| US-Blo July 2004 | CanopyFluxes | NumPy translation | 2,139,744 | bit-exact, every point |
| US-Blo July 2004 | CanopyHydrology | NumPy translation | 2,617,392 | bit-exact |
| US-Blo July 2004 | HydrologyDrainage | NumPy translation | 1,261,824 | bit-exact |
| US-Blo July 2004 | SoilFluxes | NumPy translation | 226,176 | bit-exact |
| US-Blo July 2004 | elm_drv_patch2col | NumPy translation | 333,312 | bit-exact |
| US-Ha1 July 1995 | CanopyFluxes | NumPy translation | 2,276,640 | bit-exact, every point |
| US-Ha1 July 1995 | CanopyHydrology | NumPy translation | 2,638,224 | bit-exact |
| US-Ha1 July 1995 | HydrologyDrainage | NumPy translation | 1,261,824 | bit-exact |
| US-Ha1 July 1995 | SoilFluxes | NumPy translation | 260,400 | bit-exact |
| US-Ha1 July 1995 | elm_drv_patch2col | NumPy translation | 357,120 | bit-exact |
| US-Blo July 2004 | HydrologyNoDrainage | NumPy translation (`38d2a7c`) | 4,577,087 | bit-exact, every point; 2 public helpers declared ungated (compared inside the probed routine) |
| US-Ha1 July 1995 | HydrologyNoDrainage | NumPy translation (`38d2a7c`) | 4,591,967 | bit-exact, every point |
| US-Blo July 2004 | SoilTemperature | NumPy translation (`38d2a7c`) | 1,929,936 | **red**: 3,244 points at up to 1.9e-11 relative (153,728 ULP), the banded solve `_f_dgbsv` against the run's LAPACK (RecastEngine-Pro #109); 1,926,692 bit-exact; 85 public helpers declared ungated |
| US-Ha1 July 1995 | SoilTemperature | NumPy translation (`38d2a7c`) | 1,934,400 | **red**: 2,024 points at up to 1.4e-11 relative, same solve (#109) |
| US-Blo July 2004 | SoilTemperature | NumPy translation (`684aeb7`, PR #110) | 1,929,936 | **toleranced**: the gate names `dgbsv` as stood in for on the candidate side only, every differing point downstream of it, 1,926,692 bit-exact, max_rel 1.9e-11 within the granted `stood_in_rtol` 1e-10 (recast-elm PR #4) |
| US-Ha1 July 1995 | SoilTemperature | NumPy translation (`684aeb7`, PR #110) | 1,934,400 | **toleranced**: same, 1,932,376 bit-exact, max_rel 1.4e-11 within 1e-10 |
| US-Blo July 2004 | CanopyFluxes | JAX value | 2,139,744 | 2,057,060 bit-exact; **red** on `veg_ws__h2ocan`'s zero straddle, 89 of 1488 steps; the other 1399 steps: dominant ULP median 89, p99 7,254, max 6.1e6 (#81) |
| US-Ha1 July 1995 | CanopyFluxes | JAX value | 2,276,640 | 2,133,574 bit-exact; **red** on the same straddle, 58 steps; the other 1430: median 176, p99 31,862, max 565,810 (#81) |
| US-Blo July 2004 | CanopyFluxes | JAX derivative | 1,993,920 | every forward-mode derivative finite; 254 inputs differentiated, 49 static |
| US-Ha1 July 1995 | CanopyFluxes | JAX derivative | 2,130,816 | every forward-mode derivative finite |

Both units first stopped at `static.rwset` on the emitter's lower-bound offset
`(1) - (-nlevsno + 1)`, scored as a read the source does not make
(RecastEngine-Pro #107, fixed in #108 at `38d2a7c`: the source side now
scores a subscript's lower-bound reads per axis, and for directly
subscripted components too). Past it, the bit-exact gate asked for the
public helpers the recording never probed -- ELM exports SoilTemperature's
forty -- which recast-elm's recorder now declares with their reason
(recast-elm PR #3; the `ungated` key in the two units' configs here).

**Re-gated at engine `e3c6717`** (main after RecastEngine-Pro #111, #113
and #112, the three parts of #93). `translate_diff.py` on this engine
(`output/translate_diff.engine-e3c6717.log`): the NumPy translation of
Photosynthesis is byte-identical to the baseline (93 files); the JAX port
moved in 34 files -- 29 `*_jax_runtime.py` shims that gained #111's helper
functions, and five kernels respelled by JAXGEN-1 `share_branch_bodies`,
the one switch #111 turns on by default (a branch body defined once and
called from both the concrete and the traced arm). The recording gates say
the respelling changes no number: the CanopyFluxes JAX value gate on
US-Blo July 2004 gives the same 2,057,060 of 2,139,744 bit-exact and the
same per-step ULP on all 1488 steps as the `38d2a7c` verdict above; the
Photosynthesis port on the diurnal recording, run on `38d2a7c` and on
`e3c6717` back to back (`gate_port-elm_recorded.day1.diurnal.photosynthesismod.engine-*.log`),
gives 349,810 of 379,732 bit-exact, 203 ULP dominant, 2.6e-14 relative on
both, with no step's ULP moved. The baseline candidates under
`output/port-elm/` and `output/translate-elm/` are the `e3c6717` bytes now
(`translate_diff.py --update`).

SoilTemperature's red was the solve, not the translation: the candidate's
`dgbsv` is recast's own reference implementation, in textbook order, and
the recording's is the system LAPACK. RecastEngine-Pro PR #110 (issue #109)
has the transform record what it stood in for and which subprograms reach
it, and the gate judge those apart -- named on the verdict, bit-exact
required everywhere else, and a relative tolerance only where the operator
grants one (`stages.differential.bitexact.stood_in_rtol`). recast-elm PR
#4 grants SoilTemperature 1e-10, one order over the worst measured, with
the reasoning in `conventions.STOOD_IN_RTOL`. The `*.engine-109.log` runs
and the `fortran_soiltemperaturemod.stood_in.json` configs here are those
gates; with them, no unit of the seven-link step is red at the NumPy tier.

The derivative gate is the second stage of `port-elm` and does not run once
the value gate is red, so the `gate_derivative-only_*` runs open the value
gate (`stages.differential.tolerance.ulp_gate` at 1e30, in the
`*.derivative_only.json` configs) to reach it; the value verdict in those
two files is not a verdict. These gates ran on each recording's own
`staged/` copy (the whole-step closure, `staged_step_up2`), whose
CanopyFluxes port differs from the baseline candidate here only in the
companion and type files that closure adds; the baseline stays the
`output/staged` port that `translate_diff.py` checks. The fixed-model
elasticities of the CanopyFluxes kernel at both sites are in recast-elm
(`fits/elasticities_*_fix_tower_engine2da8398.json`, tabulated in the
notes): the temperature-deactivation sensitivities that led under
January's sun collapse, and Harvard Forest's turn negative.

**The seven-link chain on both fixed-model recordings (2026-09-21, engine
`38d2a7c`; `output/chain/`).** All seven whole-step units were re-ported to
JAX from the recordings' staged tree and run as one differentiable month
(recast-elm `case/water_path/`): closed over 1488 steps with no drift at
either site (`h2osoi_liq` within 1.8e-11 of 452 at US-Blo, 2.6e-10 at
US-Ha1; `fpsn` within 8e-11 of 20 and 1e-8 of 26), then differentiated in
reverse through the month (13-16 min per pass). At US-Blo the month's
elasticities equal the CanopyFluxes kernel's partials to the third digit
(theta_cj +1.446 / +1.444, mbbopt +0.605 / +0.603, flnr +0.597 / +0.596)
and smpsc x3 moves July GPP by x1.0014: with BTRAN at 0.99 the soil-water
feedback the chain exists for is inactive, and the site is at the tower
(7.17 against 7.20 +- 0.59) at default parameters. At US-Ha1 the
deciduous patch (PFT 7, `--patch 7`; the chain's default objective on a
two-patch column was the 15 % evergreen patch, and that run is kept as
`*patch1*`) is 10.01 against 11.07: `flnr` x1.19 closes it, `theta_cj` at
its physical limit of 1.0 does 39 %, and `mbbopt`'s month derivative is
negative (-0.45) while its forward at x3 is positive, so that response is
not monotone over the band. Every water parameter's elasticity is zero or
within 0.013 of it at both sites. The reading is in recast-elm's two NOTES
pages (sections dated 2026-09-21).
