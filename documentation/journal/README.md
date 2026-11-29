# The development record

This folder is the project's lab notebook. Its purpose is to keep, while the
work is fresh, everything a long account of the project will need: what was
done and in what order, why one way was chosen over the others, what went
wrong and how it was noticed, and the numbers, with how they were measured.
Git keeps *what* changed and the master plan keeps *which* tasks are done;
neither keeps the reasoning, the alternatives or the dead ends. A book or a
thesis about the project is written from this record.

## What goes where

| Record | Holds | Feeds |
|---|---|---|
| `documentation/journal/` (this folder) | One entry per task, group of tasks or session, in the order they happened | The story of the development: how, in what order, what went wrong |
| `documentation/decisions.md` | Every design decision: context, alternatives, choice, consequences | Why the program is built the way it is |
| `documentation/journal/data/` | The raw measurements behind the numbers in the entries, each with the command that produced it | Tables and figures, which can be redrawn |
| `documentation/book/` | The book's outline, kept current, and its bibliography | The structure of the final text |
| `documentation/Master_plan.md` | Tasks, their "done when" conditions and a short result | The plan and its progress |
| `docs/` | How the program works now | The technical chapters |

## Rules

1. **An entry closes every task**, in the commit that finishes the task, so the
   record always matches the code. Small tasks done together share an entry.
2. **Every phase ends with a retrospective entry**: what the phase achieved
   against its goal, what took longer than expected and why, what to do
   differently.
3. **A decision is recorded when it is taken**, in `documentation/decisions.md`,
   and the journal entry refers to it by number.
4. **A number comes with its measurement**: the command, the machine state
   that matters (for timings: which core, as `docs/performance.md`
   explains), and the raw output in `data/`.
5. **Write down what went wrong.** A defect found, a wrong hypothesis, a
   measurement that misled: these are the most useful parts of the record
   and the first to be forgotten.
6. **Say where the content comes from.** Entries written at the time say so;
   entries reconstructed later say from what (commits, the plan, session
   notes), and mark what only the author can complete.
7. **The book outline is updated** when an entry adds a topic worth a section.

Entries follow [TEMPLATE.md](TEMPLATE.md). File names start with the date the
work began, `YYYY-MM-DD_short-title.md`.

## Index

| Dates | Entry | Plan | Commits | Written |
|---|---|---|---|---|
| Dec 2025 to Sep 2026 | [Before the review](2025-12-07_before-the-review.md) | | `11bfdd3` to `859243e` | Reconstructed 5 Oct 2026; to be completed by the author |
| 2 Oct 2026 | [The review](2026-10-02_review.md) | Findings F1 to F21, decisions D1 to D8 | `859243e`, `37950f8` | Reconstructed 5 Oct 2026 |
| 2 to 3 Oct 2026 | [Phase 0: secure the work, make builds safe](2026-10-02_phase-0.md) | 0.1 to 0.7 | `d811521`, `38534c1` | Reconstructed 5 Oct 2026 |
| 3 Oct 2026 | [Phase 1: fix the core defects and prove it](2026-10-03_phase-1.md) | 1.1 to 1.9 | `d811521` to `4c59a64`, tag `v0.2.0` | Reconstructed 5 Oct 2026 |
| 3 Oct 2026 | [Phase 2: the kinematics kernel](2026-10-03_phase-2-kernel.md) | 2.1 to 2.4 | `cbab561` | Reconstructed 5 Oct 2026 |
| 4 Oct 2026 | [Phase 2: constraints and the constrained solve](2026-10-04_phase-2-constraints.md) | 2.5, 2.6 | `d33a128` | Reconstructed 5 Oct 2026 |
| 4 Oct 2026 | [Phase 2: the simulator, and the vehicles on the kernel](2026-10-04_phase-2-simulator-and-vehicles.md) | 2.7 | `24faade` | Reconstructed 5 Oct 2026 |
| 5 Oct 2026 | [Phase 2: the legacy core goes, one library, checks](2026-10-05_phase-2-library-and-checks.md) | 2.7b, 2.8, 2.9 | `860b264`, `32f2075`, `253e788` | At the time |
| 5 Oct 2026 | [Phase 2: performance and allocations](2026-10-05_phase-2-performance.md) | 2.10 | `9472d8d` | At the time |
| 5 Oct 2026 | [Phase 2 retrospective, and how the record is kept](2026-10-05_phase-2-retrospective.md) | Phase 2 gate, tag `v0.3.0` | `9472d8d`, `49b96bc` | At the time |
| 5 Oct 2026 | [Help folder and message codes](2026-10-05_help-and-message-codes.md) | H.1, H.2 | `47315ba` | At the time |
| 5 Oct 2026 | [Phase 3: prescribed motion and kinematic analysis](2026-10-05_phase-3-prescribed-motion-and-kinematics.md) | 3.2, 3.6 | `30e6f08` | At the time |
| 5 Oct 2026 | [Phase 3: the force library](2026-10-05_phase-3-force-library.md) | 3.1 | `e1e3863` | At the time |
| 5 Oct 2026 | [Phase 3: output requests](2026-10-05_phase-3-outputs.md) | 3.3 | `8243549` | At the time |
| 13 Oct 2026 | [Phase 3: initial-condition assembly](2026-10-13_phase-3-assembly.md) | 3.4, D25 | `961ca83` | At the time |
| 13 Oct 2026 | [Phase 3: static equilibrium](2026-10-13_phase-3-statics.md) | 3.5, D26 | `bbc110e` | At the time |
| 13 Oct 2026 | [Phase 3: linearisation](2026-10-13_phase-3-linearization.md) | 3.7, D27 | `bbb3864` | At the time |
| 13 Oct 2026 | [Phase 3: simple contact](2026-10-13_phase-3-contact.md) | 3.8, D28 | `5463d17` | At the time |
| 13 Oct 2026 | [Phase 3: events](2026-10-13_phase-3-events.md) | 3.9, D29 | `536cd2d` | At the time |
| 13 Oct 2026 | [Debugging aids: describe, state dump, step trace](2026-10-13_debugging-aids.md) | H.4 | `598e517` | At the time |
| 13 Oct 2026 | [The troubleshooting guide](2026-10-13_troubleshooting-guide.md) | H.3 | `ba4ece4` | At the time |
| 13 Oct 2026 | [The API reference in CI](2026-10-13_api-reference.md) | H.5 | `5a2e38f`, `9be974a`, `f811714` | At the time |
| 13 Oct 2026 | [Phase 3 retrospective](2026-10-13_phase-3-retrospective.md) | Phase 3 gate, tag `v0.4.0` | `49b96bc` to `4a3a757` | At the time |
| 14 Oct 2026 | [Phase 4: the integrator interface and state elements](2026-10-14_phase-4-state-elements.md) | 4.1, D30 | `aa8876c` | At the time |
| 14 Oct 2026 | [Phase 4: the Dormand-Prince pair](2026-10-14_phase-4-dormand-prince.md) | 4.2, D31 | `b70e614` | At the time |
| 14 Oct 2026 | [Phase 4: generalised-alpha](2026-10-14_phase-4-generalized-alpha.md) | 4.3, D32 | `d8a2c0c` | At the time |
| 14-16 Oct 2026 | [Phase 4: SDIRK4, its order on stiff bushings, and Radau IIA](2026-10-16_phase-4-sdirk4-radau.md) | 4.4, D33, D34 | `052f2d9` | At the time; 14 Oct reconstructed |
| 16 Oct 2026 | [Phase 4: the fixed-cost step for real time](2026-10-16_phase-4-linearly-implicit-euler.md) | 4.5, D35 | `b74a2c5` | At the time |
| 17 Oct 2026 | [Phase 4: multirate RK4 for the fast states](2026-10-17_phase-4-multirate.md) | 4.6, D36 | `08099dd` | At the time |
| 17 Oct 2026 | [Phase 4: constraints per integrator](2026-10-17_phase-4-constraints-per-integrator.md) | 4.7, D37 | `8ed4c6c` | At the time |
| 18 Oct 2026 | [Phase 4: the inertia's velocity products implicit in the Euler steps](2026-10-18_phase-4-implicit-inertia.md) | 4.7's open end, D38 | `576df64` | At the time |
| 18-19 Oct 2026 | [Phase 4: the mass matrix factorized along the tree](2026-10-19_phase-4-sparse-solve.md) | 4.8, D39 | `953f48b` | At the time |
| 19 Oct 2026 | [Phase 4: the integrators verified](2026-10-19_phase-4-integrators-verified.md) | 4.9, D40, D41 | `acf05c6` | At the time |
| 19 Oct 2026 | [Phase 4 retrospective](2026-10-19_phase-4-retrospective.md) | Phase 4 gate, tag `v0.5.0`; H.6 for Phase 4 | `aa8876c` to this entry | At the time |
| 20 Oct 2026 | [Phase 3's how-to guides](2026-10-20_phase-3-howto-guides.md) | H.6 for Phase 3 | `4d8d677` | At the time |
| 20 Oct 2026 | [Ideas from external sources](2026-10-20_external-sources.md) | D42 (plan amended) | `318295c` | At the time |
| 20 Oct 2026 | [The working rules in the repository](2026-10-20_working-rules-in-repository.md) | H.7 (D42) | see git log | At the time |
| 20 Oct 2026 | [Phase 5: analytic cases and manufactured trajectories](2026-10-20_phase-5-analytic-cases.md) | 5.1, D43 | `8dd6919` | At the time |
| 20 Oct 2026 | [Phase 5: the IFToMM benchmarks, singular positions, and contradictory constraints named](2026-10-20_phase-5-iftomm-benchmarks.md) | 5.2, D44 | `cc76a14`, then see git log | At the time |
| 7 Nov 2026 | [Phase 5: comparison with independent codes (Pinocchio and Project Chrono)](2026-11-07_phase-5-independent-code.md) | 5.3, D46 | see git log | At the time |
| 7 Nov 2026 | [Phase 5: the HMMWV benchmark, and a static solver that lost soft directions](2026-11-07_phase-5-hmmwv-benchmark.md) | 5.4, D47, D48 | see git log | At the time |
| 9 Nov 2026 | [Phase 5: the regression harness, its tolerance measured, and mutation tests](2026-11-09_phase-5-regression-harness.md) | 5.5, D49 | see git log | At the time |
| 9 Nov 2026 | [Phase 5: the validation report, version 1](2026-11-09_phase-5-validation-report.md) | 5.6 | see git log | At the time |
| 9 Nov 2026 | [The nightly's first runs: a search that stopped short by chance, and a bound set from one sample](2026-11-09_nightly-first-runs.md) | Phase 5 gate, D50 | `93464db`, then see git log | At the time |
| 9 Nov 2026 | [Phase 5 retrospective](2026-11-09_phase-5-retrospective.md) | Phase 5 gate; H.6 for Phase 5 | see git log | At the time |
| 9 Nov 2026 | [Ideas from external sources, second review: suspension kinematics, validation, target cascading](2026-11-09_external-sources-second-review.md) | D51 (plan amended) | see git log | At the time |
| 9 Nov 2026 | [Phase 6: the Python interface (bindings)](2026-11-09_phase-6-bindings.md) | 6.1, D52 | `668b992`, `72980ee`, then see git log | At the time |
| 10 Nov 2026 | [Phase 6: packaging (pip install -e .)](2026-11-10_phase-6-packaging.md) | 6.2, D53 | `f583c86` to `6522fd7`, then see git log | At the time |
| 10 Nov 2026 | [Phase 6: the interface tuned with the author](2026-11-10_phase-6-tuning.md) | after 6.2, D54 | see git log | At the time |
| 10 Nov 2026 | [Phase 6: the author's first install](2026-11-10_phase-6-first-install.md) | after 6.2, D53 (amended) | see git log | At the time |
| 10 Nov 2026 | [Phase 6: parity tests](2026-11-10_phase-6-parity.md) | 6.3, D55 | see git log | At the time |
| 10 Nov 2026 | [Phase 6: files](2026-11-10_phase-6-files.md) | 6.4, D56 | see git log | At the time |
| 12 Nov 2026 | [Phase 6: viewing](2026-11-12_phase-6-viewing.md) | 6.5, D57 | see git log | At the time |
| 12 Nov 2026 | [Phase 6: examples](2026-11-12_phase-6-examples.md) | 6.6, D58 | see git log | At the time |
| 13 Nov 2026 | [Phase 6: Rerun's viewer inside notebooks](2026-11-13_phase-6-notebook-viewer.md) | Phase 6 gate, D59 | see git log | At the time |
| 13 Nov 2026 | [Phase 6 retrospective](2026-11-13_phase-6-retrospective.md) | Phase 6 gate; H.6 for Phase 6 | see git log | At the time |
| 15 Nov 2026 | [Phase 7: the vehicle layer in ISO 8855 axes](2026-11-15_phase-7-axes.md) | 7.1, F11, D60 | `d9f9466`, then see git log | At the time |
| 24 Nov 2026 | [Phase 7: the road](2026-11-24_phase-7-road.md) | 7.2, D61 | see git log | At the time |
| 25 Nov 2026 | [Phase 7: the wheel and its contact](2026-11-25_phase-7-wheel.md) | 7.3, F6, F8, D4, D62 | see git log | At the time |
| 25 Nov 2026 | [Phase 7: the tyre](2026-11-25_phase-7-tyre.md) | 7.4, F7, D63, D64 | `0e5515a`, then see git log | At the time |
| 26 Nov 2026 | [Phase 7: the simple tyres](2026-11-26_phase-7-simple-tyres.md) | 7.5, D65 | see git log | At the time |
| 26 Nov 2026 | [Phase 7: the suspensions](2026-11-26_phase-7-suspensions.md) | 7.6, F9, F10, D66, D67 | `7de111b`, then see git log | At the time |
| 27 Nov 2026 | [Phase 7: the steering](2026-11-27_phase-7-steering.md) | 7.7, F9, F10, D68 | `e84b194` | At the time |
| 27 Nov 2026 | [Phase 7: the powertrain](2026-11-27_phase-7-powertrain.md) | 7.8, F6, D69 | see git log | At the time |
| 27 Nov 2026 | [Phase 7: the brakes](2026-11-27_phase-7-brakes.md) | 7.9, F5, F6, D70 | see git log | At the time |
| 27 Nov 2026 | [Phase 7: the aerodynamic element](2026-11-27_phase-7-aerodynamics.md) | 7.10, F12, D71 | see git log | At the time |
| 27 Nov 2026 | [Phase 7: mass properties](2026-11-27_phase-7-mass-properties.md) | 7.11, F9, D72 | see git log | At the time |
| 27 Nov 2026 | [Phase 7: subsystem tests](2026-11-27_phase-7-subsystem-tests.md) | 7.12, D73 | see git log | At the time |
| 27 Nov 2026 | [Phase 7 retrospective](2026-11-27_phase-7-retrospective.md) | Phase 7 gate; H.6 for Phase 7 | see git log | At the time |
| 28 Nov 2026 | [Phase 8: the vehicle data model, part 1](2026-11-28_phase-8-data-model.md) | 8.1, D74 | see git log | At the time |
| 28 Nov 2026 | [Phase 8: the vehicle data model, part 2](2026-11-28_phase-8-parameters.md) | 8.1, D75 | see git log | At the time |
| 29 Nov 2026 | [Phase 8: vehicle files](2026-11-29_phase-8-vehicle-files.md) | 8.2, D76 | see git log | At the time |
| 29 Nov 2026 | [Phase 8: the builder, part 1](2026-11-29_phase-8-builder-placement.md) | 8.3 (part 1), D77 | see git log | At the time |
| 29 Nov 2026 | [Phase 8: the builder, part 2](2026-11-29_phase-8-builder-vehicle.md) | 8.3 (part 2), D78, F16 | see git log | At the time |
| 29 Nov 2026 | [Phase 8: the builder, part 3](2026-11-29_phase-8-builder-fidelity.md) | 8.3 (part 3), D79 | see git log | At the time |
| 29 Nov 2026 | [Phase 8: the setup procedure](2026-11-29_phase-8-setup.md) | 8.4, D80, D51 | see git log | At the time |
| 29 Nov 2026 | [Phase 8: diagnostics](2026-11-29_phase-8-diagnostics.md) | 8.5, D81 | see git log | At the time |
| 29 Nov 2026 | [Phase 8: reference cars](2026-11-29_phase-8-reference-cars.md) | 8.6, D82 | see git log | At the time |
| 29 Nov 2026 | [Phase 8: the Python front end](2026-11-29_phase-8-python-front-end.md) | 8.7, D83 | see git log | At the time |
| 29 Nov 2026 | [Phase 8 retrospective](2026-11-29_phase-8-retrospective.md) | Phase 8, H.6 | see git log | At the time |
