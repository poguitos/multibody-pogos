# Conventions

One page for everything that must be the same everywhere: units, frames, signs and names. When code and this page disagree, one of them is a bug.

## Units

SI throughout: metres, kilograms, seconds, radians, newtons. Angles in degrees appear only at the boundary (input files, plots) and are converted with `deg2rad` and `rad2deg`.

## Frames and transforms

- `W` is the world frame. A body frame is named after its body.
- `X_AB` is the transform that takes coordinates in frame `B` to coordinates in frame `A`: `x_A = X_AB * x_B`. Its translation `X_AB.p` is the origin of `B` expressed in `A`, and its rotation `X_AB.q` rotates vectors from `B` to `A`.
- Transforms compose right to left: `X_AC = X_AB * X_BC`.
- Quaternions are Hamilton quaternions (Eigen's default). The constructor is `Quat(w, x, y, z)`.
- `Transform3` stores a quaternion and a translation. Rotation matrices are derived from it on request.

## Bodies

- Body 0 is ground: identity pose, zero velocity, never integrated.
- Bodies are stored in topological order. A body's parent always has a smaller index.
- `RigidBodyState` holds, for body frame `B`:
  - `p_WB`: origin of `B` in world coordinates;
  - `q_WB`: orientation of `B`;
  - `v_WB`: velocity of the origin of `B`, in world coordinates;
  - `w_WB`: angular velocity of `B`, in world coordinates.
- `RigidBodyInertia` holds the mass, the centre of mass `com_B` in the body frame, and the inertia tensor about the centre of mass, in body axes.
- `RigidBodyForces` holds a force `f_W` applied at the **body origin** and a torque `tau_W` **about the body origin**, both in world coordinates. A force acting at another point contributes its moment about the origin to `tau_W`.

## Joints

A joint connects a parent body to a child body and supplies the generalized coordinates of the child.

- Each joint has two fixed frames: `X_PJ` (joint frame in the parent body) and `X_CJ` (joint frame in the child body). The motion across the joint is `X_J(q)`, and the child pose is `X_PC = X_PJ * X_J(q) * X_CJ^-1`.
- The joint axis is the local Z axis of the joint frame. A joint about another direction is obtained by rotating `X_PJ` and `X_CJ`.
- Coordinates `q` and velocities `v` need not have the same size (a quaternion has four coordinates for three velocities); `q_dot = G(q) v`.
- Velocities are **body-fixed**: the motion subspace `S(q)` maps `v` to the velocity of the child-side joint frame relative to the parent-side one, as a six-vector `[angular; linear]` **expressed in the child-side joint frame**. `c(q, v)` is the time derivative of `S` times `v`, in the same frame.

| Joint | Coordinates | Velocities |
|---|---|---|
| Revolute | angle about joint Z | its rate |
| Prismatic | displacement along joint Z | its rate |
| Universal | angle about joint Z, then angle about the rotated X | their rates |
| Cylindrical | angle about and displacement along joint Z | their rates |
| Planar | x and y in the parent-side joint frame, then angle about Z | their rates |
| Spherical | unit quaternion, stored `(x, y, z, w)` | angular velocity in the child-side joint frame |
| Free | translation in the parent-side joint frame, then unit quaternion | angular velocity, then velocity of the frame's origin, both in the child-side joint frame |
| Fixed | none | none |

[kernel.md](kernel.md) gives `X_J`, `S` and `c` for each joint.

## Constraints

A constraint closes a loop that the joint tree cannot represent. It acts between markers, frames fixed on bodies (body 0 for the ground).

- `phi(q, t)` is the position-level residual, zero when satisfied.
- `J` is its Jacobian with respect to the generalized velocities: `d(phi)/dt = J v - nu` with `nu = -d(phi)/dt` at fixed `q`.
- `gamma = -(dJ/dt) v - d2(phi)/dt2` at fixed `q`, so that the accelerations satisfy `J v_dot = gamma`.
- The equations of one constraint must be independent. A constraint that removes two degrees of freedom has two equations, not three of rank two.

Spatial vectors are ordered `[angular; linear]` everywhere (decision D1).

## World axes and vehicle axes

**ISO 8855** (decided on 2 October 2026, D3; the vehicle layer moved to it by task 7.1, D60).

| | World and vehicle axes |
|---|---|
| X | forward |
| Y | left |
| Z | up |
| Gravity | along −Z |

The core (joints, constraints, dynamics, integration) assumes no axes: it takes gravity as a vector, `(0, 0, −9.81)` by default. The vehicle layer's axes are decided in one place, `mbd/vehicle/axes.hpp`: the builders set gravity from `iso_gravity()`. The tyres take the ground from a road (`mbd/forces/road.hpp`, task 7.2, D61), whose heights are along Z and which gives its own normal and friction at each point; the aerodynamics, which measure ride height above flat ground unless given a road (task 7.10, D71), are given `ground_up(gravity)`, the unit vector against gravity. No element assumes a world axis is up. The vehicle's own up is its chassis's Z axis (the anti-roll bar measures wheel travel along it).

**The vehicle frame** (task 8.1, D74): these axes, with the origin on the
ground below the middle of the front axle at the design ride height. The
chassis body's frame is the vehicle frame, and every point of a vehicle (its
hardpoints, centres of mass, lumped masses, aerodynamic points) is given in
it. Hardpoints are given for a left corner (Y outboard); the right side
mirrors Y unless the axle gives a right table.

Before task 7.1 the vehicle layer used X forward, Y up and called +Z "left", which with Y up is geometrically the right: the mirror image of the car its labels described. The move kept every label (left stays left) and so changed no result read through them; the comparison is in the journal (Phase 7, axes).

Signs in the ISO 8855 frame, as the code uses them:

- Steering angle, yaw angle and yaw rate are positive counter-clockwise seen from above, that is, for a left turn.
- Lateral acceleration is positive to the left.
- Roll is positive when the right side goes down. Pitch is positive nose down.
- A wheel is a body on a spin joint about its Y axis, its origin at the axle centre (task 7.3, D62, `mbd/vehicle/wheel.hpp`): a forward roll is a positive rotation about Y. Toe and camber are read from the upright it turns on, never from the wheel.
- The tyre's contact frame has X along the intersection of the wheel plane with the road, Z along the road normal, Y to the left. The contact point is found from the wheel plane and the road (the wheel circle's lowest point along the road's normal, brought onto the road's tangent plane), not fixed in the wheel: turning the wheel about its axle does not move it.
- Longitudinal slip is positive under traction. Since task 7.4 (D63, D64) the tyre is the Magic Formula of a .tir file, in ISO's W axes: the slip angle is `alpha = atan(v_y / |v_x|)`, with `v_y` the lateral velocity of the contact point to the left, positive when the contact moves to the left; a car tyre's cornering stiffness is then negative, and a positive slip angle produces a negative (rightward) lateral force, against the slide. The inclination is positive when the wheel's top leans to the right. A tyre mounted on the other side of the car than its file's TYRESIDE is mirrored (`docs/tyres.md`). (Before 7.4 the simple tyre took `alpha = -atan(v_y / |v_x|)`, Pacejka's sign, so that a positive slip angle gave a leftward force; `mbd/forces/pacejka.hpp` and the bicycle model keep that convention.)
- Camber is positive when the top of the wheel leans outward from the car. `extract_camber` and `extract_toe` return the angle toward +Y (the left) whatever the side: for a right wheel, ISO camber is the negative of `extract_camber`, and positive toe is toe-in.

## Naming in code

- Types are `PascalCase`, functions and variables are `snake_case`, constants start with `k`.
- A quantity carries its frames in its name: `p_WB`, `R_WJ`, `X_PJ`.
- Joints of the tree are joint models, `kernel::*JointModel`. Loop closures derive from `kernel::ConstraintModel` and are named after the relation they hold (`PointCoincidence`, `Distance`, `JointDriver`); the closures of whole joints are made by functions named `*_closure`.

## Decisions on record

| # | Decision | Status |
|---|---|---|
| D1 | One kinematics kernel based on spatial vectors | Adopted, Phase 2 |
| D2 | Quaternion coordinates for free and spherical joints | Adopted, Phase 2 |
| D3 | ISO 8855 axes | Decided 2 Oct 2026; the vehicle layer moved by task 7.1 (D60) |
| D4 | Wheels as rotating bodies with a spin joint | Done, task 7.3 (D62) |
| D5 | Compiled library instead of header-only | Done, task 2.8 |
| D6 | CFD by coupling to OpenFOAM | **Decided 2 Oct 2026.** A CFD solver written from scratch is a stated goal for later, tracked as task 11.12 |
| D7 | Real-time target | **Decided 2 Oct 2026.** Both: Windows soft real time first, then Linux hard real time |
| D8 | JSON model files, Python scripting, CasADi and IPOPT for optimal control | Adopted |
