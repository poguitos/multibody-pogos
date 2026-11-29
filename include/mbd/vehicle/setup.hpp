#pragma once

// Setting a car up (plan task 8.4, decisions D80 and D51): its ride heights,
// its corner weights, its toe and its camber, by the adjustments its hardware
// has (AxleShims, mbd/vehicle/vehicle_template.hpp).
//
//   - A car's targets are in its specification (SetupTargets) and its file.
//     solve_setup gives the same car with its adjustments found, and a report.
//     build_vehicle builds what it is given and never solves.
//   - The car is set up as on a setup pad: at rest, its steering clamped
//     straight ahead, its tyres free to slide on their contacts (slip
//     plates), its anti-roll bars disconnected; afterwards the bars' links are
//     adjusted so that the bars carry nothing.
//   - The adjustments change lengths in the model's constraints, and the
//     model's own assembly and statics find the car that has them (D51):
//     never a rigid rotation of an upright.
//
// Signs: toe is positive when a wheel points towards the car's centre line
// (toe-in) and camber when its top leans away from it, on both sides.

#include <array>
#include <iosfwd>
#include <string>
#include <utility>
#include <vector>

#include "mbd/kernel/simulator.hpp"
#include "mbd/vehicle/vehicle.hpp"

namespace mbd {

/// A car as it stands, measured.
struct SetupState {
    /// Heights of the ride height points above the road under them [m].
    Real ride_height_front{0.0}, ride_height_rear{0.0};
    /// The chassis to the road's plane [rad]: roll positive left side up,
    /// pitch positive nose down (ISO 8855).
    Real roll{0.0}, pitch{0.0};
    /// Each tyre's load (FL, FR, RL, RR) [N].
    std::array<Real, 4> load{};
    /// The share of the weight on the front left and the rear right tyre.
    Real cross_weight{0.0};
    /// Each wheel's toe and camber (signs above), the toe from the chassis's X
    /// axis in the road's plane, the camber from the road's normal [rad].
    std::array<Real, 4> toe{}, camber{};
    /// Each spring unit's length [m] and spring force [N].
    std::array<Real, 4> spring_length{}, spring_force{};
};

/// The car in the simulator's present state (after Vehicle::place, or
/// Vehicle::assemble to look at the corners before any force acts: the loads
/// and spring forces are then those of that pose, not of rest).
[[nodiscard]] SetupState measure_setup(kernel::Simulator& sim, const Vehicle& car);

/// One target and how it was met.
struct SetupResult {
    std::string name;        ///< As its path: "setup.ride_height_front"
    std::string unit;
    Real target{0.0}, value{0.0};
};

/// What solve_setup did.
struct SetupReport {
    SetupState before;       ///< The car as it stood with the adjustments it was given
    SetupState after;
    std::vector<SetupResult> targets;
    /// The adjustments that were free and what they were set to: the path of
    /// the stack's setup thickness, and its change from the design [m]. The
    /// bars' neutral positions are among them.
    std::vector<std::pair<std::string, Real>> adjustments;
    int iterations{0};       ///< Newton iterations
    int settled{0};          ///< How many times the car was settled by statics
};

/// The targets and the adjustments as a table, with the car before and after.
std::ostream& operator<<(std::ostream& os, const SetupReport& report);

/// The car `spec` with its adjustments found so that it stands on level ground
/// with its targets (SetupTargets), by Newton's method on the settled car:
/// the heights within 1e-6 m, the loads within 0.01 N, the angles within
/// 1e-7 rad. Where the targets leave adjustments free (two ride heights and a
/// roll, four spring seats), the least change is taken.
///
/// Throws MBD-V013 for a target that the car has no adjustment for, targets
/// that depend on each other, and targets that are not met (the message says
/// which and by how much). Without targets the car comes back as it was.
[[nodiscard]] VehicleTemplate solve_setup(const VehicleTemplate& spec, SetupReport* report = nullptr);

} // namespace mbd
