#pragma once

// Diagnostics of a car (plan task 8.5, decision D81): what a specification
// makes, told before anything is run with it: the freedoms and constraints of
// its model, its masses, its links' lengths and angles, how its corners move
// and how stiff they are, and how its left and right sides differ. What is
// probably not meant comes as a warning with its code.
//
// Angles and rates are at the design position, the setup's adjustments left
// out, but for the link lengths, which are given with them.

#include <array>
#include <iosfwd>
#include <string>
#include <utility>
#include <vector>

#include "mbd/kernel/validate.hpp"
#include "mbd/vehicle/mass_properties.hpp"
#include "mbd/vehicle/vehicle.hpp"

namespace mbd {

/// A link of a corner: between two of its points.
struct LinkDiagnostics {
    std::string name;       ///< As "tie rod"
    Real length{0.0};       ///< By the hardpoints [m]
    Real setup{0.0};        ///< As set up (AxleShims) [m]
};

/// One corner.
struct CornerDiagnostics {
    std::string name;                     ///< FL, FR, RL or RR
    std::vector<LinkDiagnostics> links;   ///< None for a simple corner
    /// Angles between the parts that turn each other, [rad] from 0 to pi: at 0
    /// or pi the one cannot turn the other (a toggle).
    std::vector<std::pair<std::string, Real>> angles;
    Real motion_ratio{0.0};               ///< The spring unit's shortening per wheel travel
    /// The wheel rate (the tyre load's change per rise of the contact) at
    /// wheel travels of -20, 0 and +20 mm [N/m].
    std::array<Real, 3> wheel_rate{};
    Real sprung_mass{0.0};                ///< mass_report's [kg]
    Real unsprung_mass{0.0};
    /// The sprung mass on the wheel rate in series with the tyre, and the
    /// unsprung mass between both [Hz]; the damping of the first, of critical.
    Real ride_frequency{0.0}, hop_frequency{0.0}, ride_damping{0.0};
    /// The fastest turn of any of the corner's bodies per wheel travel [rad/m]:
    /// it grows without bound near a toggle.
    Real largest_turn{0.0};
};

struct VehicleDiagnostics {
    std::string name;
    kernel::ValidationReport model;   ///< The built model, at rest (kernel::validate)
    int expected_freedoms{0};         ///< By the suspensions and the steering
    MassReport mass;                  ///< At rest
    std::array<CornerDiagnostics, 4> corners;
    /// What differs between the left side and the right one's mirror image,
    /// and by how much (the length of a point's difference [m], a length [m],
    /// a load [N]): hardpoints, adjustments, the loads at rest.
    std::vector<std::pair<std::string, Real>> asymmetry;
    std::vector<std::string> warnings;   ///< Each with its code
};

/// The diagnostics of the car `spec`. Throws what build_vehicle and
/// Vehicle::place throw for a car that cannot be built or does not stand.
[[nodiscard]] VehicleDiagnostics diagnose(const VehicleTemplate& spec);

/// All of it as a table, the warnings first.
std::ostream& operator<<(std::ostream& os, const VehicleDiagnostics& d);

namespace detail {

/// The load the tyre must carry for corner (axle, side) to rest at a wheel
/// travel [m], its spring unit as built in `car`, by virtual work.
Real tyre_load_at(const VehicleTemplate& spec, const Vehicle& car, int axle, int side, Real travel);

/// The wheel rate [N/m] there: the slope of that load against the contact's
/// rise (by five points over 2 mm).
Real wheel_rate_at(const VehicleTemplate& spec, const Vehicle& car, int axle, int side, Real travel);

} // namespace detail

} // namespace mbd
