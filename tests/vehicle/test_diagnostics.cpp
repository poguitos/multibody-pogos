// Task 8.5 (D81): the diagnostics of a car. What they say is checked against
// the built model's own points, against hand calculations, and, for the
// warnings, on cars made wrong on purpose.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "mbd/forces/simple_tyres.hpp"
#include "mbd/vehicle/diagnostics.hpp"
#include "mbd/vehicle/vehicle.hpp"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::StartsWith;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace mbd;

namespace {

const LinkDiagnostics& link(const CornerDiagnostics& c, const std::string& name)
{
    const auto it = std::find_if(c.links.begin(), c.links.end(), [&](const LinkDiagnostics& l) { return l.name == name; });
    REQUIRE(it != c.links.end());
    return *it;
}

Real angle(const CornerDiagnostics& c, const std::string& name)
{
    const auto it = std::find_if(c.angles.begin(), c.angles.end(), [&](const auto& a) { return a.first == name; });
    REQUIRE(it != c.angles.end());
    return it->second;
}

/// The warnings of a code.
std::vector<std::string> with_code(const VehicleDiagnostics& d, const std::string& code)
{
    std::vector<std::string> out;
    for (const std::string& w : d.warnings) {
        if (w.rfind(code, 0) == 0) out.push_back(w);
    }
    return out;
}

VehicleTemplate car(SuspensionType front, SuspensionType rear)
{
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.front_axle.suspension_type = front;
    t.rear_axle.suspension_type = rear;
    return t;
}

} // namespace

TEST_CASE("Diagnostics: every suspension's car has the freedoms it should, and no warnings", "[vehicle][diagnostics]")
{
    // 6 for the chassis, a travel and a spin a wheel: 14; a steering wheel's
    // angle prescribed leaves the pinion with the rack one more, a torque on it
    // two. The equations are all independent. A model without a warning is
    // what a sound car gives: the presets, and one of each suspension.
    struct Case {
        std::string name;
        VehicleTemplate spec;
        int freedoms;
    };
    std::vector<Case> cases{{"sedan", VehicleTemplate::DefaultSedan(), 14},
                            {"sports car", VehicleTemplate::SportsCar(), 14},
                            {"hatchback", VehicleTemplate::FWDHatchback(), 14},
                            {"five-link", car(SuspensionType::DoubleWishbone, SuspensionType::FiveLink), 14},
                            {"trailing arm", car(SuspensionType::McPherson, SuspensionType::TrailingArm), 14},
                            {"solid axle", car(SuspensionType::DoubleWishbone, SuspensionType::SolidAxle), 14}};
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.front_axle.spring_layout = SpringLayout::Pushrod;
    t.front_axle.arb_links.enabled = true;
    t.front_axle.k_arb = 20000.0;
    cases.push_back({"pushrod, bar on links", t, 14});
    t.steering.input = SteeringInput::WheelAngle;
    cases.push_back({"steering wheel", t, 15});
    t.steering.input = SteeringInput::WheelTorque;
    cases.push_back({"steering torque", t, 16});
    for (const Case& c : cases) {
        INFO(c.name);
        const VehicleDiagnostics d = diagnose(c.spec);
        std::ostringstream text;
        text << d;
        INFO(text.str());
        CHECK(d.expected_freedoms == c.freedoms);
        CHECK(d.model.degrees_of_freedom == c.freedoms);
        CHECK(d.model.redundant_equations == 0);
        CHECK(d.warnings.empty());
        CHECK_THAT(d.mass.total_mass, WithinRel(c.spec.total_mass(), 1e-12));
        // A report for a reader: the table has the car's name and every corner.
        CHECK_THAT(text.str(), StartsWith("Diagnostics of " + c.spec.name) && ContainsSubstring("wheel hop frequency"));
    }
}

TEST_CASE("Diagnostics: link lengths and angles are those of the built corner", "[vehicle][diagnostics]")
{
    // Measured between the bodies' points of the assembled car, as set up: the
    // diagnostics' lengths come from the hardpoints and the adjustments alone.
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.front_axle.spring_layout = SpringLayout::Pushrod;
    t.front_axle.shims.camber[0].setup = -0.003;
    t.front_axle.shims.toe[1].setup = 0.002;
    t.front_axle.shims.pushrod[0].setup = 0.004;
    const VehicleDiagnostics d = diagnose(t);
    kernel::System sys;
    const Vehicle built = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    (void)built.assemble(sim);
    const auto on = [&](BodyIndex b, const Vec3& p) {
        const RigidBodyState& s = sim.states()[static_cast<std::size_t>(b)];
        return Vec3(s.p_WB + s.q_WB * p);
    };
    for (std::size_t c = 0; c < 2; ++c) {
        const DwbHardpoints h = t.front_axle.dwb_points(c == 1);
        const Vec3 W = t.front_axle.centre(c == 1);
        const VehicleCorner& k = built.corners[c];
        const CornerDiagnostics& x = d.corners[c];
        const auto upright = [&](const Vec3& p) { return on(k.upright_body, p - W); };
        const auto chassis = [&](const Vec3& p) { return on(built.chassis_body, p); };
        CHECK_THAT(link(x, "upper arm").setup, WithinAbs((chassis(h.uca_pivot) - upright(h.uca_outer)).norm(), 1e-9));
        CHECK_THAT(link(x, "lower arm").setup, WithinAbs((chassis(h.lca_pivot) - upright(h.lca_outer)).norm(), 1e-9));
        CHECK_THAT(link(x, "tie rod").setup, WithinAbs((chassis(h.tierod_inner) - upright(h.tierod_outer)).norm(), 1e-9));
        CHECK_THAT(link(x, "pushrod").setup,
                   WithinAbs((on(k.lca_body, h.pushrod_arm - h.lca_pivot)
                              - on(k.rocker_body, h.rocker_pushrod - h.rocker_pivot)).norm(), 1e-9));
        CHECK_THAT(link(x, "spring unit").length, WithinAbs(0.30, 1e-12));
        // The sports car's front, by hand in its front plane (the points'
        // coordinates): the lower arm from (0.38, 0.25) to (0.70, 0.20), the
        // kingpin from (0.70, 0.20) to (0.68, 0.40).
        CHECK_THAT(link(x, "lower arm").length, WithinAbs(std::hypot(0.32, 0.05), 1e-12));
        CHECK_THAT(angle(x, "lower arm to kingpin"),
                   WithinAbs(std::acos((0.32 * -0.02 + -0.05 * 0.20) / (std::hypot(0.32, 0.05) * std::hypot(0.02, 0.20))), 1e-12));
        // The rocker turns about X: the spring pulls level (along Y) on a lever
        // of (0.03, 0.07) from the pivot.
        CHECK_THAT(angle(x, "spring to rocker"), WithinAbs(std::acos(-0.03 / std::hypot(0.03, 0.07)), 1e-12));
    }
    CHECK_THAT(link(d.corners[0], "upper arm").setup - link(d.corners[0], "upper arm").length, WithinAbs(-0.003, 1e-15));
    CHECK_THAT(link(d.corners[1], "tie rod").setup - link(d.corners[1], "tie rod").length, WithinAbs(0.002, 1e-15));
    CHECK(d.corners[1].links.size() == 5);
}

TEST_CASE("Diagnostics: wheel rates, frequencies and damping, by hand and from energy", "[vehicle][diagnostics]")
{
    // The sedan: simple corners, 350 kg of chassis on each, 40 kg wheels, the
    // Appendix 3 tyre (209651 N/m): in front 25000 N/m and 2000 N s/m,
    //     ride sqrt(25000 x 209651 / 234651 / 350) / 2 pi = 1.27155 Hz,
    //     hop sqrt(234651 / 40) / 2 pi = 12.1898 Hz,
    //     damping 2000 / (2 sqrt(25000 x 350)) = 0.338062.
    const VehicleDiagnostics sedan = diagnose(VehicleTemplate::DefaultSedan());
    CHECK_THAT(sedan.corners[0].sprung_mass, WithinAbs(350.0, 1e-9));
    CHECK_THAT(sedan.corners[0].ride_frequency, WithinRel(std::sqrt(25000.0 * 209651.0 / 234651.0 / 350.0) / (2.0 * pi), 1e-9));
    CHECK_THAT(sedan.corners[0].ride_frequency, WithinAbs(1.2716, 1e-3));
    CHECK_THAT(sedan.corners[0].hop_frequency, WithinRel(std::sqrt(234651.0 / 40.0) / (2.0 * pi), 1e-9));
    CHECK_THAT(sedan.corners[1].ride_damping, WithinRel(2000.0 / (2.0 * std::sqrt(25000.0 * 350.0)), 1e-9));
    CHECK(sedan.corners[2].motion_ratio == 1.0);

    // The wheel rates along the travel, against the corner's energy from
    // positions alone, as in test_simplified.cpp, here away from the design
    // position, on a right corner of its own, and for a solid axle in heave
    // (both wheels together: the energy of two, the rate of one). Allowed 1e-6.
    LinearTyreParams lt;   // no overturning moment at rest
    std::vector<VehicleTemplate> cars{VehicleTemplate::SportsCar(),
                                      car(SuspensionType::McPherson, SuspensionType::SolidAxle)};
    cars[0].front_axle.dwb_right = cars[0].front_axle.dwb.mirrored();
    cars[0].front_axle.dwb_right->spring_arm.y() += 0.05;
    for (VehicleTemplate& t : cars) {
        t.front_axle.tyre_model = t.rear_axle.tyre_model = std::make_shared<LinearTyre>(lt);
        const VehicleDiagnostics d = diagnose(t);
        kernel::System full_sys;
        const Vehicle full = build_vehicle(full_sys, t, ModelOptions::rolling_chassis());
        for (std::size_t c = 0; c < 4; ++c) {
            const AxleConfig& ax = c < 2 ? t.front_axle : t.rear_axle;
            const Real R = lt.free_radius - full.design_tyre_load[c / 2] / lt.vertical_stiffness;
            const Real L0 = full.corners[c].spring->params().free_length;
            for (std::size_t j = 0; j < 3; ++j) {
                const Real z0 = (static_cast<Real>(j) - 1.0) * 0.020, e = 2e-3;
                std::array<Real, 5> V{}, height{};
                for (int i = -2; i <= 2; ++i) {
                    kernel::System sys;
                    const CornerRig rig = build_corner_rig(sys, t, static_cast<int>(c));
                    Kinematics k(sys);
                    REQUIRE(k.solve(50, 1e-13));
                    k.t = z0 + e * i;
                    REQUIRE(k.solve(50, 1e-13));
                    Real energy = 0.0;
                    for (const VehicleCorner& corner : rig.corners) {
                        const auto at = [&](const kernel::Marker& m) {
                            const RigidBodyState b = k.state(m.body);
                            return Vec3(b.p_WB + b.q_WB * m.X_BM.p);
                        };
                        const Real shortened = L0 - (at(corner.spring_end2) - at(corner.spring_end1)).norm();
                        energy += 0.5 * ax.k_spring * shortened * shortened;
                    }
                    for (int b = 1; b < sys.model.nbodies(); ++b) {
                        if (b == rig.chassis_body) continue;
                        const RigidBodyInertia& I = sys.model.inertia[static_cast<std::size_t>(b)];
                        const RigidBodyState s = k.state(b);
                        energy += I.mass * g_accel * (s.p_WB + s.q_WB * I.com_B).z();
                    }
                    const RigidBodyState u = k.state(rig.corners[0].upright_body);
                    const Vec3 centre = u.p_WB + u.q_WB * rig.corners[0].wheel_center_in_upright;
                    const Real lean = (u.q_WB * Vec3::UnitY()).z();
                    V[static_cast<std::size_t>(i + 2)] = energy / static_cast<Real>(rig.corners.size());
                    height[static_cast<std::size_t>(i + 2)] = centre.z() - R * std::sqrt(1.0 - lean * lean);
                }
                const auto d1 = [e](const std::array<Real, 5>& f) { return (f[0] - 8 * f[1] + 8 * f[3] - f[4]) / (12 * e); };
                const auto d2 = [e](const std::array<Real, 5>& f) {
                    return (-f[0] + 16 * f[1] - 30 * f[2] + 16 * f[3] - f[4]) / (12 * e * e);
                };
                const Real F = d1(V) / d1(height);
                const Real rate = (d2(V) - F * d2(height)) / (d1(height) * d1(height));
                INFO(t.name << " corner " << c << " at " << z0 << " m: " << d.corners[c].wheel_rate[j] << " N/m, from the energy "
                            << rate);
                CHECK_THAT(d.corners[c].wheel_rate[j], WithinRel(rate, 1e-6));
            }
        }
    }
}

TEST_CASE("Diagnostics: what is probably not meant is said, with its code", "[vehicle][diagnostics]")
{
    // The example pushrod as it was until task 8.3: a negative wheel rate on
    // both front corners.
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.front_axle.spring_layout = SpringLayout::Pushrod;
    t.front_axle.dwb.rocker_spring.y() -= 0.06;
    t.front_axle.dwb.pushrod_spring_chassis.y() -= 0.06;
    VehicleDiagnostics d = diagnose(t);
    std::vector<std::string> w = with_code(d, "MBD-V014");
    REQUIRE_FALSE(w.empty());
    CHECK_THAT(w.front(), ContainsSubstring("FL: the wheel rate at a travel of") && ContainsSubstring("does not hold the corner"));
    CHECK(std::any_of(w.begin(), w.end(), [](const std::string& s) { return s.find("FR:") != std::string::npos; }));
    CHECK(d.corners[0].wheel_rate[1] < 0.0);

    // A rate that stays positive and falls by more than a tenth in bump: the
    // same rocker on a spring three times as stiff.
    t.front_axle.k_spring = 105000.0;
    d = diagnose(t);
    CHECK(d.corners[0].wheel_rate[2] > 0.0);
    CHECK(d.corners[0].wheel_rate[2] < 0.9 * d.corners[0].wheel_rate[1]);
    w = with_code(d, "MBD-V014");
    REQUIRE_FALSE(w.empty());
    CHECK_THAT(w.front(), ContainsSubstring("FL: the wheel rate falls in bump"));

    // A spring nearly along its lever: the coil-over's chassis point moved so
    // that the unit lies along the lower arm, 5 degrees off, its chassis end
    // above the arm (below it, it would have to pull).
    t = VehicleTemplate::SportsCar();
    const Vec3 along = (t.front_axle.dwb.spring_arm - t.front_axle.dwb.lca_pivot).normalized();
    const Real a = 5.0 * pi / 180.0;
    const Vec3 off(0.0, along.y() * std::cos(a) + along.z() * std::sin(a), -along.y() * std::sin(a) + along.z() * std::cos(a));
    t.front_axle.dwb.spring_chassis = t.front_axle.dwb.spring_arm - 0.3 * off;
    d = diagnose(t);
    CHECK_THAT(angle(d.corners[0], "spring to lower arm"), WithinAbs(a, 1e-12));
    w = with_code(d, "MBD-V016");
    REQUIRE(w.size() >= 2);
    CHECK_THAT(w.front(), ContainsSubstring("FL: spring to lower arm: 5 degrees: near a toggle"));

    // A centre of mass behind the rear axle: the front wheels do not stand.
    t = VehicleTemplate::SportsCar();
    t.chassis.com.x() = -3.1;
    w = with_code(diagnose(t), "MBD-V017");
    REQUIRE_FALSE(w.empty());
    CHECK_THAT(w.front(), ContainsSubstring("FL: carries"));

    // Two of a five-link's links in one line: the same link twice leaves the
    // upright a freedom, and one equation says nothing.
    t = car(SuspensionType::DoubleWishbone, SuspensionType::FiveLink);
    t.rear_axle.five_link.inner[3] = t.rear_axle.five_link.inner[1];
    t.rear_axle.five_link.outer[3] = t.rear_axle.five_link.outer[1];
    std::string fault;
    try {
        d = diagnose(t);
        w = with_code(d, "MBD-V015");
        REQUIRE_FALSE(w.empty());
        CHECK_THAT(w.front(), ContainsSubstring("16 degrees of freedom where its suspensions and its steering give 14"));
    } catch (const MbdError& e) {
        fault = e.what();
    }
    // The builder may refuse it first: such a corner's motion is not determined.
    if (!fault.empty()) CHECK_THAT(fault, StartsWith("MBD-V003"));
}

TEST_CASE("Diagnostics: the left and the right side compared", "[vehicle][diagnostics]")
{
    // A car that is its own mirror image differs in nothing.
    CHECK(diagnose(VehicleTemplate::SportsCar()).asymmetry.empty());
    // A right table that is the mirror image differs in nothing either.
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.front_axle.dwb_right = t.front_axle.dwb.mirrored();
    CHECK(diagnose(t).asymmetry.empty());
    // One point 2 mm off, a shim, a driver on the left: each is there, with
    // its size, and nothing else but what follows from them (the loads).
    t.front_axle.dwb_right->tierod_outer += Vec3(0.0, 0.0, 0.002);
    t.rear_axle.shims.spring_seat[1].setup = 0.001;
    t.chassis.lumped_masses = {{"driver", 75.0, Vec3(-1.4, 0.36, 0.4), Mat3::Zero()}};
    const VehicleDiagnostics d = diagnose(t);
    std::ostringstream text;
    text << d;
    INFO(text.str());
    const auto of = [&](const std::string& name) {
        for (const auto& a : d.asymmetry) {
            if (a.first.rfind(name, 0) == 0) return a.second;
        }
        return Real(-1.0);
    };
    CHECK_THAT(of("front_axle.dwb_right.tierod_outer"), WithinAbs(0.002, 1e-12));
    CHECK_THAT(of("rear_axle.shims.spring_seat"), WithinAbs(0.001, 1e-15));
    // The centre of mass across, in the chassis's axes: 75 x 0.36 over the
    // whole mass, the rest being mirror images, to the wheels' own motion at
    // rest (millimetres of 170 kg: 1e-4 m allowed).
    CHECK_THAT(of("centre of mass off the centre line"), WithinAbs(75.0 * 0.36 / t.total_mass(), 1e-4));
    CHECK(of("front_axle: the tyres' loads at rest") > 10.0);
    CHECK(of("rear_axle: the tyres' loads at rest") > 10.0);
    CHECK(d.asymmetry.size() == 5);
    CHECK(d.warnings.empty());
}
