// Task 8.4 (D80, D51): setting a car up. The adjustments are lengths in the
// model: the checks of them are of lengths measured on the assembled car, and
// of closed forms where the geometry has one. The targets are checked on the
// car built of the result, with every part it has, by the test's own
// measurements, as it is placed and after two seconds of simulation.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "mbd/forces/simple_tyres.hpp"
#include "mbd/io/vehicle_file.hpp"
#include "mbd/vehicle/setup.hpp"
#include "mbd/vehicle/vehicle.hpp"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::StartsWith;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace mbd;

namespace {

constexpr Real deg = pi / 180.0;

std::string error_of(const std::function<void()>& f)
{
    try {
        f();
    } catch (const MbdError& e) {
        return e.what();
    }
    return "no error";
}

Vec3 on(const kernel::Simulator& sim, BodyIndex b, const Vec3& p)
{
    const RigidBodyState& s = sim.states()[static_cast<std::size_t>(b)];
    return s.p_WB + s.q_WB * p;
}

/// The test's own measurements, from points of the wheels and the chassis: a
/// wheel's foremost, rearmost, highest and lowest points on a circle of 0.3 m
/// about its centre.
struct Seen {
    Real front{0.0}, rear{0.0}, roll{0.0};
    std::array<Real, 4> load{}, toe{}, camber{};
};

Seen look(kernel::Simulator& sim, const Vehicle& car, const Vec3& front_point, const Vec3& rear_point)
{
    (void)sim.acceleration(sim.q, sim.v, sim.time);
    Seen s;
    const BodyIndex ch = car.chassis_body;
    s.front = on(sim, ch, front_point).z();
    s.rear = on(sim, ch, rear_point).z();
    // Level when two points a metre apart across the car are: the left one's
    // height above the right one's.
    s.roll = std::asin((on(sim, ch, Vec3(0.0, 0.5, 0.0)) - on(sim, ch, Vec3(0.0, -0.5, 0.0))).z());
    for (std::size_t c = 0; c < 4; ++c) {
        s.load[c] = car.corners[c].tire->get_vertical_force();
        const BodyIndex u = car.corners[c].upright_body;
        const Vec3 centre = on(sim, u, car.corners[c].wheel_center_in_upright);
        const Real outward = c % 2 == 0 ? 1.0 : -1.0;
        // The rim's points: the wheel's plane is across its axis.
        const Vec3 axis = (on(sim, u, Vec3::UnitY()) - on(sim, u, Vec3::Zero())).normalized();
        const Vec3 level = axis.cross(Vec3::UnitZ()).normalized();   // forward, level, in the plane
        const Vec3 up = level.cross(axis).normalized();
        const Vec3 fore = centre + 0.3 * level, aft = centre - 0.3 * level;
        const Vec3 top = centre + 0.3 * up, bottom = centre - 0.3 * up;
        // Toe-in: the fore point nearer the centre line than the aft one, seen
        // from above, against the chassis's X.
        const Vec3 x = on(sim, ch, Vec3::UnitX()) - on(sim, ch, Vec3::Zero());
        const Real heading = std::atan2(x.y(), x.x());
        const Vec3 d = fore - aft;
        const Real across = -std::sin(heading) * d.x() + std::cos(heading) * d.y();
        s.toe[c] = -outward * std::asin(across / std::hypot(d.x(), d.y()));
        // Camber: the top further out than the bottom.
        const Vec3 e = top - bottom;
        const Real out = std::sin(heading) * -e.x() + std::cos(heading) * e.y();
        s.camber[c] = outward * std::asin(out / e.norm());
    }
    return s;
}

struct Car {
    std::string name;
    VehicleTemplate spec;
};

/// A car of every linkage, each with a full sheet of targets.
std::vector<Car> cars()
{
    std::vector<Car> out;
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.setup.front_point = Vec3(0.05, 0.0, 0.07);
    t.setup.rear_point = Vec3(-2.65, 0.0, 0.09);
    t.setup.ride_height_front = 0.060;
    t.setup.ride_height_rear = 0.085;
    t.setup.cross_weight = 0.505;
    t.setup.camber_front = -2.5 * deg;
    t.setup.camber_rear = -1.5 * deg;
    t.setup.toe_front = -0.1 * deg;
    t.setup.toe_rear = 0.15 * deg;
    t.chassis.lumped_masses = {{"driver", 75.0, Vec3(-1.4, 0.36, 0.4), Mat3::Zero()}};
    t.front_axle.k_arb = 20000.0;
    out.push_back({"double wishbones, a driver on the left, a bar", t});

    t = VehicleTemplate::SportsCar();
    t.front_axle.spring_layout = SpringLayout::Pushrod;
    t.front_axle.arb_links.enabled = true;
    t.front_axle.k_arb = 30000.0;
    t.rear_axle.suspension_type = SuspensionType::FiveLink;
    t.chassis.lumped_masses = {{"driver", 75.0, Vec3(-1.4, 0.36, 0.4), Mat3::Zero()}};
    t.setup.adjuster_front = RideHeightAdjuster::Pushrod;
    t.setup.ride_height_front = -0.008;
    t.setup.ride_height_rear = 0.004;
    t.setup.cross_weight = 0.50;
    t.setup.camber_front = -3.0 * deg;
    t.setup.camber_front_right = -2.0 * deg;
    t.setup.toe_front = 0.1 * deg;
    t.setup.camber_rear = -1.0 * deg;
    t.setup.toe_rear = 0.2 * deg;
    out.push_back({"pushrod and a bar on links, five-link, unlike cambers", t});

    t = VehicleTemplate::FWDHatchback();
    t.rear_axle.suspension_type = SuspensionType::TrailingArm;
    t.setup.ride_height_front = -0.012;
    t.setup.ride_height_rear = -0.015;
    t.setup.roll = 0.2 * deg;
    t.setup.camber_front = -1.0 * deg;
    t.setup.toe_front = 0.05 * deg;
    out.push_back({"McPherson, trailing arm, rolled", t});

    t = VehicleTemplate::SportsCar();
    t.rear_axle.suspension_type = SuspensionType::SolidAxle;
    t.setup.ride_height_front = 0.010;
    t.setup.ride_height_rear = 0.010;
    t.setup.cross_weight = 0.49;
    t.setup.toe_front = 0.1 * deg;
    out.push_back({"double wishbone, solid axle", t});

    t = VehicleTemplate::DefaultSedan();
    t.setup.ride_height_front = 0.020;
    t.setup.ride_height_rear = -0.005;
    t.setup.cross_weight = 0.52;
    out.push_back({"simple corners", t});
    return out;
}

} // namespace

TEST_CASE("Setup: the assembled car has the lengths its shims give, its installed coordinates held", "[vehicle][setup]")
{
    // Every length of every corner measured between the points of the
    // assembled bodies: the changed ones the design's and the change, the
    // others the design's, to the assembly's tolerance (1e-10 m; allowed 1e-9).
    // A rigid rotation of the upright would have moved its joints off these.
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.front_axle.spring_layout = SpringLayout::Pushrod;
    t.front_axle.shims.camber = {{ShimStack{0.004, 0.001}, ShimStack{0.004, 0.0065}}};
    t.front_axle.shims.toe = {{ShimStack{0.0, 0.0015}, ShimStack{0.0, -0.001}}};
    t.front_axle.shims.pushrod = {{ShimStack{0.010, 0.013}, ShimStack{0.010, 0.008}}};
    t.rear_axle.suspension_type = SuspensionType::FiveLink;
    t.rear_axle.shims.camber = {{ShimStack{0.0, -0.002}, ShimStack{0.0, 0.003}}};
    t.rear_axle.shims.toe = {{ShimStack{0.0, 0.001}, ShimStack{0.0, 0.0}}};
    kernel::System sys;
    const Vehicle car = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    car.put_at_design(sim);
    const Vec3 origin = on(sim, car.chassis_body, Vec3::Zero());
    const Quat pose = sim.states()[static_cast<std::size_t>(car.chassis_body)].q_WB;
    const kernel::AssemblyReport r = car.assemble(sim);
    CHECK(r.smallest_correction);
    // The chassis is where the design has it.
    CHECK(on(sim, car.chassis_body, Vec3::Zero()) == origin);
    CHECK(sim.states()[static_cast<std::size_t>(car.chassis_body)].q_WB.coeffs() == pose.coeffs());
    for (std::size_t c = 0; c < 4; ++c) {
        const bool right = c % 2 == 1;
        const std::size_t s = right ? 1 : 0;
        const AxleConfig& ax = c < 2 ? t.front_axle : t.rear_axle;
        const VehicleCorner& k = car.corners[c];
        const Vec3 W = ax.centre(right);
        INFO("corner " << c);
        const auto chassis_point = [&](const Vec3& p) { return on(sim, car.chassis_body, p); };
        const auto upright_point = [&](const Vec3& p) { return on(sim, k.upright_body, p - W); };
        if (c < 2) {
            const DwbHardpoints h = ax.dwb_points(right);
            const auto length = [&](const Vec3& a, const Vec3& b) { return (a - b).norm(); };
            // The upper arm, from its pivot to the upright's ball joint.
            CHECK_THAT(length(chassis_point(h.uca_pivot), upright_point(h.uca_outer)),
                       WithinAbs((h.uca_outer - h.uca_pivot).norm() + ax.shims.camber[s].change(), 1e-9));
            CHECK_THAT(length(chassis_point(h.lca_pivot), upright_point(h.lca_outer)),
                       WithinAbs((h.lca_outer - h.lca_pivot).norm(), 1e-9));
            CHECK_THAT(length(chassis_point(h.tierod_inner), upright_point(h.tierod_outer)),
                       WithinAbs((h.tierod_outer - h.tierod_inner).norm() + ax.shims.toe[s].change(), 1e-9));
            // The pushrod, from the lower arm to the rocker; the spring unit,
            // from the rocker to the chassis, the installed coordinate, has
            // its length, so the rocker has not turned.
            CHECK_THAT(length(on(sim, k.lca_body, h.pushrod_arm - h.lca_pivot),
                              on(sim, k.rocker_body, h.rocker_pushrod - h.rocker_pivot)),
                       WithinAbs((h.pushrod_arm - h.rocker_pushrod).norm() + ax.shims.pushrod[s].change(), 1e-9));
            CHECK_THAT(length(on(sim, k.rocker_body, h.rocker_spring - h.rocker_pivot), chassis_point(h.pushrod_spring_chassis)),
                       WithinAbs((h.rocker_spring - h.pushrod_spring_chassis).norm(), 1e-9));
            // The lower arm did turn: the pushrod's length moved the wheel.
            CHECK(std::abs((upright_point(W) - chassis_point(W)).z()) > 1e-3);
        } else {
            const FiveLinkHardpoints h = ax.five_link_points(right);
            for (std::size_t i = 0; i < 5; ++i) {
                const Real change = i == 2 || i == 3 ? ax.shims.camber[s].change() : i == 4 ? ax.shims.toe[s].change() : 0.0;
                CHECK_THAT((chassis_point(h.inner[i]) - upright_point(h.outer[i])).norm(),
                           WithinAbs((h.inner[i] - h.outer[i]).norm() + change, 1e-9));
            }
            // Its spring unit's length is the installed coordinate.
            CHECK_THAT((chassis_point(h.spring_chassis) - upright_point(h.spring_upright)).norm(),
                       WithinAbs((h.spring_chassis - h.spring_upright).norm(), 1e-9));
        }
    }
}

TEST_CASE("Setup: a camber shim's angle on a planar double wishbone, and a camber plate's", "[vehicle][setup]")
{
    // A front-view mechanism: the arms turn about X, every ball joint is in
    // the wheel centre's front plane, and the tie rod lies beside the lower
    // arm (its points the arm's moved along X), so that with the lower arm
    // held the upright turns about the line through its lower ball joint B and
    // the tie rod's end, along X: a rotation in the plane. The upper ball joint
    // is at a distance h from B and L + s from the upper pivot P. In the
    // triangle P, B, C (d = |PB|): the angle at B is
    //     beta(s) = acos((d^2 + h^2 - (L + s)^2) / (2 d h)),
    // and the camber turns by beta(s) - beta(0), the top outward for s > 0. To
    // the assembly's tolerance over h: 1e-10 / 0.2; allowed 1e-9 rad.
    VehicleTemplate t = VehicleTemplate::SportsCar();
    for (AxleConfig* ax : {&t.front_axle, &t.rear_axle}) {
        ax->dwb.tierod_inner = ax->dwb.lca_pivot + Vec3(0.10, 0.0, 0.0);
        ax->dwb.tierod_outer = ax->dwb.lca_outer + Vec3(0.10, 0.0, 0.0);
    }
    const Real shim = -0.006;
    t.front_axle.shims.camber = {{ShimStack{0.010, 0.010 + shim}, ShimStack{0.010, 0.010 + shim}}};
    kernel::System sys;
    const Vehicle car = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    (void)car.assemble(sim);
    const DwbHardpoints& h = t.front_axle.dwb;
    const Real L = (h.uca_outer - h.uca_pivot).norm(), hh = (h.uca_outer - h.lca_outer).norm();
    const Real d = (h.uca_pivot - h.lca_outer).norm();
    const auto beta = [&](Real s) { return std::acos((d * d + hh * hh - (L + s) * (L + s)) / (2.0 * d * hh)); };
    const Real expected = beta(shim) - beta(0.0);
    const Quat ch = sim.states()[static_cast<std::size_t>(car.chassis_body)].q_WB;
    for (std::size_t c = 0; c < 2; ++c) {
        // The wheel's axis in the chassis's axes: it points left; leaning out
        // (the top outward) it points down on the left, up on the right.
        const Vec3 axis = ch.conjugate() * (sim.states()[static_cast<std::size_t>(car.corners[c].upright_body)].q_WB * Vec3::UnitY());
        const Real camber = (c == 0 ? -1.0 : 1.0) * std::asin(axis.z());
        INFO("camber " << camber / deg << " deg, by hand " << expected / deg);
        CHECK_THAT(camber, WithinAbs(expected, 1e-9));
        CHECK(std::abs(axis.x()) < 1e-9);   // no toe
    }
    CHECK(expected < -1.0 * deg);   // the top comes in
    // measure_setup in the same pose says the same (the chassis's pitch, about
    // 8e-4 rad, changes it by less than 1e-8).
    CHECK_THAT(measure_setup(sim, car).camber[0], WithinAbs(expected, 1e-7));

    // A camber plate moves the McPherson's top mount outward by s: the strut's
    // line, fixed in the upright, must pass through it. Measured: the mount's
    // distance from the line through the upright's strut points is zero, the
    // mount the design's moved by s (mirrored on the right), the arm's length
    // unchanged.
    VehicleTemplate m = VehicleTemplate::FWDHatchback();
    m.front_axle.shims.camber = {{ShimStack{0.0, -0.012}, ShimStack{0.0, -0.012}}};
    kernel::System msys;
    const Vehicle mc = build_vehicle(msys, m, ModelOptions::rolling_chassis());
    kernel::Simulator msim(msys);
    (void)mc.assemble(msim);
    for (std::size_t c = 0; c < 2; ++c) {
        const bool right = c == 1;
        const McPhersonHardpoints p = m.front_axle.mcpherson_points(right);
        const Vec3 W = m.front_axle.centre(right);
        const Vec3 mount = on(msim, mc.chassis_body, p.strut_top + Vec3(0.0, right ? 0.012 : -0.012, 0.0));
        const Vec3 a = on(msim, mc.corners[c].upright_body, p.strut_lower - W);
        const Vec3 b = on(msim, mc.corners[c].upright_body, p.strut_top - W);
        const Vec3 line = (b - a).normalized();
        CHECK(((mount - a) - (mount - a).dot(line) * line).norm() < 1e-9);
        CHECK_THAT((on(msim, mc.chassis_body, p.lca_pivot) - on(msim, mc.corners[c].upright_body, p.lca_outer - W)).norm(),
                   WithinAbs((p.lca_pivot - p.lca_outer).norm(), 1e-9));
        CHECK(measure_setup(msim, mc).camber[c] < -1.0 * deg);
    }
}

TEST_CASE("Setup: spring seats on simple corners, by hand", "[vehicle][setup]")
{
    // The sedan on tyres without side force, with a driver: its chassis set
    // level, its ride heights +20 mm in front and behind, so level all along,
    // and a cross weight of 0.52. Level, it stands on four loads found by
    // statics alone: W_f and W_r from the centre of mass along the car, W_l
    // from it across (all four contacts 0.8 m from the centre line), and the
    // cross weight: with FL + FR = W_f, RL + RR = W_r, FL + RL = W_l, FL + RR
    // = C,
    //     RR = (W_r + C - W_l) / 2, FL = C - RR, FR = W_f - FL, RL = W_r - RR.
    // Each wheel's centre is then at R - F / k_t, its mount at 0.02 m + the
    // mount's height in the vehicle frame, and its spring of length mount -
    // centre carries F - 40 g: the seat by hand is (F - 40 g) / k + length -
    // the free length. Newton's tolerances: 1e-6 m of height, 0.01 N of load
    // (4e-7 m of spring); allowed 5e-6 m.
    VehicleTemplate t = VehicleTemplate::DefaultSedan();
    LinearTyreParams lt;
    lt.rolling_resistance = 0.0;
    t.front_axle.tyre_model = t.rear_axle.tyre_model = std::make_shared<LinearTyre>(lt);
    t.chassis.lumped_masses = {{"driver", 80.0, Vec3(-1.5, 0.36, 0.45), Mat3::Zero()}};
    t.setup.ride_height_front = 0.020;
    t.setup.ride_height_rear = 0.020;
    t.setup.cross_weight = 0.52;
    SetupReport report;
    const VehicleTemplate s = solve_setup(t, &report);

    kernel::System design_sys;
    const Vehicle design = build_vehicle(design_sys, t, ModelOptions::rolling_chassis());
    const Real W = (1400.0 + 80.0 + 160.0) * g_accel;
    const Real x = (1400.0 * 1.35 + 80.0 * 1.5 + 80.0 * 2.7) / (1400.0 + 80.0 + 160.0);   // behind the front axle
    const Real Wr = W * x / 2.7, Wf = W - Wr;
    const Real Wl = 0.5 * W + 80.0 * g_accel * 0.36 / 1.6;
    const Real C = 0.52 * W;
    const Real RR = 0.5 * (Wr + C - Wl), FL = C - RR, FR = Wf - FL, RL = Wr - RR;
    const std::array<Real, 4> load{{FL, FR, RL, RR}};
    for (std::size_t c = 0; c < 4; ++c) {
        const AxleConfig& ax = c < 2 ? t.front_axle : t.rear_axle;
        const Real mount = 0.30 + design.corners[c].design_spring_length;   // vehicle frame
        const Real centre = lt.free_radius - load[c] / lt.vertical_stiffness;
        const Real length = 0.020 + mount - centre;
        const Real seat = (load[c] - 40.0 * g_accel) / ax.k_spring + length - ax.spring_rest_length;
        const Real found = (c < 2 ? s.front_axle : s.rear_axle).shims.spring_seat[c % 2].change();
        INFO("corner " << c << ": load " << report.after.load[c] << " N, by hand " << load[c] << "; seat " << 1000.0 * found
                       << " mm, by hand " << 1000.0 * seat);
        CHECK_THAT(report.after.load[c], WithinAbs(load[c], 0.1));
        CHECK_THAT(found, WithinAbs(seat, 5e-6));
    }
    CHECK_THAT(report.after.roll, WithinAbs(0.0, 1e-7));
    CHECK(report.adjustments.size() == 4);
}

TEST_CASE("Setup: the targets are met to 0.1 mm and 1 N, on the car built of the result", "[vehicle][setup]")
{
    // The plan's "done when". Each car set up, the result built with every
    // part it has, placed, and measured by the test's own points: the heights
    // within 0.1 mm of their targets (the solver's tolerance is 1e-6 m), the
    // cross weight within 1 N, the angles within 1e-5 rad. Then two seconds of
    // simulation, the tyres with their lag: the car stays (its heights within
    // 0.1 mm, its loads within 1 N of where it was placed). The drive is idle
    // and the bars carry nothing.
    for (const Car& c : cars()) {
        INFO(c.name);
        SetupReport report;
        const VehicleTemplate s = solve_setup(c.spec, &report);
        std::ostringstream table;
        table << report;
        INFO(table.str());
        const SetupTargets& u = c.spec.setup;
        const auto point = [&](const std::optional<Vec3>& given, const AxleConfig& ax) {
            return given ? *given : Vec3(ax.wheel_centre.x(), 0.0, 0.0);
        };
        const Vec3 front = point(u.front_point, c.spec.front_axle), rear = point(u.rear_point, c.spec.rear_axle);
        ModelOptions o;
        o.drive = DriveModel::None;   // an idling converter would push
        o.aerodynamics = true;
        kernel::System sys;
        Vehicle car = build_vehicle(sys, s, o);
        kernel::Simulator sim(sys);
        car.connect(sim);
        car.place(sim);
        sim.initialize();
        const Seen placed = look(sim, car, front, rear);
        if (u.ride_height_front) CHECK_THAT(placed.front, WithinAbs(*u.ride_height_front, 1e-4));
        if (u.ride_height_rear) CHECK_THAT(placed.rear, WithinAbs(*u.ride_height_rear, 1e-4));
        CHECK_THAT(placed.roll, WithinAbs(u.roll.value_or(0.0), 1e-5));
        const Real total = placed.load[0] + placed.load[1] + placed.load[2] + placed.load[3];
        CHECK_THAT(total, WithinAbs(s.total_mass() * g_accel, 0.1));
        if (u.cross_weight) CHECK_THAT(placed.load[0] + placed.load[3], WithinAbs(*u.cross_weight * total, 1.0));
        const std::array<std::optional<Real>, 4> camber{
            {u.camber_front, u.camber_front_right ? u.camber_front_right : u.camber_front, u.camber_rear,
             u.camber_rear_right ? u.camber_rear_right : u.camber_rear}};
        const std::array<std::optional<Real>, 4> toe{{u.toe_front, u.toe_front_right ? u.toe_front_right : u.toe_front,
                                                      u.toe_rear, u.toe_rear_right ? u.toe_rear_right : u.toe_rear}};
        for (std::size_t i = 0; i < 4; ++i) {
            INFO("wheel " << i);
            if (camber[i]) CHECK_THAT(placed.camber[i], WithinAbs(*camber[i], 1e-5));
            if (toe[i]) CHECK_THAT(placed.toe[i], WithinAbs(*toe[i], 1e-5));
            // What the report says is what the test sees.
            CHECK_THAT(report.after.load[i], WithinAbs(placed.load[i], 1.0));
            CHECK_THAT(report.after.camber[i], WithinAbs(placed.camber[i], 1e-5));
            CHECK_THAT(report.after.toe[i], WithinAbs(placed.toe[i], 1e-5));
        }
        // The bars carry nothing.
        for (std::size_t a = 0; a < 2; ++a) {
            if (car.anti_roll_bar[a] != nullptr) {
                std::vector<RigidBodyForces> f(sim.states().size());
                car.anti_roll_bar[a]->apply(sim.states(), f);
                CHECK(f[static_cast<std::size_t>(car.upright(static_cast<int>(2 * a)))].f_W.norm() < 0.1);
            }
            if (car.arb_torsion[a] != nullptr) {
                std::vector<RigidBodyForces> f(sim.states().size());
                car.arb_torsion[a]->apply(sim.states(), f);
                CHECK(f[static_cast<std::size_t>(car.corners[2 * a].arb_half_body)].tau_W.norm() < 0.1);
            }
        }
        sim.run(2.0, 5e-4);
        const Seen later = look(sim, car, front, rear);
        INFO("after 2 s: front " << 1000.0 * (later.front - placed.front) << " mm, rear "
                                 << 1000.0 * (later.rear - placed.rear) << " mm");
        CHECK_THAT(later.front, WithinAbs(placed.front, 1e-4));
        CHECK_THAT(later.rear, WithinAbs(placed.rear, 1e-4));
        for (std::size_t i = 0; i < 4; ++i) CHECK_THAT(later.load[i], WithinAbs(placed.load[i], 1.0));
    }
}

TEST_CASE("Setup: a car with a steering wheel is set up with its steering clamped", "[vehicle][setup]")
{
    // The targets are met with the rack clamped, and the car is built with
    // what steers it. Placed with its steering wheel held at 0 (WheelAngle),
    // the rack moves only as the column's compliance lets it; with a torque of
    // 0 on the wheel (WheelTorque), hands off, until the tyres' loads on the
    // two sides balance on their kingpins. The car is its own mirror image but
    // for a driver on the left, 75 kg at 0.36 m: the rack's force is small, and
    // the toe changes by less than 0.02 degrees in the first case and 0.2 in
    // the second, the sum of the two front wheels' (the toe proper, which a
    // rack's travel does not change but to second order) by less than 0.02 in
    // both.
    VehicleTemplate t = cars()[0].spec;
    const VehicleTemplate rack = solve_setup(t);
    for (const SteeringInput input : {SteeringInput::WheelAngle, SteeringInput::WheelTorque}) {
        t.steering.input = input;
        SetupReport report;
        const VehicleTemplate s = solve_setup(t, &report);
        CHECK(s.steering.input == input);
        CHECK(s.front_axle.shims.toe[0].setup == rack.front_axle.shims.toe[0].setup);
        CHECK(s.front_axle.k_arb == 20000.0);
        kernel::System sys;
        const Vehicle car = build_vehicle(sys, s, ModelOptions::rolling_chassis());
        kernel::Simulator sim(sys);
        car.place(sim);
        const SetupState m = measure_setup(sim, car);
        INFO((input == SteeringInput::WheelAngle ? "angle" : "torque") << ": toe " << m.toe[0] / deg << ", " << m.toe[1] / deg
                                                                        << " deg");
        CHECK_THAT(m.ride_height_front, WithinAbs(0.060, 1e-4));
        CHECK_THAT(m.ride_height_rear, WithinAbs(0.085, 1e-4));
        CHECK_THAT(m.toe[0], WithinAbs(-0.1 * deg, (input == SteeringInput::WheelAngle ? 0.02 : 0.2) * deg));
        CHECK_THAT(m.toe[0] + m.toe[1], WithinAbs(-0.2 * deg, 0.02 * deg));
    }
}

TEST_CASE("Setup: the least change, the pushrods, and a car without targets", "[vehicle][setup]")
{
    // Without targets the car comes back as it was, its state measured.
    SetupReport report;
    const VehicleTemplate plain = VehicleTemplate::SportsCar();
    CHECK(io::vehicle_to_json(solve_setup(plain, &report)) == io::vehicle_to_json(plain));
    CHECK(report.targets.empty());
    CHECK_THAT(report.after.load[0] + report.after.load[1] + report.after.load[2] + report.after.load[3],
               WithinAbs(plain.total_mass() * g_accel, 0.01));

    // Two ride heights on a car that is its own mirror image: four seats for
    // three targets. The least change is the one that is its own mirror image
    // too: left and right alike, to the differences' error (allowed 1e-8 m),
    // and so the cross weight stays a half.
    VehicleTemplate t = plain;
    t.setup.ride_height_front = 0.010;
    t.setup.ride_height_rear = -0.010;
    const VehicleTemplate s = solve_setup(t, &report);
    CHECK(report.targets.size() == 3);
    CHECK_THAT(s.front_axle.shims.spring_seat[0].change(), WithinAbs(s.front_axle.shims.spring_seat[1].change(), 1e-8));
    CHECK_THAT(s.rear_axle.shims.spring_seat[0].change(), WithinAbs(s.rear_axle.shims.spring_seat[1].change(), 1e-8));
    CHECK(s.front_axle.shims.spring_seat[0].change() > 0.005);
    CHECK(s.rear_axle.shims.spring_seat[0].change() < -0.005);
    CHECK_THAT(report.after.cross_weight, WithinAbs(0.5, 1e-9));
    CHECK_FALSE(s.front_axle.shims.camber[0].change() != 0.0);

    // By the pushrods the seats stay, and the springs are as they were: a
    // pushrod raises the car without loading its spring (the front loads
    // change by less than the pitch moves the weight: 20 mm over 2.7 m of a
    // centre of mass at most 0.2 m above the axles, 1.5e-3 of them, and the
    // rocker's ratio at the new wheel travel by a few per cent; allowed 5 %).
    VehicleTemplate p = plain;
    p.front_axle.spring_layout = SpringLayout::Pushrod;
    p.setup.adjuster_front = RideHeightAdjuster::Pushrod;
    p.setup.ride_height_front = 0.010;
    p.setup.ride_height_rear = -0.010;
    const VehicleTemplate r = solve_setup(p, &report);
    CHECK(r.front_axle.shims.spring_seat[0].change() == 0.0);
    CHECK(r.front_axle.shims.pushrod[0].change() != 0.0);
    CHECK(r.rear_axle.shims.spring_seat[0].change() != 0.0);
    CHECK_THAT(report.after.spring_force[0], WithinRel(report.before.spring_force[0], 0.05));

    // Set up again from where it is, nothing moves: no iteration is needed.
    SetupReport again;
    const VehicleTemplate twice = solve_setup(s, &again);
    CHECK(again.iterations == 0);
    CHECK(twice.front_axle.shims.spring_seat[0].setup == s.front_axle.shims.spring_seat[0].setup);
}

TEST_CASE("Setup: targets and adjustments in a file, and a simpler model of the car set up", "[vehicle][setup]")
{
    const VehicleTemplate t = cars()[0].spec;
    const VehicleTemplate s = solve_setup(t);
    const std::string text = io::vehicle_to_json(s);
    CHECK_THAT(text, ContainsSubstring("\"setup\": {"));
    CHECK_THAT(text, ContainsSubstring("\"cross_weight\": 0.505"));
    const VehicleTemplate read = io::vehicle_from_json(text);
    CHECK(io::vehicle_to_json(read) == text);
    std::array<SetupState, 3> m;
    for (std::size_t k = 0; k < 3; ++k) {
        ModelOptions o = ModelOptions::rolling_chassis();
        if (k == 2) o.suspension = {{SuspensionModel::Simple, SuspensionModel::Simple}};
        kernel::System sys;
        const Vehicle car = build_vehicle(sys, k == 0 ? s : read, o);
        kernel::Simulator sim(sys);
        car.place(sim);
        m[k] = measure_setup(sim, car);
    }
    CHECK(m[0].load == m[1].load);
    CHECK(m[0].ride_height_front == m[1].ride_height_front);
    // The simple car's corners carry what the full car's do with the chassis
    // where it is, so it stands where the full car stands, but for the
    // contacts that the linkage and the camber have moved: the camber's 0.31 m
    // x sin(2.5 deg) = 13 mm across is the same on both sides and moves no
    // load but by the cross weight's: 13 mm of 1.56 m of track of the 50 N that
    // the sides differ by on an axle, under a newton; the travel's 2 mm less. A
    // newton over a wheel rate of 30 kN/m is 0.03 mm. Allowed 0.1 mm, 1e-4 rad
    // and 3 N of 3800.
    INFO("front " << 1000.0 * (m[2].ride_height_front - m[0].ride_height_front) << " mm, rear "
                  << 1000.0 * (m[2].ride_height_rear - m[0].ride_height_rear) << " mm, roll " << m[2].roll - m[0].roll);
    CHECK_THAT(m[2].ride_height_front, WithinAbs(m[0].ride_height_front, 1e-4));
    CHECK_THAT(m[2].ride_height_rear, WithinAbs(m[0].ride_height_rear, 1e-4));
    CHECK_THAT(m[2].roll, WithinAbs(m[0].roll, 1e-4));
    for (std::size_t c = 0; c < 4; ++c) {
        INFO("corner " << c << ": " << m[0].load[c] << " N, simple " << m[2].load[c]);
        CHECK_THAT(m[2].load[c], WithinAbs(m[0].load[c], 3.0));
    }
}

TEST_CASE("Setup: what cannot be is refused, and says what", "[vehicle][setup]")
{
    const auto fault = [](const VehicleTemplate& t) { return error_of([&] { (void)solve_setup(t); }); };
    // Targets without an adjustment.
    VehicleTemplate t = VehicleTemplate::FWDHatchback();
    t.rear_axle.suspension_type = SuspensionType::TrailingArm;
    t.setup.camber_rear = -0.02;
    CHECK_THAT(fault(t), StartsWith("MBD-V013: solve_setup: setup.camber_rear: the rear axle's suspension has no adjustment"));
    t = VehicleTemplate::DefaultSedan();
    t.setup.toe_front = 0.001;
    CHECK_THAT(fault(t), StartsWith("MBD-V013: solve_setup: setup.toe_front"));
    t = VehicleTemplate::SportsCar();
    t.setup.ride_height_front = 0.01;
    t.setup.adjuster_rear = RideHeightAdjuster::Pushrod;
    CHECK_THAT(fault(t), StartsWith("MBD-V013: solve_setup: setup.adjuster_rear asks for the pushrods"));
    // Targets that depend on each other: the same point twice.
    t = VehicleTemplate::SportsCar();
    t.setup.front_point = t.setup.rear_point = Vec3(-1.0, 0.0, 0.0);
    t.setup.ride_height_front = 0.01;
    t.setup.ride_height_rear = 0.02;
    CHECK_THAT(fault(t), StartsWith("MBD-V013: solve_setup: the targets depend on each other: 3 targets, of which 2"));
    // Targets that cannot be met: a camber that the arms cannot reach.
    t = VehicleTemplate::SportsCar();
    t.setup.camber_front = -60.0 * deg;
    CHECK_THAT(fault(t), StartsWith("MBD-V013: solve_setup: the targets"));
    CHECK_THAT(fault(t), ContainsSubstring("setup.camber_front"));
    // Adjustments that a suspension does not have.
    const auto build = [](const VehicleTemplate& v) {
        return error_of([&] {
            kernel::System sys;
            (void)build_vehicle(sys, v);
        });
    };
    t = VehicleTemplate::DefaultSedan();
    t.front_axle.shims.toe[0].setup = 0.001;
    CHECK_THAT(build(t), StartsWith("MBD-V013: build_vehicle: a toe adjustment"));
    t = VehicleTemplate::SportsCar();
    t.front_axle.shims.pushrod[1].setup = 0.001;
    CHECK_THAT(build(t), StartsWith("MBD-V013: build_vehicle: a pushrod adjustment"));
    t.front_axle.shims.pushrod[1].setup = 0.0;
    t.rear_axle.suspension_type = SuspensionType::SolidAxle;
    t.rear_axle.shims.camber[0].setup = 0.001;
    CHECK_THAT(build(t), StartsWith("MBD-V013: build_vehicle: a camber adjustment"));
    // Linkages that do not close.
    t = VehicleTemplate::SportsCar();
    t.front_axle.shims.camber[0].setup = -0.15;   // the upper arm shorter than the ball joints allow
    kernel::System sys;
    const Vehicle car = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    kernel::Simulator sim(sys);
    CHECK_THAT(error_of([&] { car.place(sim); }), StartsWith("MBD-V013: Vehicle::assemble: the car's linkages do not close"));
}
