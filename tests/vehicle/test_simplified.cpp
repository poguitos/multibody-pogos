// Task 8.3, part 3 (D79): a simpler car derived from the full one. Each
// derivation is checked against something other than itself: the wheel rate
// against the energy of a corner worked out by hand, and against the full
// car settling under a load; the masses against the full car's roll-up; the
// linear tyre against the tyre it stands for.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "mbd/forces/simple_tyres.hpp"
#include "mbd/forces/user_force.hpp"
#include "mbd/io/vehicle_file.hpp"
#include "mbd/kernel/statics.hpp"
#include "mbd/vehicle/mass_properties.hpp"
#include "mbd/vehicle/vehicle.hpp"

using Catch::Matchers::StartsWith;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace mbd;

namespace {

ModelOptions simple_corners()
{
    ModelOptions o = ModelOptions::rolling_chassis();
    o.suspension = {{SuspensionModel::Simple, SuspensionModel::Simple}};
    return o;
}

std::string error_of(const std::function<void()>& f)
{
    try {
        f();
    } catch (const MbdError& e) {
        return e.what();
    }
    return "no error";
}

struct Car {
    std::string name;
    VehicleTemplate spec;
};

/// Cars of every linkage that a simple corner can stand for.
std::vector<Car> cars()
{
    std::vector<Car> out;
    VehicleTemplate t = VehicleTemplate::SportsCar();
    out.push_back({"double wishbones", t});
    t.front_axle.spring_layout = SpringLayout::Pushrod;
    t.front_axle.arb_links.enabled = true;
    t.front_axle.k_arb = 20000.0;
    t.rear_axle.suspension_type = SuspensionType::FiveLink;
    out.push_back({"pushrod and bar, five-link", t});
    t = VehicleTemplate::FWDHatchback();
    t.rear_axle.suspension_type = SuspensionType::TrailingArm;
    out.push_back({"McPherson, trailing arm", t});
    t = VehicleTemplate::FWDHatchback();
    t.chassis.lumped_masses = {{"driver", 75.0, Vec3(-1.1, 0.36, 0.5), Mat3::Zero()}};
    t.chassis.com.y() = -0.02;
    out.push_back({"McPherson, simple, with a driver", t});
    return out;
}

} // namespace

TEST_CASE("Simplified: as given, nothing changes", "[vehicle][simplified]")
{
    const VehicleTemplate t = VehicleTemplate::SportsCar();
    CHECK(io::vehicle_to_json(simplified(t, ModelOptions())) == io::vehicle_to_json(t));
    // A car of simple corners has nothing to simplify.
    const VehicleTemplate sedan = VehicleTemplate::DefaultSedan();
    CHECK(io::vehicle_to_json(simplified(sedan, simple_corners())) == io::vehicle_to_json(sedan));
    // One axle alone.
    ModelOptions rear = ModelOptions::rolling_chassis();
    rear.suspension[1] = SuspensionModel::Simple;
    kernel::System sys;
    const Vehicle car = build_vehicle(sys, t, rear);
    CHECK(car.corners[0].type == SuspensionType::DoubleWishbone);
    CHECK(car.corners[2].type == SuspensionType::Simple);
    CHECK(car.spec.rear_axle.suspension_type == SuspensionType::Simple);
}

TEST_CASE("Simplified: the car's mass, centre of mass, inertia and loads are the full car's", "[vehicle][simplified]")
{
    // The roll-up of both cars placed at rest: the mass, the centre of mass
    // and the inertia tensor in the chassis's axes, the tyres' loads, the
    // unsprung masses. Both stand at their design position, so the numbers are
    // the same sums of the same parts differently shared: to rounding, 1e-16
    // of 1500 kg x 3 m x 3 m a few dozen times; allowed 1e-10 of them.
    for (const Car& c : cars()) {
        INFO(c.name);
        std::array<MassReport, 2> r;
        std::array<std::array<Real, 2>, 2> load{};
        for (std::size_t k = 0; k < 2; ++k) {
            kernel::System sys;
            const Vehicle car = build_vehicle(sys, c.spec, k == 0 ? ModelOptions::rolling_chassis() : simple_corners());
            kernel::Simulator sim(sys);
            car.place(sim);
            r[k] = mass_report(sim, car);
            load[k] = car.design_tyre_load;
            if (k == 1) {
                for (const VehicleCorner& corner : car.corners) CHECK(corner.type == SuspensionType::Simple);
                CHECK_THAT(car.spec.total_mass(), WithinRel(r[0].total_mass, 1e-12));
            }
        }
        CHECK_THAT(r[1].total_mass, WithinRel(r[0].total_mass, 1e-12));
        CHECK((r[1].centre_of_mass - r[0].centre_of_mass).norm() < 1e-10);
        CHECK_THAT(r[1].cg_height, WithinRel(r[0].cg_height, 1e-10));
        INFO("inertia differs by " << (r[1].inertia - r[0].inertia).cwiseAbs().maxCoeff() << " of "
                                   << r[0].inertia.cwiseAbs().maxCoeff());
        CHECK((r[1].inertia - r[0].inertia).cwiseAbs().maxCoeff() < 1e-10 * r[0].inertia.cwiseAbs().maxCoeff());
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK_THAT(r[1].unsprung[i], WithinRel(r[0].unsprung[i], 1e-10));
            CHECK_THAT(r[1].sprung[i], WithinRel(r[0].sprung[i], 1e-9));
        }
        CHECK_THAT(load[1][0], WithinRel(load[0][0], 1e-10));
        CHECK_THAT(load[1][1], WithinRel(load[0][1], 1e-10));
    }
}

TEST_CASE("Simplified: a trailing arm's wheel rate is its energy's second derivative", "[vehicle][simplified]")
{
    // A trailing arm hinged about Y at P: its wheel stays in its plane, so
    // the contact rises as the wheel centre does. Turned by theta, a point r
    // of it is at P + R_y(theta) (r - P). With the wheel centre risen by z,
    // the corner's energy is
    //     V(z) = V_spring(L(z)) + g (m_w z + m_h z + m_a z_a(z)),
    // the wheel and the hub at the wheel centre, the arm's centre of mass
    // midway between P and it; V_spring is the straight spring's, k (L_0 -
    // L)^2 / 2, L_0 from the force that holds the design load by hand: F =
    // (load - (m_w + m_h + m_a / 2 at this arm, dz_a/dz = 1/2) g) / MR, MR =
    // -dL/dz. The load the tyre carries is dV/dz, the wheel rate d2V/dz2,
    // here by five-point differences of V over 2 mm: their error is below
    // 1e-6 of it (rounding, 1e-16 x 2e3 J / (4e-6 m^2), is 5e-8 N/m).
    const VehicleTemplate t = cars()[2].spec;
    const AxleConfig& ax = t.rear_axle;
    const TrailingArmHardpoints& h = ax.trailing_arm;
    kernel::System sys;
    const Vehicle full = build_vehicle(sys, t, ModelOptions::rolling_chassis());
    const Real load = full.design_tyre_load[1];
    const Vec3 P = h.pivot, W = ax.wheel_centre;
    const auto turned = [&](Real theta, const Vec3& r) {
        return Vec3(P + Eigen::AngleAxisd(theta, Vec3::UnitY()).toRotationMatrix() * (r - P));
    };
    // The angle by Newton's method on z_w(theta) - W_z = z, from 0.
    const auto theta_of = [&](Real z) {
        Real th = 0.0;
        for (int i = 0; i < 20; ++i) {
            const Vec3 p = turned(th, W);
            const Real slope = -(p.x() - P.x());   // dz/dtheta about +Y
            th += (z - (p.z() - W.z())) / slope;
        }
        return th;
    };
    const auto length = [&](Real z) { return (turned(theta_of(z), h.spring_arm) - h.spring_chassis).norm(); };
    const Real d = 1e-4;
    const Real MR = -(length(-2 * d) - 8 * length(-d) + 8 * length(d) - length(2 * d)) / (12 * d);
    const Vec3 mid = 0.5 * (P + W);
    const auto arm_height = [&](Real z) { return turned(theta_of(z), mid).z(); };
    const Real F = (load - (ax.wheel_mass + ax.upright_mass + 0.5 * ax.arm_mass) * g_accel) / MR;
    const Real L0 = length(0.0) + F / ax.k_spring;
    const auto V = [&](Real z) {
        const Real s = L0 - length(z);
        return 0.5 * ax.k_spring * s * s
             + g_accel * ((ax.wheel_mass + ax.upright_mass) * z + ax.arm_mass * arm_height(z));
    };
    const Real e = 2e-3;
    const Real rate = (-V(-2 * e) + 16 * V(-e) - 30 * V(0.0) + 16 * V(e) - V(2 * e)) / (12 * e * e);

    const VehicleTemplate s = simplified(t, simple_corners());
    INFO("wheel rate " << s.rear_axle.k_spring << " N/m, from the energy " << rate << "; motion ratio " << MR
                       << ", k MR^2 " << ax.k_spring * MR * MR);
    CHECK_THAT(s.rear_axle.k_spring, WithinRel(rate, 1e-6));
    CHECK_THAT(s.rear_axle.c_damper, WithinRel(ax.c_damper * MR * MR, 1e-9));
    CHECK_THAT(s.rear_axle.wheel_mass + s.rear_axle.carrier_mass,
               WithinRel(ax.wheel_mass + ax.upright_mass + 0.5 * ax.arm_mass, 1e-10));
    CHECK(s.rear_axle.wheel_mass == ax.wheel_mass);
    // The spring alone, k MR^2, is not the wheel rate: the change of the
    // motion ratio under the load counts.
    CHECK(std::abs(ax.k_spring * MR * MR / rate - 1.0) > 1e-3);
}

TEST_CASE("Simplified: every linkage's wheel rate is its energy's", "[vehicle][simplified]")
{
    // The corner alone on its rig, its wheel centre moved by z: its energy V is
    // its straight spring's, k (L_0 - L)^2 / 2 with the length between the
    // unit's ends, and its parts' weight at their heights; its contact is the
    // loaded radius below the wheel centre in the wheel's plane, its height
    // c = z_w - R cos(camber). The tyre's load is F = dV/dc and the wheel rate
    // dF/dc: with derivatives in z by five points over 2 mm,
    //     F = V' / c',   dF/dc = (V'' - F c'') / c'^2.
    // Positions only: none of the velocities that the derivation goes by. The
    // second difference's rounding is 1e-15 x 4e3 J / (4e-6 m^2) = 1e-6 N/m;
    // allowed 1e-6 of the rate. The load is the design load (1e-8): the
    // builder's spring holds it.
    for (const Car& c : cars()) {
        VehicleTemplate t = c.spec;
        LinearTyreParams lt;   // no overturning moment at rest
        t.front_axle.tyre_model = t.rear_axle.tyre_model = std::make_shared<LinearTyre>(lt);
        kernel::System full_sys;
        const Vehicle full = build_vehicle(full_sys, t, ModelOptions::rolling_chassis());
        const VehicleTemplate s = simplified(t, simple_corners());
        for (int a = 0; a < 2; ++a) {
            const AxleConfig& ax = a == 0 ? t.front_axle : t.rear_axle;
            if (ax.suspension_type == SuspensionType::Simple) continue;
            INFO(c.name << (a == 0 ? ", front" : ", rear"));
            const Real load = full.design_tyre_load[static_cast<std::size_t>(a)];
            const Real R = lt.free_radius - load / lt.vertical_stiffness;
            const Real L0 = full.corners[static_cast<std::size_t>(2 * a)].spring->params().free_length;
            const Real e = 2e-3;
            std::array<Real, 5> V{}, height{};
            for (int i = -2; i <= 2; ++i) {
                kernel::System sys;
                const CornerRig rig = build_corner_rig(sys, t, 2 * a);
                Kinematics k(sys);
                REQUIRE(k.solve(50, 1e-13));
                k.t = e * i;
                REQUIRE(k.solve(50, 1e-13));
                const VehicleCorner& corner = rig.corners[0];
                const auto at = [&](const kernel::Marker& m) {
                    const RigidBodyState b = k.state(m.body);
                    return Vec3(b.p_WB + b.q_WB * m.X_BM.p);
                };
                const Real shortened = L0 - (at(corner.spring_end2) - at(corner.spring_end1)).norm();
                Real energy = 0.5 * ax.k_spring * shortened * shortened;
                for (int b = 1; b < sys.model.nbodies(); ++b) {
                    if (b == rig.chassis_body) continue;
                    const RigidBodyInertia& I = sys.model.inertia[static_cast<std::size_t>(b)];
                    const RigidBodyState body = k.state(b);
                    energy += I.mass * g_accel * (body.p_WB + body.q_WB * I.com_B).z();
                }
                const RigidBodyState u = k.state(corner.upright_body);
                const Real lean = (u.q_WB * Vec3::UnitY()).z();
                V[static_cast<std::size_t>(i + 2)] = energy;
                height[static_cast<std::size_t>(i + 2)] = u.p_WB.z() - R * std::sqrt(1.0 - lean * lean);
            }
            const auto d1 = [e](const std::array<Real, 5>& f) { return (f[0] - 8 * f[1] + 8 * f[3] - f[4]) / (12 * e); };
            const auto d2 = [e](const std::array<Real, 5>& f) {
                return (-f[0] + 16 * f[1] - 30 * f[2] + 16 * f[3] - f[4]) / (12 * e * e);
            };
            const Real F = d1(V) / d1(height);
            const Real rate = (d2(V) - F * d2(height)) / (d1(height) * d1(height));
            const Real derived = (a == 0 ? s.front_axle : s.rear_axle).k_spring;
            INFO("wheel rate " << derived << " N/m, from the energy " << rate << " (" << derived / rate - 1.0 << ")");
            CHECK_THAT(F, WithinRel(load, 1e-8));
            CHECK_THAT(derived, WithinRel(rate, 1e-6));
        }
    }
}

TEST_CASE("Simplified: under a small load the car settles as the full car does", "[vehicle][simplified]")
{
    // A force of +-20 N on the chassis at a point behind the front axle,
    // straight down: the car sinks and pitches by its wheel rates and its
    // tyres' in series. Half the difference of the two settled states is free
    // of the second order; the third is (20 N / 25 kN/m / 0.1 m)^2 = 6e-5 of
    // it at a geometry that changes over 0.1 m. The tyres are linear and
    // without lag, so that at rest they do not hold the contacts sideways (a
    // linkage's contacts move sideways as it travels, a simple corner's do
    // not). The statics settles to 1e-9.
    //
    // One thing a simple corner cannot have changes the pitch moment: a
    // linkage's contact that moves fore and aft by s per metre of travel (by
    // bump steer, the wheel centre being off the kingpin; on a trailing arm,
    // round its hinge) under the axle's load W. With a travel d the moment
    // changes by W s d, against F l, l about half the wheelbase: for W = 7500
    // N, s = 0.1, d = 20 N / 25 kN/m / 2 and F l = 27 N m, 1.1 %. A car whose
    // tie rods move with its lower arms has no bump steer, s = 0: allowed
    // 1e-3 (its wheels move straight up in side view). The others: 2e-2.
    std::vector<std::pair<Car, Real>> all;
    Car straight{"double wishbones without bump steer", VehicleTemplate::SportsCar()};
    for (AxleConfig* ax : {&straight.spec.front_axle, &straight.spec.rear_axle}) {
        ax->dwb.tierod_inner = ax->dwb.lca_pivot + Vec3(0.10, 0.0, 0.0);
        ax->dwb.tierod_outer = ax->dwb.lca_outer + Vec3(0.10, 0.0, 0.0);
    }
    all.emplace_back(straight, 1e-3);
    for (const Car& c : cars()) all.emplace_back(c, 2e-2);
    for (const auto& [c, allowed] : all) {
        INFO(c.name);
        VehicleTemplate t = c.spec;
        t.chassis.com.y() = 0.0;
        for (LumpedMass& l : t.chassis.lumped_masses) l.position.y() = 0.0;
        LinearTyreParams lt;
        lt.rolling_resistance = 0.0;
        t.front_axle.tyre_model = t.rear_axle.tyre_model = std::make_shared<LinearTyre>(lt);
        std::array<std::array<Real, 2>, 2> moved{};
        for (std::size_t k = 0; k < 2; ++k) {
            std::array<std::array<Real, 2>, 2> at{};
            for (std::size_t sign = 0; sign < 2; ++sign) {
                kernel::System sys;
                const Vehicle car = build_vehicle(sys, t, k == 0 ? ModelOptions::rolling_chassis() : simple_corners());
                for (const VehicleCorner& corner : car.corners) corner.tire->lag = false;
                const Real F = sign == 0 ? -20.0 : 20.0;
                const BodyIndex chassis = car.chassis_body;
                sys.force_elements.push_back(std::make_shared<UserForce>(
                    "load", std::vector<BodyIndex>{chassis}, [F, chassis](const auto& states, auto& forces) {
                        const RigidBodyState& s = states[static_cast<std::size_t>(chassis)];
                        const Vec3 r = s.q_WB * Vec3(-0.6, 0.0, 0.3);
                        const Vec3 f(0.0, 0.0, F);
                        forces[static_cast<std::size_t>(chassis)].f_W += f;
                        forces[static_cast<std::size_t>(chassis)].tau_W += r.cross(f);
                    }));
                kernel::Simulator sim(sys);
                car.place(sim);
                sim.initialize();
                kernel::StaticOptions o;
                o.tolerance = 1e-9;
                REQUIRE(kernel::static_equilibrium(sim, o).converged);
                const RigidBodyState& s = sim.states()[static_cast<std::size_t>(chassis)];
                at[sign] = {{(s.p_WB + s.q_WB * Vec3(-0.6, 0.0, 0.3)).z(), std::asin(-(s.q_WB * Vec3::UnitX()).z())}};
            }
            for (std::size_t i = 0; i < 2; ++i) moved[k][i] = 0.5 * (at[0][i] - at[1][i]);
        }
        INFO("sinks " << moved[0][0] << " m, the simple car " << moved[1][0] / moved[0][0] - 1.0 << " more; pitches "
                      << moved[0][1] << " rad, " << moved[1][1] / moved[0][1] - 1.0 << " more");
        CHECK(std::abs(moved[0][0]) > 1e-4);
        CHECK_THAT(moved[1][0], WithinRel(moved[0][0], allowed));
        CHECK_THAT(moved[1][1], WithinRel(moved[0][1], allowed));
    }
}

TEST_CASE("Simplified: a linear tyre is the tyre about zero slip at the axle's load", "[vehicle][simplified]")
{
    // At the axle's load at rest: the slip stiffnesses and relaxation lengths
    // equal; a small change of slip (1e-4) changes each force and the aligning
    // moment alike (the odd parts, free of the Magic Formula's shifts). The
    // given tyres' curves fall short of a straight line there: the brush's by
    // theta s = C s / (3 mu Fz) = 53356 x 1e-4 / (3 x 3500) = 5e-4 of it, its
    // aligning moment by three times that, the Magic Formula's by less;
    // allowed 2e-3. The rolling resistance and the body equal.
    ModelOptions o = ModelOptions::rolling_chassis();
    o.tyres = {{TyreFidelity::Linear, TyreFidelity::Linear}};
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.rear_axle.tyre_model = std::make_shared<BrushTyre>(BrushTyreParams{});
    kernel::System full_sys, sys;
    const Vehicle full = build_vehicle(full_sys, t, ModelOptions::rolling_chassis());
    const Vehicle car = build_vehicle(sys, t, o);
    for (int a = 0; a < 2; ++a) {
        const TyreModel& given = *full.tire(2 * a)->tyre;
        const TyreModel& linear = *car.tire(2 * a)->tyre;
        INFO(given.name());
        CHECK(std::string(linear.name()) == "linear");
        const Real Fz = full.design_tyre_load[static_cast<std::size_t>(a)];
        const TyreOutput x = given.characteristics(Fz, 0.0), y = linear.characteristics(Fz, 0.0);
        CHECK_THAT(y.Kxk, WithinRel(std::abs(x.Kxk), 1e-12));
        CHECK_THAT(y.Kya, WithinRel(-std::abs(x.Kya), 1e-12));
        CHECK_THAT(y.sigma_kappa, WithinRel(x.sigma_kappa, 1e-12));
        CHECK_THAT(y.sigma_alpha, WithinRel(x.sigma_alpha, 1e-12));
        CHECK_THAT(y.mux, WithinRel(std::sqrt(x.mux * x.muy), 1e-12));
        const auto odd = [&](const TyreModel& m, bool lateral) {
            TyreInput in;
            in.Fz = Fz;
            in.Vcx = 16.7;
            std::array<TyreOutput, 2> e;
            for (int s = 0; s < 2; ++s) {
                (lateral ? in.alpha : in.kappa) = s == 0 ? -1e-4 : 1e-4;
                e[static_cast<std::size_t>(s)] = m.evaluate(in);
            }
            return std::array<Real, 3>{0.5 * (e[1].Fx - e[0].Fx), 0.5 * (e[1].Fy - e[0].Fy), 0.5 * (e[1].Mz - e[0].Mz)};
        };
        CHECK_THAT(odd(linear, false)[0], WithinRel(odd(given, false)[0], 2e-3));
        CHECK_THAT(odd(linear, true)[1], WithinRel(odd(given, true)[1], 2e-3));
        CHECK_THAT(odd(linear, true)[2], WithinRel(odd(given, true)[2], 2e-3));
        INFO("longitudinal " << odd(linear, false)[0] / odd(given, false)[0] - 1.0 << ", lateral "
                             << odd(linear, true)[1] / odd(given, true)[1] - 1.0 << ", aligning "
                             << odd(linear, true)[2] / odd(given, true)[2] - 1.0);
        TyreInput rolling;
        rolling.Fz = Fz;
        rolling.Vcx = 16.7;
        CHECK_THAT(linear.evaluate(rolling).My, WithinRel(given.evaluate(rolling).My, 1e-12));
        CHECK(linear.body().free_radius == given.body().free_radius);
        CHECK(linear.body().vertical_stiffness == given.body().vertical_stiffness);
        CHECK(linear.body().vertical_damping == given.body().vertical_damping);
        // So the car stands as the full one does.
        CHECK(car.design_tyre_load[static_cast<std::size_t>(a)] == Fz);
    }
}

TEST_CASE("Simplified: the simpler car is a specification of its own", "[vehicle][simplified]")
{
    // It can be written to a file and read back, and the car built of it is
    // the one that build_vehicle makes with the options.
    ModelOptions o = simple_corners();
    o.tyres = {{TyreFidelity::Linear, TyreFidelity::Linear}};
    const VehicleTemplate t = cars()[1].spec;
    const VehicleTemplate s = simplified(t, o);
    const std::string text = io::vehicle_to_json(s);
    const VehicleTemplate read = io::vehicle_from_json(text);
    CHECK(io::vehicle_to_json(read) == text);
    kernel::System a, b;
    const Vehicle one = build_vehicle(a, t, o);
    const Vehicle two = build_vehicle(b, read, ModelOptions::rolling_chassis());
    CHECK(one.design_tyre_load == two.design_tyre_load);
    REQUIRE(a.model.nbodies() == b.model.nbodies());
    for (int i = 1; i < a.model.nbodies(); ++i) {
        const std::size_t k = static_cast<std::size_t>(i);
        CHECK(a.model.inertia[k].mass == b.model.inertia[k].mass);
        CHECK(a.model.inertia[k].com_B == b.model.inertia[k].com_B);
    }
    // The bar on drop links acts as a force element with the same stiffness.
    REQUIRE(one.anti_roll_bar[0] != nullptr);
    CHECK(one.anti_roll_bar[0]->k_arb == 20000.0);
    // It steers as the full car does at the centre: the mean of its front
    // tyres' angles is the input, to the Ackermann difference's second order.
    Vehicle car = one;
    car.set_steering(0.01);
    CHECK_THAT(0.5 * (car.tire(0)->steer_angle + car.tire(1)->steer_angle), WithinRel(0.01, 1e-3));
}

TEST_CASE("Simplified: what cannot be simple corners is refused", "[vehicle][simplified]")
{
    VehicleTemplate t = VehicleTemplate::SportsCar();
    t.rear_axle.suspension_type = SuspensionType::SolidAxle;
    CHECK_THAT(error_of([&] { (void)simplified(t, simple_corners()); }),
               StartsWith("MBD-V012: simplified: the rear axle is a solid axle"));
    // With the rocker's spring point 0.06 m further in than the example's (where
    // it was until task 8.3), its lever on the spring shortens as the wheel
    // rises: by 4.1 per metre of travel under a spring force of 4.6
    // kN, 18.9 kN/m less, against the spring's 35 kN/m x 0.704^2 = 17.3 kN/m.
    // Its wheel rate is negative: the corner is not stable on its spring, and
    // no simple corner can stand for it.
    VehicleTemplate p = VehicleTemplate::SportsCar();
    p.front_axle.spring_layout = SpringLayout::Pushrod;
    p.front_axle.dwb.rocker_spring.y() -= 0.06;
    p.front_axle.dwb.pushrod_spring_chassis.y() -= 0.06;
    CHECK_THAT(error_of([&] { (void)simplified(p, simple_corners()); }),
               StartsWith("MBD-V012: simplified: the front suspension's wheel rate is not positive"));
    // The front alone can be.
    ModelOptions front = ModelOptions::rolling_chassis();
    front.suspension[0] = SuspensionModel::Simple;
    CHECK(error_of([&] { (void)simplified(t, front); }) == "no error");
}
