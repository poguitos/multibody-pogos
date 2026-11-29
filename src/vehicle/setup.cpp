// Setting a car up (plan task 8.4, decision D80): see mbd/vehicle/setup.hpp.

#include "mbd/vehicle/setup.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "mbd/kernel/constrained_dynamics.hpp"
#include "mbd/vehicle/axes.hpp"

namespace mbd {

namespace {

const char* const corner_names[4] = {"FL", "FR", "RL", "RR"};

/// The ride height point of axle a (0 front, 1 rear), vehicle frame.
Vec3 ride_height_point(const VehicleTemplate& spec, int a)
{
    const std::optional<Vec3>& given = a == 0 ? spec.setup.front_point : spec.setup.rear_point;
    if (given) return *given;
    const Vec3 middle = (a == 0 ? spec.front_axle : spec.rear_axle).axle_centre();
    return Vec3(middle.x(), 0.0, 0.0);
}

/// A target: its name, what it asks, how to read it from a measured car, how
/// closely it is met, and what brings it into the same size as a length of
/// the adjustments (for the least change where some are free).
struct Target {
    std::string name, unit;
    Real target{0.0};
    std::function<Real(const SetupState&)> value;
    Real tolerance{0.0};
    Real scale{1.0};
};

/// An adjustment that is free: its stack's path, and the stack.
struct Adjustment {
    std::string path;
    ShimStack* stack{nullptr};
};

std::string number(Real x, int digits = 6)
{
    char b[40];
    std::snprintf(b, sizeof b, "%.*g", digits, x);
    return b;
}

/// The targets of `spec` that are given.
std::vector<Target> targets_of(const VehicleTemplate& spec, Real weight, Real rate)
{
    const SetupTargets& s = spec.setup;
    std::vector<Target> out;
    const auto height = [&](const char* name, const std::optional<Real>& t, Real SetupState::*m) {
        if (t) out.push_back({std::string("setup.") + name, "m", *t, [m](const SetupState& x) { return x.*m; }, 1e-6, 1.0});
    };
    height("ride_height_front", s.ride_height_front, &SetupState::ride_height_front);
    height("ride_height_rear", s.ride_height_rear, &SetupState::ride_height_rear);
    if (s.roll || s.ride_height_front || s.ride_height_rear || s.cross_weight) {
        const Real half_track = spec.front_axle.wheel_centre.y();
        out.push_back({"setup.roll", "rad", s.roll.value_or(0.0), [](const SetupState& x) { return x.roll; }, 1e-7,
                       half_track});
    }
    if (s.cross_weight) {
        // A share of the weight is a load, and a load over a wheel rate a length.
        out.push_back({"setup.cross_weight", "1", *s.cross_weight, [](const SetupState& x) { return x.cross_weight; },
                       0.01 / weight, weight / rate});
    }
    const auto angle = [&](const std::string& name, const std::optional<Real>& left, const std::optional<Real>& right,
                           std::array<Real, 4> SetupState::*m, std::size_t axle) {
        for (std::size_t side = 0; side < 2; ++side) {
            const std::optional<Real> t = side == 1 && right ? right : left;
            if (!t) continue;
            const std::size_t c = 2 * axle + side;
            out.push_back({"setup." + name + (side == 1 ? "_right" : ""), "rad", *t,
                           [m, c](const SetupState& x) { return (x.*m)[c]; }, 1e-7, 0.2});
        }
    };
    angle("camber_front", s.camber_front, s.camber_front_right, &SetupState::camber, 0);
    angle("camber_rear", s.camber_rear, s.camber_rear_right, &SetupState::camber, 1);
    angle("toe_front", s.toe_front, s.toe_front_right, &SetupState::toe, 0);
    angle("toe_rear", s.toe_rear, s.toe_rear_right, &SetupState::toe, 1);
    return out;
}

/// The adjustments of `spec` that its targets free. Throws MBD-V013 for a
/// target that its axle has no adjustment for.
std::vector<Adjustment> adjustments_for(VehicleTemplate& spec)
{
    const SetupTargets& s = spec.setup;
    std::vector<Adjustment> out;
    const bool stands = s.roll || s.ride_height_front || s.ride_height_rear || s.cross_weight;
    for (std::size_t a = 0; a < 2; ++a) {
        AxleConfig& ax = a == 0 ? spec.front_axle : spec.rear_axle;
        const std::string name = a == 0 ? "front" : "rear";
        const std::string path = name + "_axle.shims.";
        const SuspensionType type = ax.suspension_type;
        const bool links = type == SuspensionType::DoubleWishbone || type == SuspensionType::McPherson
                        || type == SuspensionType::FiveLink;
        const auto both = [&](std::array<ShimStack, 2>& stacks, const std::string& which) {
            out.push_back({path + which + ".left.setup", &stacks[0]});
            out.push_back({path + which + ".right.setup", &stacks[1]});
        };
        if (stands) {
            const RideHeightAdjuster by = a == 0 ? s.adjuster_front : s.adjuster_rear;
            if (by == RideHeightAdjuster::Pushrod) {
                MBD_THROW_IF(type != SuspensionType::DoubleWishbone || ax.spring_layout != SpringLayout::Pushrod,
                             "MBD-V013: solve_setup: setup.adjuster_" + name + " asks for the pushrods, which the "
                                 + name + " axle does not have");
                both(ax.shims.pushrod, "pushrod");
            } else {
                both(ax.shims.spring_seat, "spring_seat");
            }
        }
        const bool camber = a == 0 ? s.camber_front || s.camber_front_right : s.camber_rear || s.camber_rear_right;
        const bool toe = a == 0 ? s.toe_front || s.toe_front_right : s.toe_rear || s.toe_rear_right;
        MBD_THROW_IF((camber || toe) && !links,
                     "MBD-V013: solve_setup: setup." + std::string(camber ? "camber_" : "toe_") + name + ": the " + name
                         + " axle's suspension has no adjustment for it (a double wishbone, a McPherson strut and a "
                           "five-link have)");
        const auto sides = [&](bool left, bool right, std::array<ShimStack, 2>& stacks, const std::string& which) {
            if (left) out.push_back({path + which + ".left.setup", &stacks[0]});
            if (left || right) out.push_back({path + which + ".right.setup", &stacks[1]});
        };
        const bool camber_left = (a == 0 ? s.camber_front : s.camber_rear).has_value();
        const bool toe_left = (a == 0 ? s.toe_front : s.toe_rear).has_value();
        if (camber) sides(camber_left, true, ax.shims.camber, "camber");
        if (toe) sides(toe_left, true, ax.shims.toe, "toe");
    }
    return out;
}

/// The stiffness that a load meets at one wheel, roughly: the mean of the
/// axles' springs. It only scales a load to a length.
Real mean_rate(const VehicleTemplate& spec)
{
    const auto rate = [](const AxleConfig& ax) {
        return ax.spring_curve.is_zero() ? ax.k_spring : std::max(ax.spring_curve.slope(0.1), Real(1.0));
    };
    return 0.5 * (rate(spec.front_axle) + rate(spec.rear_axle));
}

} // namespace

SetupState measure_setup(kernel::Simulator& sim, const Vehicle& car)
{
    (void)sim.acceleration(sim.q, sim.v, sim.time);   // the forces at this state
    SetupState m;
    const RigidBodyState& chassis = sim.states()[static_cast<std::size_t>(car.chassis_body)];
    const Vec3 up = ground_up(sim.system.model.gravity);
    const auto height = [&](int a) {
        const Vec3 p = chassis.p_WB + chassis.q_WB * ride_height_point(car.spec, a);
        return p.z() - car.corners[static_cast<std::size_t>(2 * a)].tire->road->at(p.x(), p.y()).height;
    };
    m.ride_height_front = height(0);
    m.ride_height_rear = height(1);
    const Vec3 x = chassis.q_WB * Vec3::UnitX(), y = chassis.q_WB * Vec3::UnitY(), z = chassis.q_WB * Vec3::UnitZ();
    m.roll = std::atan2(y.dot(up), z.dot(up));
    m.pitch = std::asin(std::clamp(-x.dot(up), Real(-1.0), Real(1.0)));
    const Vec3 forward = (x - x.dot(up) * up).normalized();
    const Vec3 left = up.cross(forward);
    Real total = 0.0;
    for (std::size_t c = 0; c < 4; ++c) {
        const VehicleCorner& k = car.corners[c];
        const bool right = c % 2 == 1;
        m.load[c] = k.tire->get_vertical_force();
        total += m.load[c];
        // A wheel's axis points left, its heading across it and the normal.
        const RigidBodyState& u = sim.states()[static_cast<std::size_t>(k.upright_body)];
        Vec3 axis = u.q_WB * Vec3::UnitY();
        if (k.tire->steer_angle != 0.0) axis = Eigen::AngleAxisd(k.tire->steer_angle, up) * axis;
        const Real lean = std::asin(std::clamp(axis.dot(up), Real(-1.0), Real(1.0)));   // axis up: the top leans right
        m.camber[c] = right ? lean : -lean;
        const Vec3 heading = axis.cross(up).normalized();
        const Real to_left = std::atan2(heading.dot(left), heading.dot(forward));
        m.toe[c] = right ? to_left : -to_left;
        if (k.spring != nullptr) {
            const auto end = [&](const kernel::Marker& e) {
                const RigidBodyState& b = sim.states()[static_cast<std::size_t>(e.body)];
                return Vec3(b.p_WB + b.q_WB * e.X_BM.p);
            };
            m.spring_length[c] = (end(k.spring_end2) - end(k.spring_end1)).norm();
            m.spring_force[c] = k.spring->law(m.spring_length[c], 0.0).force;
        } else {
            // A simple corner: its slider's travel is its spring's length.
            const AxleConfig& ax = c < 2 ? car.spec.front_axle : car.spec.rear_axle;
            m.spring_length[c] = sim.q(sim.system.model.idx_q[static_cast<std::size_t>(k.upright_body)]);
            m.spring_force[c] = ax.k_spring * (ax.spring_rest_length + ax.shims.spring_seat[right ? 1 : 0].change()
                                               - m.spring_length[c]);
        }
    }
    m.cross_weight = total > 0.0 ? (m.load[0] + m.load[3]) / total : 0.0;
    return m;
}

VehicleTemplate solve_setup(const VehicleTemplate& spec, SetupReport* report_out)
{
    SetupReport report;
    // The car on the pad: steering clamped (a rack that does not move), bars
    // that carry nothing (a bar's halves and links keep their weight).
    VehicleTemplate work = spec;
    work.steering.input = SteeringInput::RackTravel;
    for (AxleConfig* ax : {&work.front_axle, &work.rear_axle}) {
        ax->k_arb = 0.0;
        ax->c_arb = 0.0;
    }
    VecX last;   // the car's last settled configuration: the next one starts there
    Real twist_front = 0.0, twist_rear = 0.0;
    const auto settled = [&](bool remember) {
        kernel::System sys;
        const Vehicle car = build_vehicle(sys, work, ModelOptions::rolling_chassis());
        kernel::Simulator sim(sys);
        if (last.size() == sim.q.size()) {
            sim.q = last;
            sim.v.setZero();
            sim.refresh();
            (void)car.settle(sim);
        } else {
            car.put_at_design(sim);
            (void)car.assemble(sim);
            (void)car.settle(sim);
        }
        ++report.settled;
        if (remember) {
            last = sim.q;
            // Where each bar's links must be set for it to carry nothing: the
            // difference of its wheels' heights in the chassis, or of its
            // halves' angles over their turn per travel.
            const RigidBodyState& ch = sim.states()[static_cast<std::size_t>(car.chassis_body)];
            const auto travel = [&](std::size_t c, const AxleConfig& ax) {
                const RigidBodyState& u = sim.states()[static_cast<std::size_t>(car.corners[c].upright_body)];
                const Vec3 p = ch.q_WB.conjugate() * (u.p_WB + u.q_WB * car.corners[c].wheel_center_in_upright - ch.p_WB);
                return p.z() - ax.centre(c % 2 == 1).z();
            };
            for (int a = 0; a < 2; ++a) {
                const AxleConfig& ax = a == 0 ? work.front_axle : work.rear_axle;
                const std::size_t l = static_cast<std::size_t>(2 * a), r = l + 1;
                Real twist = travel(l, ax) - travel(r, ax);
                if (car.corners[l].arb_half_body > 0) {
                    const TyreBody tyre = ax.tyre_body();
                    const Real load = car.design_tyre_load[static_cast<std::size_t>(a)];
                    const Real rate =
                        detail::corner_motion(work, a, tyre.free_radius - load / tyre.vertical_stiffness).bar_rate[0];
                    const auto angle = [&](std::size_t c) {
                        return sim.q(sim.system.model.idx_q[static_cast<std::size_t>(car.corners[c].arb_half_body)]);
                    };
                    twist = (angle(l) - angle(r)) / rate;
                }
                (a == 0 ? twist_front : twist_rear) = twist;
            }
        }
        return measure_setup(sim, car);
    };

    const std::vector<Adjustment> free = adjustments_for(work);
    SetupState state = settled(true);
    report.before = state;
    Real weight = 0.0;
    for (const Real f : state.load) weight += f;
    const std::vector<Target> targets = targets_of(spec, weight, mean_rate(spec));
    const Index n = static_cast<Index>(free.size()), m = static_cast<Index>(targets.size());

    const auto residual = [&](const SetupState& s) {
        VecX r(m);
        for (Index i = 0; i < m; ++i) {
            const Target& t = targets[static_cast<std::size_t>(i)];
            r(i) = t.scale * (t.value(s) - t.target);
        }
        return r;
    };
    const auto met = [&](const SetupState& s) {
        for (const Target& t : targets) {
            if (!(std::abs(t.value(s) - t.target) <= t.tolerance)) return false;
        }
        return true;
    };
    const auto missed = [&](const SetupState& s) {
        std::string out;
        for (const Target& t : targets) {
            if (std::abs(t.value(s) - t.target) <= t.tolerance) continue;
            out += (out.empty() ? "" : "; ") + t.name + " " + number(t.value(s)) + " for " + number(t.target) + " " + t.unit;
        }
        return out;
    };

    constexpr int kMaxIterations = 30;
    constexpr Real kStep = 1e-4;       // of the differences [m]
    constexpr Real kLongest = 0.02;    // the largest change of an adjustment in one iteration [m]
    while (!met(state)) {
        MBD_THROW_IF(report.iterations >= kMaxIterations,
                     "MBD-V013: solve_setup: the targets are not met after " + std::to_string(kMaxIterations)
                         + " iterations: " + missed(state));
        ++report.iterations;
        // How each adjustment moves each target, by differences of the settled car.
        MatX J(m, n);
        const VecX r = residual(state);
        for (Index k = 0; k < n; ++k) {
            ShimStack& stack = *free[static_cast<std::size_t>(k)].stack;
            const Real at = stack.setup;
            stack.setup = at + kStep;
            J.col(k) = (residual(settled(false)) - r) / kStep;
            stack.setup = at;
        }
        // The least change that meets the targets to first order.
        const MatX A = J * J.transpose();
        kernel::RankRevealingLDLT ldlt(m);
        ldlt.compute(A);
        MBD_THROW_IF(ldlt.rank() < m,
                     "MBD-V013: solve_setup: the targets depend on each other: " + std::to_string(m) + " targets, of which "
                         + std::to_string(ldlt.rank()) + " can be met independently by the car's adjustments ("
                         + missed(state) + " so far)");
        VecX y(m);
        ldlt.solve(r, y);
        VecX step = -(J.transpose() * y);
        const Real longest = step.cwiseAbs().maxCoeff();
        if (longest > kLongest) step *= kLongest / longest;
        // Halved until the targets come nearer (or the car settles at all).
        const Real before = r.norm();
        std::vector<Real> at;
        for (const Adjustment& a : free) at.push_back(a.stack->setup);
        const VecX start = last;
        bool better = false;
        std::string fault;
        for (int half = 0; half < 8 && !better; ++half) {
            for (Index k = 0; k < n; ++k) {
                free[static_cast<std::size_t>(k)].stack->setup = at[static_cast<std::size_t>(k)] + step(k);
            }
            last = start;
            try {
                const SetupState next = settled(true);
                if (residual(next).norm() < before || met(next)) {
                    state = next;
                    better = true;
                }
            } catch (const MbdError& e) {
                fault = e.what();
            }
            step *= 0.5;
        }
        MBD_THROW_IF(!better, "MBD-V013: solve_setup: the targets cannot be approached further: " + missed(state)
                                  + (fault.empty() ? "" : " (the car with the next adjustments: " + fault + ")"));
    }
    report.after = state;

    VehicleTemplate out = spec;
    out.front_axle.shims = work.front_axle.shims;
    out.rear_axle.shims = work.rear_axle.shims;
    for (const Target& t : targets) report.targets.push_back({t.name, t.unit, t.target, t.value(state)});
    for (const Adjustment& a : free) report.adjustments.emplace_back(a.path, a.stack->change());
    if (!targets.empty()) {
        for (int a = 0; a < 2; ++a) {
            AxleConfig& ax = a == 0 ? out.front_axle : out.rear_axle;
            if (ax.k_arb <= 0.0 && ax.c_arb <= 0.0) continue;
            ax.shims.bar.setup = ax.shims.bar.design + (a == 0 ? twist_front : twist_rear);
            report.adjustments.emplace_back(std::string(a == 0 ? "front" : "rear") + "_axle.shims.bar.setup",
                                            ax.shims.bar.change());
        }
    }
    if (report_out != nullptr) *report_out = report;
    return out;
}

std::ostream& operator<<(std::ostream& os, const SetupReport& r)
{
    char b[200];
    const auto line = [&](const char* format, auto... x) {
        std::snprintf(b, sizeof b, format, x...);
        os << b << "\n";
    };
    line("Setup: %d targets met in %d iterations (the car settled %d times)", static_cast<int>(r.targets.size()),
         r.iterations, r.settled);
    if (!r.targets.empty()) line("  %-34s %14s %14s", "target", "asked", "met");
    for (const SetupResult& t : r.targets) line("  %-34s %14.7g %14.7g %s", t.name.c_str(), t.target, t.value, t.unit.c_str());
    if (!r.adjustments.empty()) line("  %-44s %12s", "adjustment", "change [mm]");
    for (const auto& a : r.adjustments) line("  %-44s %12.4f", a.first.c_str(), 1000.0 * a.second);
    const auto car = [&](const char* name, const SetupState& s) {
        line("  %s: ride heights %.2f and %.2f mm, roll %.4f, pitch %.4f deg, cross weight %.3f %%", name,
             1000.0 * s.ride_height_front, 1000.0 * s.ride_height_rear, s.roll * 180.0 / pi, s.pitch * 180.0 / pi,
             100.0 * s.cross_weight);
        line("    %-4s %10s %10s %10s %12s %12s", "", "load [N]", "toe [deg]", "camber [deg]", "spring [mm]", "spring [N]");
        for (std::size_t c = 0; c < 4; ++c) {
            line("    %-4s %10.1f %10.4f %10.4f %12.2f %12.1f", corner_names[c], s.load[c], s.toe[c] * 180.0 / pi,
                 s.camber[c] * 180.0 / pi, 1000.0 * s.spring_length[c], s.spring_force[c]);
        }
    };
    car("before", r.before);
    car("after", r.after);
    return os;
}

} // namespace mbd
