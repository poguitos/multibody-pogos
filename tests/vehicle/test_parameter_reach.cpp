// Task 8.6 (D82): every parameter reaches the model. Each parameter of each
// reference car (cars/) is moved up and down, and the car built from it must
// answer differently; what legitimately changes nothing is listed below, each
// with its reason, and a listed parameter that does change something fails too
// (D42, from a review of code in which parameters were stored, documented and
// never read).
//
// What a car answers is not its data, read back, but what the built model does
// with it (`answer`): its accelerations, its constraints' residuals and its
// elements' rates at states far apart (wheels lifted and pressed into their
// stops, the rack at its stop, every gear, wheels rolling, slipping and
// locked), and the engine's torque and the decisions of its gearbox and its
// anti-lock controller over sweeps of speed and slip. Nothing is integrated in
// time: a car answers in about two milliseconds.
//
// A parameter that nothing reads changes no bit of the answer, however the rest
// is computed. One that matters changes something: by how much is measured
// relative to the largest value of its block (a body's accelerations, a
// constraint's residuals, an element's rates; a block of near-zero values by
// 1e-4 of the largest of its family), and counts from kCounts = 1e-9. The
// moves are of 5 % (1 mm for a point, 0.02 rad for a direction). The smallest
// change counted, and the largest that was not, are printed.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mbd/forces/magic_formula.hpp"
#include "mbd/forces/simple_tyres.hpp"
#include "mbd/forces/tire.hpp"
#include "mbd/io/tir_file.hpp"
#include "mbd/io/vehicle_file.hpp"
#include "mbd/kernel/algorithms.hpp"
#include "mbd/kernel/simulator.hpp"
#include "mbd/vehicle/parameters.hpp"
#include "mbd/vehicle/setup.hpp"
#include "mbd/vehicle/vehicle.hpp"

using namespace mbd;
namespace fs = std::filesystem;

namespace {

const fs::path repository = fs::path(__FILE__).parent_path().parent_path().parent_path();

VehicleTemplate reference_car(const std::string& name)
{
    return io::load_vehicle((repository / "cars" / name / (name + ".json")).string());
}

// ============================================================================
// What a car answers
// ============================================================================

struct Block {
    int family{0};          ///< Blocks of one family are of one kind and state
    std::vector<Real> v;
};

struct Answer {
    std::string refused;    ///< Why the car could not be built, when it could not
    std::vector<Block> blocks;
    std::vector<int> decisions;

    void add(int family, const Eigen::Ref<const VecX>& values)
    {
        blocks.push_back({family, std::vector<Real>(values.data(), values.data() + values.size())});
    }
};

/// A number in [-1, 1] from two indices: the same on every machine.
Real noise(std::uint64_t a, std::uint64_t b)
{
    std::uint64_t z = a * 0x9E3779B97F4A7C15ull + b * 0xC2B2AE3D27D4EB4Full + 0x165667B19E3779F9ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return 2.0 * (static_cast<Real>(z >> 11) / 9007199254740992.0) - 1.0;
}

/// A state to be answered at.
struct State {
    Real amplitude;         ///< Of the joints' displacements from the design position, at random [m, rad]
    Real rates;             ///< Of the joints' rates, at random [m/s, rad/s]
    Real speed;             ///< The chassis's [m/s]
    Real spin;              ///< The wheels' [rad/s]
    Real engine;            ///< The engine's speed [rad/s]
    Real throttle, brake;
    bool locked{false};     ///< The brakes hold the wheels
    bool coupled{false};    ///< The engine's speed is the gearbox's input's, and `engine` more
    Real uniform{0.0};      ///< Every joint's displacement besides, but the chassis's: one side up, the other down
    Real lower{0.0};        ///< The chassis is so much lower [m]
};

const std::vector<State> states{
    {0.002, 0.5, 20.0, 62.0, 300.0, 0.7, 0.3},
    {0.02, 0.5, 30.0, 95.0, 500.0, 1.0, 0.0},
    {0.05, 1.0, 12.0, 45.0, 250.0, 0.5, 0.6},
    {0.25, 1.0, 25.0, 80.0, 400.0, 0.8, 0.0},
    {0.25, 1.0, 40.0, 130.0, 650.0, 1.0, 0.0},
    {0.15, 0.5, 8.0, 20.0, 60.0, 0.2, 1.0},
    {0.35, 0.5, 15.0, 55.0, 900.0, 0.6, 0.2},
    {0.02, 0.3, 60.0, 180.0, 1150.0, 1.0, 0.0},
    {0.002, 0.1, 1.0, 1.5, 50.0, 0.0, 0.1},
    {0.01, 0.2, 5.0, 8.0, 100.0, 0.9, 0.0},
    {0.03, 0.5, 35.0, 30.0, 750.0, 1.0, 0.0},
    {0.004, 0.2, 18.0, 250.0, 200.0, 1.0, 0.0},
    {0.0005, 0.001, 0.0, 0.0, 80.0, 0.0, 0.8, true},             // at rest, held by the brakes
    {0.01, 0.2, 15.0, 45.0, 1.0, 0.5, 0.0, false, true},         // the clutch nearly closed
    {0.01, 0.2, 15.0, 45.0, -2.0, 0.5, 0.0, false, true},
    {0.01, 0.5, 20.0, 60.0, 300.0, 0.5, 0.0, false, false, 0.35},   // into the stops
    {0.01, 0.5, 20.0, 60.0, 300.0, 0.5, 0.0, false, false, -0.35},
    {0.01, 0.2, 30.0, 90.0, 300.0, 0.5, 0.0, false, false, 0.0, 0.65},   // the body on the road
};

Answer answer(const VehicleTemplate& spec)
{
    Answer out;
    kernel::System sys;
    Vehicle car;
    try {
        car = build_vehicle(sys, spec);
    } catch (const MbdError& e) {
        out.refused = e.what();
        return out;
    }
    kernel::Simulator sim(sys);
    car.connect(sim);
    car.put_at_design(sim);
    car.set_speed(sim, 20.0);   // the brakes and the drive start from rolling wheels
    const kernel::Model& model = sys.model;
    const VecX q0 = sim.q;
    const int gears = car.powertrain ? static_cast<int>(car.powertrain->params.gear_ratios.size())
                                     : static_cast<int>(car.drivetrain->params.gearbox.ratios.size());
    if (car.spec.steering.input == SteeringInput::WheelTorque && car.column.command) {
        car.set_steering_torque(3.0);
    } else {
        car.set_steering(0.03);
    }

    const int chassis_v = model.idx_v[static_cast<std::size_t>(car.chassis_body)];
    VecX q(model.nq), dq(model.nv), v(model.nv), x(sim.x.size());
    kernel::Data data(model);
    const auto evaluate = [&](std::size_t k, int family, Real t, int gear = 0) {
        const State& s = states[k];
        for (int i = 0; i < model.nv; ++i) {
            dq(i) = s.amplitude * noise(k, static_cast<std::uint64_t>(i)) + (i < chassis_v || i > chassis_v + 5 ? s.uniform : 0.0);
            v(i) = s.rates * noise(k + 1000, static_cast<std::uint64_t>(i));
        }
        dq(chassis_v + 5) -= s.lower;
        v(chassis_v + 3) += s.speed;
        for (const VehicleCorner& c : car.corners) {
            v(model.idx_v[static_cast<std::size_t>(c.wheel_body)]) += s.spin;
        }
        kernel::integrate(model, q0, dq, 1.0, q);
        if (car.powertrain) car.powertrain->gear = gear > 0 ? gear : 1 + static_cast<int>(k) % gears;
        if (car.drivetrain) car.drivetrain->current_gear = gear > 0 ? gear : 1 + static_cast<int>(k) % gears;
        x.setZero();
        for (std::size_t e = 0; e < sim.state_elements().size(); ++e) {
            const kernel::StateElement* element = sim.state_elements()[e];
            auto xe = x.segment(sim.state_offset(e), element->size());
            for (int i = 0; i < element->size(); ++i) xe(i) = noise(k + 2000, static_cast<std::uint64_t>(e * 64 + i));
            if (car.powertrain && element == car.powertrain.get()) {
                const Powertrain& p = *car.powertrain;
                xe *= 0.2;
                const bool engine = p.engine_index() >= 0;
                for (int a = 0; a < 2; ++a) {
                    const int i = p.carrier_index(a);
                    if (i < 0) continue;
                    xe(i) = engine ? s.spin + (s.coupled ? 0.0 : xe(i)) : s.engine / p.total_ratio() + 0.7 * a;
                }
                if (engine) xe(p.engine_index()) = s.engine + (s.coupled ? s.spin * p.total_ratio() : 0.0);
            } else if (car.brakes && element == car.brakes.get()) {
                xe.array() = 4e6 * (1.0 + 0.2 * xe.array());
            } else {
                xe *= 0.004;
            }
        }
        car.set_throttle(s.throttle);
        car.set_brake(s.brake);
        if (car.brakes) car.brakes->locked.fill(s.locked);
        if (car.drivetrain) car.drivetrain->wheel_locked.fill(s.locked);
        const VecX& a = sim.acceleration(q, v, x, t);
        for (int b = 1; b < model.nbodies(); ++b) {
            const std::size_t i = static_cast<std::size_t>(b);
            if (model.nvs[i] > 0) out.add(family, a.segment(model.idx_v[i], model.nvs[i]));
        }
        for (std::size_t e = 0; e < sim.state_elements().size(); ++e) {
            out.add(family + 1, sim.state_rates().segment(sim.state_offset(e), sim.state_elements()[e]->size()));
        }
        // What is carried besides: the tyres' loads and torques, the column's.
        VecX carried(4);
        for (std::size_t c = 0; c < 4; ++c) carried(static_cast<Index>(c)) = car.corners[c].tire->get_vertical_force();
        out.add(family + 2, carried);
    };
    for (std::size_t k = 0; k < states.size(); ++k) {
        evaluate(k, static_cast<int>(8 * k), 0.0);
        kernel::forward_kinematics(model, data, q, v, VecX::Zero(model.nv));
        for (const auto& c : sys.constraints) {
            VecX phi(c->size()), nu(c->size()), gamma(c->size());
            MatX J = MatX::Zero(c->size(), model.nv);
            c->calc(model, data, 0.0, phi, J, nu, gamma);
            out.add(static_cast<int>(8 * k) + 3, phi);
        }
    }

    for (int g = 1; g <= gears; ++g) evaluate(9, 5000 + 8 * g, 0.0, g);   // every gear, at a low speed

    // The gearbox's decisions over the engine's speed, the engine's and the
    // driveline's rates over it, and how long a shift takes: the same state
    // some times into one.
    if (car.powertrain) {
        Powertrain& p = *car.powertrain;
        std::size_t e = 0;
        while (sim.state_elements()[e] != car.powertrain.get()) ++e;
        p.throttle = 0.3;
        std::vector<Real> rates;
        for (const int gear : {1, 2}) {
            for (int i = 0; i <= 300; ++i) {
                p.start(sim);
                p.gear = gear;
                auto xe = sim.x.segment(sim.state_offset(e), p.size());
                const Real w = 5.0 * i;
                if (p.engine_index() >= 0) {
                    xe(p.engine_index()) = w;
                } else {
                    for (int a = 0; a < 2; ++a) {
                        if (p.carrier_index(a) >= 0) xe(p.carrier_index(a)) = w / p.total_ratio();
                    }
                }
                if (gear == 1) {
                    VecX xd(p.size());
                    p.rates(sim, 0.0, xe, xd);
                    rates.push_back(p.engine_index() >= 0 ? xd(p.engine_index()) : xd(std::max(p.carrier_index(0), p.carrier_index(1))));
                }
                p.end_step(sim, 0.0, xe);
                out.decisions.push_back(p.shifting() ? 1 : 0);
                if (gear == 1 && i == 290 && p.shifting()) {
                    for (const Real t : {0.01, 0.02, 0.04}) evaluate(0, 10000 + static_cast<int>(1000.0 * t), t);
                }
            }
        }
        out.add(20000, Eigen::Map<const VecX>(rates.data(), static_cast<Index>(rates.size())));
        p.start(sim);
    }
    // The simple drivetrain's, over the wheels' spin.
    if (car.drivetrain && !car.powertrain) {
        car.set_speed(sim, 20.0);
        for (int i = 0; i <= 200; ++i) {
            for (const VehicleCorner& c : car.corners) sim.v(model.idx_v[static_cast<std::size_t>(c.wheel_body)]) = 0.5 * i;
            sim.refresh();
            car.drivetrain->current_gear = std::min(2, gears);
            car.drivetrain->end_step(sim, 0.0, sim.x.segment(0, 0));
            out.decisions.push_back(car.drivetrain->current_gear);
        }
    }
    // The anti-lock controller's, over the slip at 20 m/s, up and down again,
    // and over the speed at a large slip.
    if (car.brakes) {
        BrakeSystem& b = *car.brakes;
        std::size_t e = 0;
        while (sim.state_elements()[e] != car.brakes.get()) ++e;
        b.start(sim);
        auto xe = sim.x.segment(sim.state_offset(e), b.size());
        const auto decide = [&](Real Vx, Real slip) {
            for (VehicleCorner& c : car.corners) {
                c.tire->last_Vx = Vx;
                c.tire->last_Vsx = slip * Vx;
            }
            b.end_step(sim, 0.0, xe);
            out.decisions.push_back(b.releasing[0] ? 1 : 0);
        };
        for (int i = 0; i <= 250; ++i) decide(20.0, 0.001 * i);
        for (int i = 250; i >= 0; --i) decide(20.0, 0.001 * i);
        for (int i = 0; i <= 200; ++i) decide(0.02 * i, 0.9);
    }
    return out;
}

/// How far two answers are from each other: the largest difference of a value,
/// relative to its block (see the top); infinite for another size or decision.
Real difference(const Answer& a, const Answer& b)
{
    const Real infinite = std::numeric_limits<Real>::infinity();
    if (a.blocks.size() != b.blocks.size() || a.decisions != b.decisions) return infinite;
    std::map<int, Real> largest;
    const auto norm = [](const std::vector<Real>& v) {
        Real n = 0.0;
        for (const Real x : v) n = std::max(n, std::abs(x));
        return n;
    };
    for (const Block& k : a.blocks) largest[k.family] = std::max(largest[k.family], norm(k.v));
    Real d = 0.0;
    for (std::size_t k = 0; k < a.blocks.size(); ++k) {
        const Block &x = a.blocks[k], &y = b.blocks[k];
        if (x.v.size() != y.v.size()) return infinite;
        const Real scale = std::max({norm(x.v), 1e-4 * largest[x.family], 1e-12});
        for (std::size_t i = 0; i < x.v.size(); ++i) d = std::max(d, std::abs(x.v[i] - y.v[i]) / scale);
    }
    return d;
}

// ============================================================================
// The moves
// ============================================================================

struct Move {
    std::string path;        ///< The parameter's, with the component of a point: "front_axle.wheel_centre.x"
    std::string how;
    std::function<void(VehicleTemplate&)> apply;
};

/// A step for a value of zero, or for one that is infinite (none), by its unit.
Real step_of(const std::string& unit)
{
    static const std::map<std::string, Real> steps{
        {"m", 0.002},       {"rad", 0.01},          {"1", 0.05},      {"kg", 1.0},         {"kg m^2", 0.5},
        {"N/m", 1e5},       {"N s/m", 200.0},       {"m^2", 0.1},     {"W", 5e4},          {"Pa", 2e6},
        {"N m", 20.0},      {"N m s", 5.0},         {"N m/rad", 1e3}, {"N m s/rad", 5.0},  {"1/rad^n", 2.0},
        {"rad/s", 20.0}};
    const auto it = steps.find(unit);
    if (it == steps.end()) throw std::runtime_error("no step for the unit '" + unit + "'");
    return it->second;
}

std::vector<Move> moves_of(const VehicleTemplate& t)
{
    std::vector<Move> out;
    const auto set = [&](const std::string& path, const std::string& how, const ParameterValue& value,
                         const std::string& component = "") {
        out.push_back({path + component, how, [path, value](VehicleTemplate& car) { set_parameter(car, path, value); }});
    };
    for (const ParameterInfo& p : parameters(t)) {
        const ParameterValue value = get_parameter(t, p.path);
        switch (p.kind) {
            case ParameterKind::Number: {
                const Real x = std::get<Real>(value);
                if (std::isinf(x)) {
                    set(p.path, "given", p.unit == "m" ? 0.02 : step_of(p.unit));
                    break;
                }
                const Real step = x != 0.0 ? 0.05 * std::abs(x) : step_of(p.unit);
                const bool most_one = p.range == ParameterRange::Fraction || p.range == ParameterRange::PositiveFraction;
                const bool least_zero = p.range != ParameterRange::Any;
                if (!most_one || x + step <= 1.0) set(p.path, "up", x + step);
                if (!least_zero || x - step >= 0.0) set(p.path, "down", x - step);
                break;
            }
            case ParameterKind::Point: {
                const Vec3 x = std::get<Vec3>(value);
                if (p.range == ParameterRange::Direction) {
                    // Turned about two axes across it: its length does nothing.
                    const Vec3 u = x.normalized();
                    const Vec3 a = u.cross(std::abs(u.z()) < 0.9 ? Vec3::UnitZ() : Vec3::UnitX()).normalized();
                    for (const Vec3& axis : {a, Vec3(u.cross(a))}) {
                        for (const Real angle : {0.02, -0.02}) {
                            set(p.path, angle > 0.0 ? "turned up" : "turned down",
                                Vec3(Eigen::AngleAxisd(angle, axis) * x));
                        }
                    }
                    break;
                }
                for (int i = 0; i < 3; ++i) {
                    for (const Real d : {0.001, -0.001}) {
                        Vec3 y = x;
                        y(i) += d;
                        const std::string component = std::string(".") + "xyz"[i];
                        set(p.path, d > 0.0 ? "up" : "down", y, component);
                    }
                }
                break;
            }
            case ParameterKind::Flag: set(p.path, "flipped", !std::get<bool>(value)); break;
            case ParameterKind::Choice:
                for (const std::string& other : p.choices) {
                    if (other != std::get<std::string>(value)) set(p.path, "to " + other, other);
                }
                break;
            case ParameterKind::Text: set(p.path, "changed", std::get<std::string>(value) + "x"); break;
        }
    }
    return out;
}

/// `text` against a pattern in which each * stands for anything, each ? for
/// one character.
bool matches(const std::string& pattern, const std::string& text)
{
    std::size_t p = 0, t = 0, star = std::string::npos, from = 0;
    while (t < text.size()) {
        if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            from = t;
        } else if (p < pattern.size() && (pattern[p] == text[t] || pattern[p] == '?')) {
            ++p;
            ++t;
        } else if (star != std::string::npos) {
            p = star + 1;
            t = ++from;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') ++p;
    return p == pattern.size();
}

/// What of a car changes nothing, and why: paths, * for anything.
struct Exception {
    std::string pattern, reason;
};

constexpr Real kCounts = 1e-9;

struct Findings {
    std::vector<std::string> unread;       ///< Changes nothing, and is not listed
    std::vector<std::string> not_unread;   ///< Listed as changing nothing, but does
    std::vector<std::string> unused;       ///< Listed, but no parameter of the car that changes nothing is so called
    std::vector<std::string> odd;          ///< Moved a little and refused
    std::set<std::string> reached;         ///< What does change something, its axle and its place in a list left out
    int moves{0};
    Real smallest{std::numeric_limits<Real>::infinity()}, largest{0.0};
    std::string smallest_of, largest_of;
    std::map<std::string, int> refused;
};

/// A path without its axle and its place in a list: "axle.k_spring".
std::string general(const std::string& path)
{
    std::string out;
    bool in = false;
    for (const char c : path) {
        if (c == '[') in = true;
        if (!in) out += c;
        if (c == ']') {
            in = false;
            out += "[]";
        }
    }
    for (const char* axle : {"front_axle.", "rear_axle."}) {
        if (out.rfind(axle, 0) == 0) out = "axle." + out.substr(std::string(axle).size());
    }
    return out;
}

Findings reach(const VehicleTemplate& car, const std::vector<Exception>& unchanged, const std::vector<Move>& moves)
{
    Findings f;
    f.moves = static_cast<int>(moves.size());
    const Answer base = answer(car);
    REQUIRE(base.refused.empty());
    REQUIRE(difference(base, answer(car)) == 0.0);
    const auto moved = [&](const Move& m) {
        VehicleTemplate t = car;
        m.apply(t);
        return answer(t);
    };
    const auto name = [](const Move& m) { return m.path + " " + m.how; };

    // Those listed as changing nothing: all of a rule moved together, up and
    // down, must leave every bit of the answer as it was. Only if not, each.
    std::vector<std::vector<Move>> of_rule(unchanged.size());
    std::vector<Move> rest;
    for (const Move& m : moves) {
        std::size_t rule = 0;
        while (rule < unchanged.size() && !matches(unchanged[rule].pattern, m.path)) ++rule;
        if (rule < unchanged.size()) {
            of_rule[rule].push_back(m);
        } else {
            rest.push_back(m);
        }
    }
    for (std::size_t rule = 0; rule < unchanged.size(); ++rule) {
        if (of_rule[rule].empty()) {
            f.unused.push_back(unchanged[rule].pattern + " (" + unchanged[rule].reason + ")");
            continue;
        }
        bool together = true;
        for (const bool up : {true, false}) {
            VehicleTemplate t = car;
            for (const Move& m : of_rule[rule]) {
                const bool down = m.how.find("down") != std::string::npos;
                if (up != down) m.apply(t);
            }
            const Answer a = answer(t);
            together = together && a.refused.empty() && difference(base, a) == 0.0;
        }
        if (together) continue;
        for (const Move& m : of_rule[rule]) {
            const Answer a = moved(m);
            if (!a.refused.empty()) {
                f.not_unread.push_back(name(m) + ": " + a.refused);
                continue;
            }
            const Real d = difference(base, a);
            if (d > kCounts) f.not_unread.push_back(name(m) + " (" + std::to_string(d) + ")");
        }
    }

    for (const Move& m : rest) {
        const Answer a = moved(m);
        if (!a.refused.empty()) {
            // Read, and refused. A choice or a flag may well ask for what there
            // is not, with a code; a number moved is refused only so:
            static const std::vector<std::array<std::string, 2>> allowed{
                {"MBD-V008", "*inertia.*"},                // no body's tensor: a box's, or none, with one entry moved
                {"MBD-V013", "*.shims.*"},                 // an adjustment the suspension does not have
                {"MBD-V002", "*.wheel_centre_right.*"},    // a solid axle's wheels are mirror images
                {"MBD-V011", "*_travel"},                  // a simple corner has no stops
                {"MBD-V011", "*.top_mount_stiffness"}};    // nor a top mount
            const std::string code = a.refused.substr(0, 8);
            ++f.refused[code];
            const bool choice = m.how == "flipped" || m.how.rfind("to ", 0) == 0;
            bool expected = choice && code.rfind("MBD-", 0) == 0;
            for (const auto& r : allowed) expected = expected || (code == r[0] && matches(r[1], m.path));
            if (!expected) f.odd.push_back(name(m) + ": " + a.refused);
            continue;
        }
        const Real d = difference(base, a);
        if (d > kCounts) {
            f.reached.insert(general(m.path));
            if (d < f.smallest) {
                f.smallest = d;
                f.smallest_of = name(m);
            }
        } else {
            if (d > f.largest) {
                f.largest = d;
                f.largest_of = name(m);
            }
            std::ostringstream text;
            text << name(m) << " (" << d << ")";
            f.unread.push_back(text.str());
        }
    }
    return f;
}

std::string lines(const std::vector<std::string>& v)
{
    std::string out;
    for (const std::string& s : v) out += "\n  " + s;
    return out;
}

void check(const std::string& name, const Findings& f, double seconds)
{
    std::cout << name << ": " << f.moves << " moves in " << seconds << " s; smallest change counted " << f.smallest << " ("
              << f.smallest_of << "), largest not counted " << f.largest;
    for (const auto& r : f.refused) std::cout << "; refused with " << r.first << ": " << r.second;
    std::cout << "\n";
    INFO(name);
    INFO("Parameters that nothing reads, and that are not listed:" << lines(f.unread));
    CHECK(f.unread.empty());
    INFO("Parameters that are listed as changing nothing, but do:" << lines(f.not_unread));
    CHECK(f.not_unread.empty());
    INFO("Listed, but there is no such parameter:" << lines(f.unused));
    CHECK(f.unused.empty());
    INFO("Moved a little, and refused:" << lines(f.odd));
    CHECK(f.odd.empty());
}

// ============================================================================
// What legitimately changes nothing
// ============================================================================

using Rules = std::vector<Exception>;

Rules operator+(Rules a, const Rules& b)
{
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

const Rules names{{"name", "the car's name, in its bodies' names only"}};
const Rules mass_names{{"chassis.lumped_masses[*].name", "a lumped mass's name, in messages only"}};
const Rules targets{{"setup.*", "what solve_setup seeks, not what is built: the next test"}};
const Rules tensor_given{{"chassis.half_extents.*", "the inertia is given: the box's is not read"}};

/// The tables and the masses an axle's suspension does not have.
Rules not_used(const std::string& axle, SuspensionType type, bool pushrod = false)
{
    Rules r;
    const std::array<std::pair<SuspensionType, std::string>, 4> tables{{{SuspensionType::DoubleWishbone, "dwb"},
                                                                        {SuspensionType::McPherson, "mcpherson"},
                                                                        {SuspensionType::FiveLink, "five_link"},
                                                                        {SuspensionType::TrailingArm, "trailing_arm"}}};
    for (const auto& t : tables) {
        if (t.first == type) continue;
        r.push_back({axle + "." + t.second + ".*", "another suspension's table"});
        r.push_back({axle + "." + t.second + "_right.*", "another suspension's table"});
    }
    if (type != SuspensionType::SolidAxle) {
        r.push_back({axle + ".solid_axle.*", "another suspension's table"});
        r.push_back({axle + ".axle_mass", "there is no solid axle"});
    }
    if (type == SuspensionType::DoubleWishbone) {
        for (const std::string& table : {axle + ".dwb", axle + ".dwb_right"}) {
            if (pushrod) {
                r.push_back({table + ".spring_*", "a coil-over's mounts: the spring unit is a pushrod's"});
            } else {
                r.push_back({table + ".pushrod_*", "a pushrod's points: the spring unit is a coil-over"});
                r.push_back({table + ".rocker_*", "a rocker's points: the spring unit is a coil-over"});
            }
        }
    }
    if (!pushrod) r.push_back({axle + ".rocker_mass", "there is no rocker"});
    if (type != SuspensionType::DoubleWishbone) r.push_back({axle + ".upper_arm_mass", "there is no upper arm"});
    if (type == SuspensionType::FiveLink || type == SuspensionType::SolidAxle || type == SuspensionType::Simple) {
        r.push_back({axle + ".arm_mass", "there is no arm, or no link with a mass of its own"});
    }
    if (type == SuspensionType::SolidAxle || type == SuspensionType::Simple) {
        r.push_back({axle + ".upright_mass", "there is no upright"});
    }
    if (type != SuspensionType::Simple) {
        r.push_back({axle + ".carrier_mass", "a simple corner's: a linkage's is its upright's"});
        r.push_back({axle + ".spring_rest_length", "a simple corner's: the builder finds a linkage's"});
    }
    return r;
}

Rules axle_rule(const std::string& axle, const std::string& what, const std::string& why)
{
    return {{axle + "." + what, why}};
}

Rules no_bar_links(const std::string& axle)
{
    const std::string why = "the anti-roll bar has no drop links";
    return {{axle + ".arb_links.bearing.*", why},
            {axle + ".arb_links.arm_end.*", why},
            {axle + ".arb_links.link_lower.*", why},
            {axle + ".arb_links.arm_mass", why}};
}

const Rules no_drivetrain{{"drivetrain.*", "the car has a powertrain and a brake system in its place"}};
const Rules no_column{{"steering.max_steer_angle", "the rack's stops come with a steering wheel: the rack's travel is prescribed"},
                      {"steering.steering_ratio", "there is no steering column"},
                      {"steering.column_*", "there is no steering column"},
                      {"steering.wheel_inertia", "there is no steering column"},
                      {"steering.pinion_inertia", "there is no steering column"},
                      {"steering.stop_stiffness", "the rack's stops come with a steering wheel"}};
const Rules no_map_points{{"chassis.aero_rear_point.*", "a map's: the constant model has the front height only"}};
const Rules no_height{{"chassis.aero_h_ref", "aero_dClA_dh is zero: the downforce does not depend on the height"},
                      {"chassis.aero_front_point.*", "aero_dClA_dh is zero: the height is not read"}};
const Rules drag_only{{"chassis.aero_cop.x", "a drag along X, moved along its own line"}};
const Rules not_awd{{"powertrain.front_share", "one axle is driven"},
                    {"powertrain.centre_viscous", "one axle is driven"}};
const Rules no_converter{{"powertrain.converter_*", "there is no torque converter"}};
const Rules no_clutch{{"powertrain.clutch_*", "there is no clutch"}};
const Rules no_isolator{{"powertrain.isolator.A", "there is no isolator: its stiffness is zero"},
                        {"powertrain.isolator.beta", "there is no isolator"},
                        {"powertrain.isolator.gamma", "there is no isolator"},
                        {"powertrain.isolator.n", "there is no isolator"}};
const Rules open{{"powertrain.lsd_*", "the differential is not a limited-slip one"},
                 {"powertrain.differential", "a limited-slip differential without its terms is an open one"}};
const Rules manual{{"powertrain.shift_*", "the driver's gear takes effect at once"}};
const Rules no_abs{{"brake_system.abs_*", "there is no anti-lock controller"}};
const Rules no_knee{{"brake_system.rear_slope", "there is no proportioning valve"}};

struct Reference {
    std::string name;
    VehicleTemplate car;
    Rules unchanged;
};

const std::string F = "front_axle", R = "rear_axle";

std::vector<Reference> references()
{
    const Rules common = names + targets;
    return {
        {"sedan", reference_car("sedan"),
         common + mass_names + tensor_given + not_used(F, SuspensionType::McPherson) + not_used(R, SuspensionType::FiveLink)
             + axle_rule(F, "c_damper", "a damper curve is given") + axle_rule(R, "c_damper", "a damper curve is given")
             + no_height + no_map_points + drag_only + no_drivetrain + no_clutch + not_awd + open},
        {"sports_car", reference_car("sports_car"),
         common + mass_names + not_used(F, SuspensionType::DoubleWishbone) + not_used(R, SuspensionType::DoubleWishbone)
             + axle_rule(F, "k_spring", "a spring curve is given") + axle_rule(R, "k_spring", "a spring curve is given")
             + axle_rule(F, "c_damper", "a damper curve is given") + axle_rule(R, "c_damper", "a damper curve is given")
             + no_bar_links(F) + no_bar_links(R) + no_map_points + no_drivetrain + no_converter + not_awd + no_isolator
             + manual + no_knee},
        {"formula", reference_car("formula"),
         common + mass_names + tensor_given + not_used(F, SuspensionType::DoubleWishbone, true)
             + not_used(R, SuspensionType::DoubleWishbone, true) + axle_rule(F, "c_damper", "a damper curve is given")
             + axle_rule(R, "c_damper", "a damper curve is given")
             + axle_rule(F, "rebound_travel", "there is no rebound stop: its curve is zero")
             + axle_rule(R, "rebound_travel", "there is no rebound stop: its curve is zero")
             + Rules{{"chassis.CdA", "a map is given"},
                     {"chassis.ClA", "a map is given"},
                     {"chassis.aero_cop.*", "a map is given"},
                     {"chassis.aero_h_ref", "a map is given"},
                     {"chassis.aero_dClA_dh", "a map is given"}}
             + no_drivetrain + no_converter + not_awd + no_isolator + no_abs + no_knee},
        {"hmmwv", reference_car("hmmwv"),
         common + tensor_given + not_used(F, SuspensionType::DoubleWishbone) + not_used(R, SuspensionType::DoubleWishbone)
             + axle_rule(F, "k_spring", "a spring curve is given") + axle_rule(R, "k_spring", "a spring curve is given")
             + axle_rule(F, "bump_travel", "there is no bump stop: its curve is zero")
             + axle_rule(R, "bump_travel", "there is no bump stop: its curve is zero")
             + axle_rule(F, "rebound_travel", "there is no rebound stop: its curve is zero")
             + axle_rule(R, "rebound_travel", "there is no rebound stop: its curve is zero")
             + axle_rule(F, "shims.bar.*", "there is no anti-roll bar")
             + axle_rule(R, "shims.bar.*", "there is no anti-roll bar") + no_bar_links(F) + no_bar_links(R) + no_height
             + no_map_points + drag_only + no_column
             + Rules{{"drivetrain.engine.inertia", "the simple drivetrain's engine turns with the wheels, without an "
                                                   "inertia (D62): EngineMap::from reads it"}}},
    };
}

/// What no reference car has: two cars for the rest. A truck with trailing
/// arms in front and a solid axle behind, not steered; and a car of simple
/// corners, every wheel driven by one motor.
std::vector<Reference> other_cars()
{
    VehicleTemplate truck;
    truck.name = "truck";
    truck.chassis.com = Vec3(-1.35, 0.0, 0.55);
    truck.front_axle.suspension_type = SuspensionType::TrailingArm;
    truck.rear_axle.suspension_type = SuspensionType::SolidAxle;
    for (AxleConfig* ax : {&truck.front_axle, &truck.rear_axle}) {
        ax->k_arb = 8000.0;
        ax->c_arb = 50.0;
        ax->arb_links.enabled = true;
        ax->top_mount_stiffness = 6e5;
        ax->bump_travel = ax->rebound_travel = 0.05;
        ax->bump_stop = ax->rebound_stop = Curve::linear(2e5);
    }

    VehicleTemplate electric = VehicleTemplate::DefaultSedan();
    electric.name = "electric";
    electric.powertrain = PowertrainParams{};
    electric.powertrain->engine = EngineMap::motor(300.0, 400.0, 1400.0, 0.05, 0.3);
    electric.powertrain->coupling = Coupling::Direct;
    electric.powertrain->gear_ratios = {9.0};
    electric.powertrain->automatic = false;
    electric.powertrain->layout = DriveLayout::AWD;
    electric.powertrain->centre_viscous = 8.0;
    for (AxleConfig* ax : {&electric.front_axle, &electric.rear_axle}) {
        ax->carrier_mass = 12.0;
        ax->k_arb = 6000.0;
    }

    const Rules common = names + targets + no_height + no_map_points + drag_only;
    return {
        {"truck", truck,
         common + not_used(F, SuspensionType::TrailingArm) + not_used(R, SuspensionType::SolidAxle)
             + Rules{{"steering.*", "no axle is steered by a rack"},
                     {"drivetrain.engine.inertia", "as the HMMWV's"},
                     {"drivetrain.front_torque_split", "one axle is driven"}}},
        {"electric", electric,
         common + not_used(F, SuspensionType::Simple) + not_used(R, SuspensionType::Simple)
             + axle_rule(F, "arb_links.*", "a simple corner has nothing for a drop link to meet")
             + axle_rule(R, "arb_links.*", "a simple corner has nothing for a drop link to meet")
             + Rules{{"steering.*", "simple corners steer their tyres, without a rack"},
                     {"drivetrain.engine.*", "a powertrain drives the car: the drivetrain only brakes it"},
                     {"drivetrain.gearbox.*", "a powertrain drives the car: the drivetrain only brakes it"},
                     {"drivetrain.layout", "a powertrain drives the car: the drivetrain only brakes it"},
                     {"drivetrain.front_torque_split", "a powertrain drives the car: the drivetrain only brakes it"},
                     {"powertrain.engine.idle_gain", "a motor has no idle: its idle_speed is zero"}}
             + no_converter + no_clutch + no_isolator + open + manual},
    };
}

/// What of a car is not by path: its curves, its map, its simple tyres'
/// numbers, each 5 % up and down.
std::vector<Move> other_moves(const VehicleTemplate& car)
{
    std::vector<Move> out;
    const auto scaled = [](const Curve& c, Real by) {
        if (!c.is_table()) return Curve::linear(by * c.line_slope(), by * c.line_offset());
        std::vector<Real> y = c.table_y();
        for (Real& v : y) v *= by;
        return Curve::table(c.table_x(), y);
    };
    const auto both = [&](const std::string& path, const std::function<void(VehicleTemplate&, Real)>& apply) {
        for (const Real by : {1.05, 0.95}) {
            out.push_back({path, by > 1.0 ? "up" : "down", [apply, by](VehicleTemplate& t) { apply(t, by); }});
        }
    };
    const std::array<std::pair<std::string, AxleConfig VehicleTemplate::*>, 2> axles{
        {{"front_axle", &VehicleTemplate::front_axle}, {"rear_axle", &VehicleTemplate::rear_axle}}};
    for (const auto& [name, axle] : axles) {
        const std::array<std::pair<std::string, Curve AxleConfig::*>, 4> curves{{{"spring_curve", &AxleConfig::spring_curve},
                                                                                {"damper_curve", &AxleConfig::damper_curve},
                                                                                {"bump_stop", &AxleConfig::bump_stop},
                                                                                {"rebound_stop", &AxleConfig::rebound_stop}}};
        for (const auto& [curve_name, member] : curves) {
            if ((car.*axle.*member).is_zero()) continue;
            both(name + "." + curve_name, [axle = axle, member = member, scaled](VehicleTemplate& t, Real by) {
                t.*axle.*member = scaled(t.*axle.*member, by);
            });
        }
        if (const auto* fiala = dynamic_cast<const FialaTyre*>((car.*axle).tyre_model.get())) {
            const std::vector<std::pair<std::string, Real FialaTyreParams::*>> numbers{
                {"free_radius", &FialaTyreParams::free_radius},
                {"vertical_stiffness", &FialaTyreParams::vertical_stiffness},
                {"vertical_damping", &FialaTyreParams::vertical_damping},
                {"low_speed", &FialaTyreParams::low_speed},
                {"rolling_resistance", &FialaTyreParams::rolling_resistance},
                {"carcass_stiffness_x", &FialaTyreParams::carcass_stiffness_x},
                {"carcass_stiffness_y", &FialaTyreParams::carcass_stiffness_y},
                {"slip_stiffness", &FialaTyreParams::slip_stiffness},
                {"cornering_stiffness", &FialaTyreParams::cornering_stiffness},
                {"friction_max", &FialaTyreParams::friction_max},
                {"friction_min", &FialaTyreParams::friction_min},
                {"width", &FialaTyreParams::width},
                {"nominal_load", &FialaTyreParams::nominal_load}};
            for (const auto& [number, member] : numbers) {
                both(name + ".tyre." + number, [axle = axle, member = member, p = fiala->parameters()](VehicleTemplate& t, Real by) {
                    FialaTyreParams moved = p;
                    moved.*member *= by;
                    (t.*axle).tyre_model = std::make_shared<FialaTyre>(moved);
                });
            }
        }
    }
    if (car.powertrain) {
        both("powertrain.engine.full_load", [scaled](VehicleTemplate& t, Real by) {
            t.powertrain->engine.full_load = scaled(t.powertrain->engine.full_load, by);
        });
        both("powertrain.engine.drag", [scaled](VehicleTemplate& t, Real by) {
            t.powertrain->engine.drag = scaled(t.powertrain->engine.drag, by);
        });
    }
    if (car.chassis.aero_map) {
        static const char* const coefficients[6] = {"A_x", "A_y", "A_z", "B_x", "B_y", "B_z"};
        for (int i = 0; i < 6; ++i) {
            both(std::string("chassis.aero_map.") + coefficients[i], [i](VehicleTemplate& t, Real by) {
                AeroMap map = *t.chassis.aero_map;
                for (Vec6& v : map.values) v(i) *= by;
                t.chassis.aero_map = std::make_shared<AeroMap>(map);
            });
        }
        static const char* const variables[5] = {"front_height", "rear_height", "pitch", "roll", "yaw"};
        for (std::size_t i = 0; i < 5; ++i) {
            if (car.chassis.aero_map->nodes[i].size() < 2) continue;
            both(std::string("chassis.aero_map.") + variables[i], [i](VehicleTemplate& t, Real by) {
                AeroMap map = *t.chassis.aero_map;
                for (Real& x : map.nodes[i]) x *= by;
                t.chassis.aero_map = std::make_shared<AeroMap>(map);
            });
        }
    }
    return out;
}

Real seconds_since(const std::chrono::steady_clock::time_point& t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

// ============================================================================
// Every parameter by path
// ============================================================================

TEST_CASE("Parameter reach: every parameter of the reference cars changes what the model does", "[vehicle][cars][reach]")
{
    std::set<std::string> reached, all;
    for (const auto& list : {references(), other_cars()}) {
        for (const Reference& r : list) {
            const auto t0 = std::chrono::steady_clock::now();
            const std::vector<Move> moves = moves_of(r.car);
            const Findings f = reach(r.car, r.unchanged, moves);
            check(r.name, f, seconds_since(t0));
            reached.insert(f.reached.begin(), f.reached.end());
            for (const Move& m : moves) all.insert(general(m.path));
        }
    }
    // Together the cars have everything: what none of them reads is this.
    std::set<std::string> none;
    for (const std::string& p : all) {
        if (reached.count(p) == 0 && p.rfind("setup.", 0) != 0) none.insert(p);
    }
    CHECK(none == std::set<std::string>{"name", "chassis.lumped_masses[].name", "drivetrain.engine.inertia"});
    std::cout << "reached by one car or another: " << reached.size() << " of " << all.size() << " parameters\n";
    // Every parameter there is: the lists' entries as one, both axles as one.
    // Fewer would mean that the cars have lost a part.
    CHECK(all.size() == 381);
}

TEST_CASE("Parameter reach: the curves, the map and the simple tyres of the reference cars change what the model does",
          "[vehicle][cars][reach]")
{
    int moves = 0;
    for (const Reference& r : references()) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<Move> m = other_moves(r.car);
        moves += static_cast<int>(m.size());
        Rules unchanged;
        if (r.name == "hmmwv") {
            unchanged = {{"*_axle.tyre.nominal_load", "the Fiala tyre's stiffnesses do not depend on the load"}};
        }
        const Findings f = reach(r.car, unchanged, m);
        check(r.name, f, seconds_since(t0));
    }
    // Curves: the sedan 6 (no springs'), the sports car 8, the formula car 4,
    // the HMMWV 2; engines 2 in three cars; the map's 6 coefficients and 3
    // variables; the Fiala tyre's 13 numbers on two axles. Each up and down.
    CHECK(moves == 2 * (6 + 8 + 4 + 2 + 3 * 2 + 6 + 3 + 2 * 13));
}

// ============================================================================
// The tyres' coefficients
// ============================================================================

// A Magic Formula tyre is data, about 200 coefficients: what each changes is
// looked for in the tyre alone, over loads, slips, inclinations, speeds and
// pressures, and in the numbers it gives the wheel.
TEST_CASE("Parameter reach: every coefficient of the reference cars' tyres changes the tyre", "[vehicle][cars][reach]")
{
    using P = MagicFormulaParameters;
    const std::vector<std::pair<std::string, Real P::*>> coefficients{
#define MBD_MF_ENTRY(section, name, value) {#name, &P::name},
        MBD_MAGIC_FORMULA_PARAMETERS(MBD_MF_ENTRY)
#undef MBD_MF_ENTRY
    };
    const auto numbers = [](const P& p) {
        const MagicFormulaTyre tyre(p);
        std::vector<Real> out;
        TyreInput in;
        for (const Real Fz : {1500.0, 4000.0, 7500.0}) {
            for (const Real kappa : {-0.12, 0.0, 0.05}) {
                for (const Real alpha : {-0.15, 0.0, 0.04}) {
                    for (const Real gamma : {-0.06, 0.0, 0.04}) {
                        for (const Real V : {0.4, 30.0}) {
                            for (const Real pressure : {-1.0, 180000.0}) {
                                in.Fz = Fz;
                                in.kappa = kappa;
                                in.alpha = alpha;
                                in.gamma = gamma;
                                in.Vcx = V;
                                in.pressure = pressure;
                                const TyreOutput o = tyre.evaluate(in);
                                for (const Real x : {o.Fx, o.Fy, o.Mx, o.My, o.Mz, o.Kxk, o.Kya, o.mux, o.muy, o.trail,
                                                     o.sigma_kappa, o.sigma_alpha}) {
                                    out.push_back(x);
                                }
                            }
                        }
                    }
                }
            }
        }
        const TyreBody b = tyre.body();
        for (const Real x : {b.free_radius, b.vertical_stiffness, b.vertical_damping, b.nominal_load, b.low_speed}) {
            out.push_back(x);
        }
        return out;
    };
    const Rules both{{"RIM_*", "the rim's size: for contact models, which the tyre has none of (docs/tyres.md)"},
                     {"WIDTH", "the tyre's width: for contact models"},
                     {"ASPECT_RATIO", "for contact models"},
                     {"?REFF", "TNO's effective rolling radius: the tyre on a wheel has its own (docs/tyres.md)"},
                     {"Q_RE0", "TNO's effective rolling radius"},
                     {"Q_V1", "TNO's effective rolling radius"},
                     {"Q_V2", "MF 6.1's vertical force: the tyre on a wheel has a straight spring (docs/tyres.md)"},
                     {"Q_F*", "MF 6.1's vertical force"},
                     {"PFZ1", "MF 6.1's vertical force"}};
    const Rules only_52{{"LSGKP", "MF 5.2's relaxation lengths"}, {"LSGAL", "MF 5.2's relaxation lengths"},
                        {"PT??", "MF 5.2's relaxation lengths"},  {"LGA?", "MF 5.2's camber scales"},
                        {"PHY3", "MF 5.2's camber thrust"}};
    const std::string pressure = "MF 5.2 has no pressure", carcass = "MF 6.1's carcass: MF 5.2 has its own relaxation lengths",
                      products = "a factor of MF 6.1's overturning terms, whose other factors are zero in this tyre";
    const Rules only_61{{"INFLPRES", pressure}, {"NOMPRES", pressure}, {"PPX?", pressure}, {"PPY?", pressure},
                        {"PPZ?", pressure}, {"PPMX1", pressure}, {"LONGITUDINAL_STIFFNESS", carcass},
                        {"LATERAL_STIFFNESS", carcass}, {"PCF??", carcass}, {"QSX4", products}, {"QSX5", products},
                        {"QSX6", products}, {"QSX7", products}, {"QSX8", products}, {"QSX9", products},
                        {"QSX10", products}, {"QSX11", products}, {"PKY6", "MF 6.1's camber stiffness"},
                        {"PKY7", "MF 6.1's camber stiffness"}, {"QSY5", "MF 6.1's rolling resistance"},
                        {"QSY6", "MF 6.1's rolling resistance"}, {"QSY7", "MF 6.1's rolling resistance"},
                        {"QSY8", "MF 6.1's rolling resistance"}};
    // LGAX scales the inclination in Fx, where only PDX3 uses it; the test
    // tyre's is zero.
    P mf52 = io::read_tir((repository / "tests/forces/data/mf52_test_tyre.tir").string()).parameters;
    REQUIRE(mf52.PDX3 == 0.0);
    mf52.PDX3 = 2.0;
    struct Tyre {
        std::string name;
        P parameters;
        Rules unchanged;
    };
    const std::array<Tyre, 6> tyres{
        {{"sedan", reference_car("sedan").front_axle.tyre, both + only_52},
         {"sports car, front", reference_car("sports_car").front_axle.tyre, both + only_52},
         {"sports car, rear", reference_car("sports_car").rear_axle.tyre, both + only_52},
         {"formula car, front", reference_car("formula").front_axle.tyre, both + only_52},
         {"formula car, rear", reference_car("formula").rear_axle.tyre, both + only_52},
         // No reference car's: so that MF 5.2's coefficients are reached too.
         {"MF 5.2", mf52, both + only_61}}};
    for (const auto& [name, given, unchanged] : tyres) {
        const std::vector<Real> base = numbers(given);
        std::string unread, not_unread;
        std::vector<int> used(unchanged.size(), 0);
        for (const auto& [coefficient, member] : coefficients) {
            std::size_t rule = 0;
            while (rule < unchanged.size() && !matches(unchanged[rule].pattern, coefficient)) ++rule;
            for (const Real by : {0.05, -0.05}) {
                P p = given;
                p.*member += p.*member != 0.0 ? by * p.*member : by;
                const std::vector<Real> moved = numbers(p);
                bool same = true;
                for (std::size_t i = 0; i < base.size(); ++i) same = same && moved[i] == base[i];
                if (same && rule == unchanged.size()) unread += "\n  " + coefficient;
                if (!same && rule < unchanged.size()) not_unread += "\n  " + coefficient;
                if (same && rule < unchanged.size()) ++used[rule];
            }
        }
        INFO(name << "\nCoefficients that change nothing, and are not listed:" << unread
                  << "\nCoefficients that are listed as changing nothing, but do:" << not_unread);
        CHECK(unread.empty());
        CHECK(not_unread.empty());
        for (std::size_t i = 0; i < unchanged.size(); ++i) {
            INFO(unchanged[i].pattern << " (" << unchanged[i].reason << ")");
            CHECK(used[i] > 0);
        }
    }
    CHECK(coefficients.size() == 190);   // as many as there are: a new one is looked at here
}

// ============================================================================
// The setup's targets
// ============================================================================

namespace {

/// Every adjustment of a car, in order.
std::vector<Real> adjustments(const VehicleTemplate& t)
{
    std::vector<Real> out;
    for (const AxleConfig* ax : {&t.front_axle, &t.rear_axle}) {
        for (const auto* s : {&ax->shims.camber, &ax->shims.toe, &ax->shims.pushrod, &ax->shims.spring_seat}) {
            out.push_back((*s)[0].change());
            out.push_back((*s)[1].change());
        }
        out.push_back(ax->shims.bar.change());
    }
    return out;
}

void check_targets(const std::string& name)
{
    // From the design: the formula car's file has its setup already, from
    // which nothing would need to move.
    VehicleTemplate car = reference_car(name);
    car.front_axle.shims = car.front_axle.shims.at_design();
    car.rear_axle.shims = car.rear_axle.shims.at_design();
    const std::vector<Real> base = adjustments(solve_setup(car));
    Rules unchanged{{"setup.*_point.y", "the car stands with no roll: a point across has the same height"}};
    if (name == "sports_car") {
        unchanged.push_back({"setup.*_point.x", "the car stands level: a point along has the same height"});
    }
    int moves = 0;
    Real smallest = std::numeric_limits<Real>::infinity();
    std::string smallest_of;
    for (const Move& m : moves_of(car)) {
        if (m.path.rfind("setup.", 0) != 0) continue;
        INFO(name << ": " << m.path << " " << m.how);
        ++moves;
        VehicleTemplate moved = car;
        m.apply(moved);
        std::string refused;
        std::vector<Real> a;
        try {
            a = adjustments(solve_setup(moved));
        } catch (const MbdError& e) {
            refused = e.what();
        }
        if (!refused.empty()) {
            // A car without pushrods asked to use them.
            CHECK((name == "sports_car" && m.path.rfind("setup.adjuster_", 0) == 0));
            CHECK(refused.rfind("MBD-V013", 0) == 0);
            continue;
        }
        // Found to 1e-6 rad (about 1.3e-7 m at a tie rod's lever of 0.13 m) and
        // 1e-6 m. The smallest move that must change something is of 5 % of
        // a toe of 0.5 mrad, 25e-6 rad: 3.2e-6 m there; of the formula car's
        // rake, 1 mm along its floor of 1.3e-3 rad, 1.3e-6 m of height.
        Real d = 0.0;
        for (std::size_t i = 0; i < base.size(); ++i) d = std::max(d, std::abs(a[i] - base[i]));
        bool listed = false;
        for (const Exception& e : unchanged) listed = listed || matches(e.pattern, m.path);
        if (listed) {
            CHECK(d < 1e-9);
        } else {
            CHECK(d > 5e-7);
            if (d < smallest) {
                smallest = d;
                smallest_of = m.path + " " + m.how;
            }
        }
    }
    std::cout << name << ": " << moves << " moves of targets; smallest change " << smallest << " m (" << smallest_of << ")\n";
}

} // namespace

TEST_CASE("Parameter reach: every target of the sports car's setup changes its adjustments", "[vehicle][cars][reach]")
{
    check_targets("sports_car");
}

// 38 setups of 0.6 s: by hand, and at a phase's gate.
TEST_CASE("Parameter reach: every target of the formula car's setup changes its adjustments",
          "[.][long][vehicle][cars][reach]")
{
    check_targets("formula");
}

// ============================================================================
// The test itself
// ============================================================================

// That it would find what it looks for: a parameter that nothing reads, when it
// is not listed; one that is listed and read; one that is listed and not there.
TEST_CASE("Parameter reach: an unread parameter, and a wrong exception, are found", "[vehicle][cars][reach]")
{
    const VehicleTemplate car = VehicleTemplate::SportsCar();
    std::vector<Move> moves;
    for (const Move& m : moves_of(car)) {
        if (m.path == "name" || m.path == "front_axle.k_spring" || m.path == "front_axle.axle_mass") moves.push_back(m);
    }
    REQUIRE(moves.size() == 5);   // the name, and the two numbers up and down
    const Findings f = reach(car, {{"front_axle.k_spring", "a wrong reason"}, {"nothing.*", "so called"}}, moves);
    CHECK(f.unread == std::vector<std::string>{"name changed (0)", "front_axle.axle_mass up (0)",
                                               "front_axle.axle_mass down (0)"});
    CHECK(f.not_unread.size() == 2);
    CHECK(f.unused == std::vector<std::string>{"nothing.* (so called)"});
    CHECK(f.odd.empty());
    CHECK(f.reached.empty());
}
