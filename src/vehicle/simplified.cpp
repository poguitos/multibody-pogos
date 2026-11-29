// A simpler car derived from the full one (plan task 8.3, part 3, decision
// D79): simple corners from a linkage, a linear tyre from any tyre.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>

#include "mbd/forces/simple_tyres.hpp"
#include "mbd/kernel/algorithms.hpp"
#include "mbd/vehicle/diagnostics.hpp"
#include "mbd/vehicle/vehicle.hpp"

namespace mbd {

namespace {

/// A car's mass, first moment and second moment (its inertia tensor) about
/// the vehicle frame's origin, every body at the design position.
struct MassMoments {
    Real mass{0.0};
    Vec3 first{Vec3::Zero()};
    Mat3 second{Mat3::Zero()};
};

Mat3 about_origin(Real m, const Vec3& p) { return m * (p.squaredNorm() * Mat3::Identity() - p * p.transpose()); }

MassMoments mass_moments(const kernel::System& sys, const Vehicle& car)
{
    VecX q = sys.model.neutral_configuration();
    for (const VehicleCorner& c : car.corners) {
        if (c.type != SuspensionType::Simple) continue;
        q(sys.model.idx_q[static_cast<std::size_t>(c.upright_body)]) = c.design_spring_length;
    }
    kernel::Data data(sys.model);
    kernel::forward_kinematics(sys.model, data, q);
    MassMoments out;
    for (int b = 1; b < sys.model.nbodies(); ++b) {
        const RigidBodyInertia& I = sys.model.inertia[static_cast<std::size_t>(b)];
        const RigidBodyState s = kernel::body_state(data, b);
        const Mat3 Rb = s.q_WB.toRotationMatrix();
        const Vec3 p = s.p_WB + Rb * I.com_B;
        out.mass += I.mass;
        out.first += I.mass * p;
        out.second += Rb * I.I_com_B * Rb.transpose() + about_origin(I.mass, p);
    }
    return out;
}

/// The linear tyre that behaves as `tyre` does about zero slip at load Fz.
std::shared_ptr<const TyreModel> linear_tyre(const TyreModel& tyre, Real Fz)
{
    const TyreBody body = tyre.body();
    const TyreOutput ch = tyre.characteristics(Fz, 0.0);
    LinearTyreParams p;
    p.free_radius = body.free_radius;
    p.vertical_stiffness = body.vertical_stiffness;
    p.vertical_damping = body.vertical_damping;
    p.low_speed = body.low_speed;
    p.nominal_load = Fz;
    p.slip_stiffness = std::abs(ch.Kxk);
    p.cornering_stiffness = std::abs(ch.Kya);
    p.friction = std::sqrt(std::abs(ch.mux * ch.muy));
    if (ch.sigma_kappa > 0.0) p.carcass_stiffness_x = p.slip_stiffness / ch.sigma_kappa;
    if (ch.sigma_alpha > 0.0) p.carcass_stiffness_y = p.cornering_stiffness / ch.sigma_alpha;
    // The trail from the odd parts of the side force and the aligning moment:
    // the shifts at zero slip do not count.
    TyreInput in;
    in.Fz = Fz;
    in.Vcx = 16.7;
    const Real a = 1e-4;
    in.alpha = a;
    const TyreOutput right = tyre.evaluate(in);
    in.alpha = -a;
    const TyreOutput left = tyre.evaluate(in);
    const Real dFy = right.Fy - left.Fy;
    p.trail = dFy != 0.0 ? std::max(Real(0.0), -(right.Mz - left.Mz) / dFy) : Real(0.0);
    in.alpha = 0.0;
    p.rolling_resistance = std::max(Real(0.0), -tyre.evaluate(in).My / (Fz * body.free_radius));
    return std::make_shared<LinearTyre>(p);
}

/// Axle `a` (0 front, 1 rear) of `spec` as simple corners, from the full car
/// built of it.
/// (`spec` and the car at the design: without its setup's adjustments).
AxleConfig simple_axle(const VehicleTemplate& spec, const Vehicle& full, int a)
{
    const AxleConfig& ax = a == 0 ? spec.front_axle : spec.rear_axle;
    MBD_THROW_IF(ax.suspension_type == SuspensionType::SolidAxle,
                 std::string("MBD-V012: simplified: the ") + (a == 0 ? "front" : "rear")
                     + " axle is a solid axle, whose wheels cannot be modelled as simple corners that move apart");
    MBD_THROW_IF(ax.right_given(),
                 std::string("MBD-V012: simplified: the ") + (a == 0 ? "front" : "rear")
                     + " axle has a right corner of its own, and simple corners are one another's mirror images");
    const Real load = full.design_tyre_load[static_cast<std::size_t>(a)];
    const TyreBody tyre = ax.tyre_body();
    const Real radius = tyre.free_radius - load / tyre.vertical_stiffness;
    const detail::CornerMotion design = detail::corner_motion(spec, a, radius);
    const Real per_contact = 1.0 / design.contact_rate[0];
    const Real ratio = design.spring_rate[0] * per_contact;
    const Real damping = ax.damper_curve.is_zero() ? ax.c_damper : ax.damper_curve.slope(0.0);

    AxleConfig s = ax;
    s.suspension_type = SuspensionType::Simple;
    s.k_spring = detail::wheel_rate_at(spec, full, a, 0, 0.0);
    MBD_THROW_IF(!(s.k_spring > 0.0), std::string("MBD-V012: simplified: the ") + (a == 0 ? "front" : "rear")
                                          + " suspension's wheel rate is not positive (" + std::to_string(s.k_spring)
                                          + " N/m): a simple corner cannot stand for it");
    s.c_damper = damping * ratio * ratio;
    const Real unsprung = design.weight_rate * per_contact;
    MBD_THROW_IF(unsprung < ax.wheel_mass,
                 std::string("MBD-V012: simplified: the ") + (a == 0 ? "front" : "rear")
                     + " corners' unsprung mass is below their wheels' mass: a simple corner cannot have it");
    s.carrier_mass = unsprung - ax.wheel_mass;
    // Any length will do for a spring straight down: 0.2 m at rest.
    s.spring_rest_length = 0.2 + (load - unsprung * g_accel) / s.k_spring;
    s.spring_curve = Curve();
    s.damper_curve = Curve();
    s.bump_stop = Curve();
    s.rebound_stop = Curve();
    s.bump_travel = s.rebound_travel = std::numeric_limits<Real>::infinity();
    s.top_mount_stiffness = 0.0;
    s.spring_layout = SpringLayout::CoilOver;
    s.arb_links.enabled = false;
    s.shims = AxleShims();   // the setup: given to its seats (simplified)
    return s;
}

} // namespace

VehicleTemplate simplified(const VehicleTemplate& spec, const ModelOptions& options)
{
    const std::array<const AxleConfig*, 2> given{{&spec.front_axle, &spec.rear_axle}};
    std::array<bool, 2> corners{}, tyres{};
    for (std::size_t a = 0; a < 2; ++a) {
        corners[a] = options.suspension[a] == SuspensionModel::Simple
                  && given[a]->suspension_type != SuspensionType::Simple;
        tyres[a] = options.tyres[a] == TyreFidelity::Linear;
    }
    if (!corners[0] && !corners[1] && !tyres[0] && !tyres[1]) return spec;

    kernel::System full_sys;
    const Vehicle full = build_vehicle(full_sys, spec, ModelOptions::rolling_chassis());
    VehicleTemplate t = spec;
    const std::array<AxleConfig*, 2> axles{{&t.front_axle, &t.rear_axle}};
    VehicleTemplate design = spec;
    design.front_axle.shims = design.front_axle.shims.at_design();
    design.rear_axle.shims = design.rear_axle.shims.at_design();
    kernel::System design_sys;
    const Vehicle at_design = build_vehicle(design_sys, design, ModelOptions::rolling_chassis());
    for (int a = 0; a < 2; ++a) {
        const std::size_t i = static_cast<std::size_t>(a);
        if (corners[i]) *axles[i] = simple_axle(design, at_design, a);
        if (tyres[i]) {
            axles[i]->tyre_model = linear_tyre(*given[i]->make_tyre(), full.design_tyre_load[i]);
        }
    }
    if (corners[0] || corners[1]) {
        // What the simple car lacks of the full car's mass and moments goes
        // into its chassis. It is built once to see.
        kernel::System simple_sys;
        ModelOptions bare = ModelOptions::rolling_chassis();
        const MassMoments want = mass_moments(full_sys, full);
        const Vehicle simple = build_vehicle(simple_sys, t, bare);
        const MassMoments have = mass_moments(simple_sys, simple);
        ChassisConfig& c = t.chassis;
        const RigidBodyInertia own(c.mass, c.com,
                                   c.inertia ? *c.inertia : RigidBodyInertia::from_solid_box(c.mass, c.half_extents).I_com_B);
        const Real mass = own.mass + want.mass - have.mass;
        const Vec3 first = own.mass * own.com_B + want.first - have.first;
        const Mat3 second = own.I_com_B + about_origin(own.mass, own.com_B) + want.second - have.second;
        // The points that follow the chassis's centre of mass when they are
        // not given stay where they were.
        if (!c.aero_cop) c.aero_cop = c.com;
        if (!c.aero_reference_point) c.aero_reference_point = c.com;
        if (!c.aero_front_point) c.aero_front_point = c.com;
        if (!c.aero_rear_point) c.aero_rear_point = c.com;
        if (!t.steering.rack_centre) t.steering.rack_centre = c.com;
        c.mass = mass;
        c.com = first / mass;
        const Mat3 J = second - about_origin(mass, c.com);
        c.inertia = 0.5 * (J + J.transpose());

        // A car with a setup stands elsewhere than at its design (task 8.4):
        // each simple corner's seat is set so that its spring carries, with
        // the chassis where the full car's is, what the full car's tyre
        // carries there less the unsprung weight. Its wheel, without camber,
        // stands at its loaded radius, a little higher than the full car's,
        // whose cambered wheel's centre is R (1 - cos camber) lower.
        if (spec.front_axle.shims.changed() || spec.rear_axle.shims.changed()) {
            kernel::Simulator sim(full_sys);
            full.place(sim);
            (void)sim.acceleration(sim.q, sim.v, sim.time);
            const RigidBodyState& ch = sim.states()[static_cast<std::size_t>(full.chassis_body)];
            for (std::size_t k = 0; k < 4; ++k) {
                if (!corners[k / 2]) continue;
                AxleConfig& ax = *axles[k / 2];
                const RigidBodyState& u = sim.states()[static_cast<std::size_t>(full.corners[k].upright_body)];
                const Real load = full.corners[k].tire->get_vertical_force();
                const TyreBody tyre = ax.tyre_body();
                const Real standing = tyre.free_radius - load / tyre.vertical_stiffness;
                const Real centre = u.p_WB.z() - full.corners[k].tire->road->at(u.p_WB.x(), u.p_WB.y()).height;
                const Real travel = (ch.q_WB.conjugate() * (u.p_WB - ch.p_WB)).z() - ax.centre(k % 2 == 1).z()
                                  + (standing - centre);
                const Real unsprung = (ax.wheel_mass + ax.carrier_mass) * g_accel;
                const Real before = (full.design_tyre_load[k / 2] - unsprung) / ax.k_spring;
                const Real now = (load - unsprung) / ax.k_spring;
                ax.shims.spring_seat[k % 2].setup = now - before - travel;
            }
            for (std::size_t a = 0; a < 2; ++a) {
                if (corners[a]) axles[a]->shims.bar = given[a]->shims.bar;
            }
        }
    }
    return t;
}

} // namespace mbd
