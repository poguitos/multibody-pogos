#pragma once

// The simple car of the vehicle tests: a chassis on four simple corners, all
// alike, its centre of mass midway along the wheelbase and level with the
// corners' top mounts, with what it does at rest worked out by hand. Until
// task 8.3 it was the library's VehicleModel; the tests that were written for
// it keep its numbers.
//
// The car is described in a frame whose origin is its chassis's centre of
// mass (VehicleTemplate::translate moves it there), as VehicleModel's was: the
// chassis body's position is its centre of mass's.

#include <memory>
#include <utility>

#include "mbd/vehicle/vehicle.hpp"

namespace mbd_test {

struct SimpleCar {
    mbd::Real chassis_mass{1400.0};
    mbd::Vec3 chassis_half_extents{1.5, 0.8, 0.3};
    mbd::Real front_axle_x{1.35};      ///< From the centre of mass to the front axle [m]
    mbd::Real rear_axle_x{1.35};
    mbd::Real half_track{0.8};
    mbd::Real wheel_mass{40.0};        ///< All the unsprung mass
    mbd::Real k_susp{25000.0};
    mbd::Real c_susp{2000.0};
    mbd::Real susp_rest_length{0.35};
    mbd::MagicFormulaParameters tyre{mbd::pacejka_appendix3_tyre()};
    std::shared_ptr<const mbd::TyreModel> tyre_model;

    mbd::TyreBody tyre_body() const
    {
        return tyre_model ? tyre_model->body() : mbd::MagicFormulaTyre::tyre_body(tyre);
    }

    // At rest, by hand (the axles at equal distances, so equal loads).
    mbd::Real total_mass() const { return chassis_mass + 4.0 * wheel_mass; }
    mbd::Real weight_per_wheel() const { return total_mass() * mbd::g_accel / 4.0; }
    mbd::Real tire_deflection_eq() const { return weight_per_wheel() / tyre_body().vertical_stiffness; }
    mbd::Real wheel_center_height_eq() const { return tyre_body().free_radius - tire_deflection_eq(); }
    /// The spring's length: it carries a quarter of the chassis.
    mbd::Real q_susp_eq() const { return susp_rest_length - chassis_mass * mbd::g_accel / 4.0 / k_susp; }
    mbd::Real chassis_height_eq() const { return wheel_center_height_eq() + q_susp_eq(); }

    /// The car's specification, in the frame of its centre of mass.
    mbd::VehicleTemplate spec() const
    {
        mbd::VehicleTemplate t;
        t.name = "simple";
        t.chassis.mass = chassis_mass;
        t.chassis.half_extents = chassis_half_extents;
        t.front_axle.move_to(mbd::Vec3(front_axle_x, half_track, -q_susp_eq()));
        t.rear_axle.move_to(mbd::Vec3(-rear_axle_x, half_track, -q_susp_eq()));
        t.chassis.com = mbd::Vec3::Zero();
        for (mbd::AxleConfig* ax : {&t.front_axle, &t.rear_axle}) {
            ax->suspension_type = mbd::SuspensionType::Simple;
            ax->wheel_mass = wheel_mass;
            ax->k_spring = k_susp;
            ax->c_damper = c_susp;
            ax->spring_rest_length = susp_rest_length;
            ax->tyre = tyre;
            ax->tyre_model = tyre_model;
        }
        t.front_axle.is_steered = true;
        return t;
    }

    mbd::Vehicle build(mbd::kernel::System& sys) const
    {
        return mbd::build_vehicle(sys, spec(), mbd::ModelOptions::rolling_chassis());
    }
};

/// The index of corner c's suspension travel in q and in v, and of its
/// wheel's spin in v.
inline int travel_q(const mbd::kernel::Model& m, const mbd::Vehicle& car, std::size_t c)
{
    return m.idx_q[static_cast<std::size_t>(car.corners[c].upright_body)];
}
inline int travel_v(const mbd::kernel::Model& m, const mbd::Vehicle& car, std::size_t c)
{
    return m.idx_v[static_cast<std::size_t>(car.corners[c].upright_body)];
}
inline int spin_v(const mbd::kernel::Model& m, const mbd::Vehicle& car, std::size_t c)
{
    return m.idx_v[static_cast<std::size_t>(car.corners[c].wheel_body)];
}

/// The front tyres' steer angles (left, right) that a steering input gives.
inline std::pair<mbd::Real, mbd::Real> front_steer_angles(mbd::Vehicle& car, mbd::Real delta)
{
    car.set_steering(delta);
    return {car.corners[0].tire->steer_angle, car.corners[1].tire->steer_angle};
}

} // namespace mbd_test
