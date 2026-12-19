#include "norman/plant.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace norman {

AxialPlant::AxialPlant(const Params& params, const AxialParams& axial, double coupling_interval)
    : point_(params), core_(params, axial), coupling_interval_(coupling_interval) {
    if (!(coupling_interval > 0.0)) throw std::invalid_argument("coupling_interval must be positive");
}

void AxialPlant::reset(double power, double rod, double boron) {
    point_.reset(power, rod, boron);
    base_bias_ = point_.bias();
    shape_correction_ = 0.0;
    reactivity_offset_ = 0.0;
    core_.initialize(power, point_.rod(), point_.boron());
    install_rod_worth();
    peak_power_ = point_.power();
}

void AxialPlant::advance(double duration, double rod_command, double boron_command, double load) {
    if (!(duration > 0.0)) throw std::invalid_argument("duration must be positive");
    install_rod_worth();
    const int steps = std::max(1, static_cast<int>(std::ceil(duration / coupling_interval_ - 1e-9)));
    const double h = duration / steps;
    const double load0 = point_.load();
    double peak = point_.power();
    for (int k = 0; k < steps; ++k) {
        const double start = point_.power();
        const double demand = load < 0.0 ? -1.0 : load0 + (load - load0) * (k + 1) / steps;
        point_.advance(h, rod_command, boron_command, demand);
        peak = std::max(peak, point_.peak_power());
        core_.advance_poisons(h, 0.5 * (start + point_.power()));
        update_core();
        synchronize();
    }
    peak_power_ = peak;
}

void AxialPlant::follow(const AxialPlant& plant) {
    const AxialCore& core = plant.core_;
    core_.set_poisons(core.iodine(), core.xenon(), core.promethium(), core.samarium());
    point_.follow(plant.point_);
    update_core();
    reactivity_offset_ = plant.point_.reactivity() - core_.reactivity();
    shape_correction_ = point_.bias() - base_bias_;
    peak_power_ = point_.power();
}

void AxialPlant::update_core() {
    const Params& p = point_.params();
    const Vec& y = point_.state();
    const double inlet = point_.inlet();
    const double coolant = (y[kCoolantTemp] - inlet) / (p.t_coolant_nominal - p.t_inlet);
    const double fuel = (y[kFuelTemp] - y[kCoolantTemp]) / (p.t_fuel_nominal - p.t_coolant_nominal);
    core_.update(point_.power(), point_.rod(), point_.boron(), coolant, fuel, inlet);
}

void AxialPlant::install_rod_worth() {
    rod_worth_table_ = core_.rod_worth_curve(kRodTablePoints, point_.boron());
    point_.set_rod_worth_table(rod_worth_table_);
    synchronize();
}

void AxialPlant::synchronize() {
    const double rho_point = point_.reactivity() - shape_correction_;
    shape_correction_ = core_.reactivity() + reactivity_offset_ - rho_point;
    point_.set_state(point_.state(), point_.rod(), point_.boron(), base_bias_ + shape_correction_, point_.time());
}

}
