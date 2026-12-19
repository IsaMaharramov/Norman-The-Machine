#pragma once

#include <vector>

#include "norman/axial.hpp"
#include "norman/reactor.hpp"

namespace norman {

constexpr int kRodTablePoints = 21;

class AxialPlant {
public:
    AxialPlant(const Params& params, const AxialParams& axial, double coupling_interval = 5.0);

    void reset(double power, double rod, double boron);
    void advance(double duration, double rod_command, double boron_command, double load = -1.0);
    void follow(const AxialPlant& plant);

    const Reactor& point() const { return point_; }
    const AxialCore& core() const { return core_; }
    const std::vector<double>& rod_worth_table() const { return rod_worth_table_; }
    double coupling_interval() const { return coupling_interval_; }
    double base_bias() const { return base_bias_; }
    double shape_correction() const { return shape_correction_; }
    double peak_power() const { return peak_power_; }

private:
    void install_rod_worth();
    void update_core();
    void synchronize();

    Reactor point_;
    AxialCore core_;
    std::vector<double> rod_worth_table_;
    double coupling_interval_;
    double base_bias_ = 0.0;
    double shape_correction_ = 0.0;
    double reactivity_offset_ = 0.0;
    double peak_power_ = 1.0;
};

}
