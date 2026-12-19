#pragma once

#include <array>
#include <vector>

#include "norman/control.hpp"
#include "norman/reactor.hpp"

namespace norman {

constexpr std::array<double, 4> kPreviewMinutes{1.0, 15.0, 30.0, 60.0};
using Preview = std::array<double, kPreviewMinutes.size()>;

struct PlannerConfig {
    std::vector<int> block_steps{5, 10, 15, 30, 60, 120};
    double interval_s = 60.0;
    double tracking_scale = 0.01;
    double ramp_limit = 0.045;
    double overpower_limit = 1.03;
    double rod_low = 0.08;
    double rod_high = 0.5;
    double rod_scale = 0.02;
    double tavg_scale = 1.0;
    double pressure_low = 5.8;
    double pressure_high = 7.8;
    double boron_weight = 0.3;
    double failure_penalty = 1e4;

    void validate() const;
};

struct Trajectory {
    std::vector<double> target, power, peak_power, rod;
    std::vector<double> electric, tavg_error, steam_pressure;
};

class BoronPlanner {
public:
    BoronPlanner(const PlannerConfig& config, const Reactor& plant, const RodController& rods, const Preview& preview);

    Trajectory simulate(const std::vector<double>& plan) const;
    std::vector<double> residuals(const std::vector<double>& plan) const;
    std::vector<double> sensitivities(const std::vector<double>& plan, const std::vector<double>& base, double step,
                                      int threads = 0) const;

    double demand(double minute) const;
    int steps() const { return steps_; }

private:
    void check_plan(const std::vector<double>& plan) const;

    PlannerConfig config_;
    Reactor plant_;
    RodController rods_;
    Preview preview_;
    int steps_ = 0;
};

}
