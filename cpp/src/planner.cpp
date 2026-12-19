#include "norman/planner.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <future>
#include <stdexcept>
#include <thread>

namespace norman {

namespace {

constexpr double kPowerLimitScale = 0.005;
constexpr double kPressureLimitScale = 0.05;

double single(double v) { return static_cast<float>(v); }

double above(double v, double limit) { return std::max(v - limit, 0.0); }

double below(double v, double limit) { return std::max(limit - v, 0.0); }

}

void PlannerConfig::validate() const {
    if (block_steps.empty()) throw std::invalid_argument("the plan needs at least one block");
    for (int n : block_steps)
        if (n < 1) throw std::invalid_argument("every block needs at least one step");
    if (interval_s <= 0 || tracking_scale <= 0 || rod_scale <= 0 || tavg_scale <= 0)
        throw std::invalid_argument("planner scales must be positive");
}

BoronPlanner::BoronPlanner(const PlannerConfig& config, const Reactor& plant, const RodController& rods,
                           const Preview& preview)
    : config_(config), plant_(plant), rods_(rods), preview_(preview) {
    config_.validate();
    for (int n : config_.block_steps) steps_ += n;
}

void BoronPlanner::check_plan(const std::vector<double>& plan) const {
    if (plan.size() != config_.block_steps.size())
        throw std::invalid_argument("the plan needs one boron rate per block");
}

double BoronPlanner::demand(double minute) const {
    if (minute <= kPreviewMinutes.front()) return preview_.front();
    for (size_t k = 1; k < preview_.size(); ++k) {
        if (minute >= kPreviewMinutes[k]) continue;
        const double slope = (preview_[k] - preview_[k - 1]) / (kPreviewMinutes[k] - kPreviewMinutes[k - 1]);
        return slope * (minute - kPreviewMinutes[k - 1]) + preview_[k - 1];
    }
    return preview_.back();
}

Trajectory BoronPlanner::simulate(const std::vector<double>& plan) const {
    check_plan(plan);
    Reactor plant = plant_;
    RodController rods = rods_;
    const Params& p = plant.params();
    const double minutes_per_step = config_.interval_s / 60.0;
    double minute = 0.0;
    Trajectory out;
    for (size_t block = 0; block < plan.size(); ++block) {
        for (int k = 0; k < config_.block_steps[block]; ++k) {
            RodInputs in;
            in.power = single(plant.power());
            in.target = single(demand(minute + 1.0));
            in.target_15min = single(demand(minute + 15.0));
            in.rod = single(plant.rod());
            in.coolant_deviation_10k = single((plant.state()[kCoolantTemp] - p.t_coolant_nominal) / 10.0);
            const double command = single(rod_command(rods, in));

            minute += minutes_per_step;
            const double target = demand(minute);
            plant.advance(config_.interval_s, command, plan[block], p.secondary ? target : -1.0);
            out.target.push_back(target);
            out.power.push_back(plant.power());
            out.peak_power.push_back(plant.peak_power());
            out.rod.push_back(plant.rod());
            if (p.secondary) {
                out.electric.push_back(plant.steam_power());
                out.tavg_error.push_back(plant.state()[kCoolantTemp] - p.tavg_reference(target));
                out.steam_pressure.push_back(saturation_pressure(plant.state()[kSaturation]));
            }
        }
    }
    return out;
}

std::vector<double> BoronPlanner::residuals(const std::vector<double>& plan) const {
    check_plan(plan);
    const PlannerConfig& c = config_;
    const bool secondary = plant_.params().secondary;
    const size_t size = static_cast<size_t>(steps_) * (secondary ? 6 : 4) + plan.size();
    Trajectory t;
    try {
        t = simulate(plan);
    } catch (const std::runtime_error&) {
        return std::vector<double>(size, c.failure_penalty);
    }

    const double minutes = c.interval_s / 60.0;
    std::vector<double> r;
    r.reserve(size);
    for (int k = 0; k < steps_; ++k) {
        const double previous = k == 0 ? plant_.power() : t.power[k - 1];
        r.push_back(above(std::fabs(t.power[k] - previous) / minutes, c.ramp_limit) / kPowerLimitScale);
    }
    for (double peak : t.peak_power) r.push_back(above(peak, c.overpower_limit) / kPowerLimitScale);
    for (double rod : t.rod) r.push_back((above(rod, c.rod_high) + below(rod, c.rod_low)) / c.rod_scale);
    if (secondary) {
        for (double error : t.tavg_error) r.push_back(error / c.tavg_scale);
        for (int k = 0; k < steps_; ++k) r.push_back((t.electric[k] - t.target[k]) / c.tracking_scale);
        for (double pressure : t.steam_pressure)
            r.push_back((above(pressure, c.pressure_high) + below(pressure, c.pressure_low)) / kPressureLimitScale);
    } else {
        for (int k = 0; k < steps_; ++k) r.push_back((t.power[k] - t.target[k]) / c.tracking_scale);
    }
    for (double rate : plan) r.push_back(c.boron_weight * rate);
    return r;
}

std::vector<double> BoronPlanner::sensitivities(const std::vector<double>& plan, const std::vector<double>& base,
                                                double step, int threads) const {
    check_plan(plan);
    const size_t columns = plan.size();
    const size_t rows = base.size();
    std::vector<std::vector<double>> shifted(columns);
    std::vector<double> steps(columns);
    std::atomic<size_t> next{0};
    const auto work = [&] {
        for (size_t i = next++; i < columns; i = next++) {
            std::vector<double> trial = plan;
            steps[i] = plan[i] + step <= 1.0 ? step : -step;
            trial[i] += steps[i];
            shifted[i] = residuals(trial);
        }
    };
    const size_t available = threads > 0 ? static_cast<size_t>(threads) : std::thread::hardware_concurrency();
    std::vector<std::future<void>> pool;
    for (size_t t = 1; t < std::min(available, columns); ++t) pool.push_back(std::async(std::launch::async, work));
    work();
    for (std::future<void>& task : pool) task.get();

    std::vector<double> jacobian(rows * columns);
    for (size_t i = 0; i < columns; ++i) {
        if (shifted[i].size() != rows) throw std::invalid_argument("base must come from residuals()");
        for (size_t k = 0; k < rows; ++k) jacobian[k * columns + i] = (shifted[i][k] - base[k]) / steps[i];
    }
    return jacobian;
}

}
