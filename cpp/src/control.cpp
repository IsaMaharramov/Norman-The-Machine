#include "norman/control.hpp"

#include <algorithm>
#include <cmath>

namespace norman {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTrendDeadband = 1e-4;
constexpr double kTrendMinutes = 14.0;
constexpr double kSmallestWorthFraction = 0.05;

double clamp(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }

double s_curve_worth(double rod, double rod_worth_pcm) {
    return std::max(rod_worth_pcm * (1.0 - std::cos(2.0 * kPi * rod)), kSmallestWorthFraction * rod_worth_pcm);
}

double rod_speed_command(double d_rho_pcm, double worth_pcm, double rod_speed, double interval_s) {
    return clamp(d_rho_pcm / worth_pcm / (rod_speed * interval_s), -1.0, 1.0);
}

}

double PidRods::act(const RodInputs& in) {
    const PidRodConfig& c = config_;
    const double error = in.target - in.power;
    if (std::fabs(error) > c.deadband) integral_ = clamp(integral_ + error, -c.integral_limit, c.integral_limit);
    const double trend = (in.target_15min - in.target) / kTrendMinutes;
    double demand = c.kp * error + c.ki * integral_ + c.feedforward * trend;
    if (std::fabs(error) <= c.deadband && std::fabs(trend) < kTrendDeadband) demand = 0.0;
    return rod_speed_command(c.power_coefficient_pcm * demand, s_curve_worth(in.rod, c.rod_worth_pcm), c.rod_speed,
                             c.interval_s);
}

double TavgRods::act(const RodInputs& in) const {
    const TavgRodConfig& c = config_;
    double error = c.nominal_rise_k * (in.target - 1.0) - 10.0 * in.coolant_deviation_10k;
    if (std::fabs(error) < c.deadband_k) error = 0.0;
    const double d_rho = c.tavg_gain * c.temperature_coefficient_pcm * error +
                         c.mismatch_gain * c.power_coefficient_pcm * (in.target - in.power);
    return rod_speed_command(d_rho, s_curve_worth(in.rod, c.rod_worth_pcm), c.rod_speed, c.interval_s);
}

double rod_command(RodController& rods, const RodInputs& in) {
    if (PidRods* pid = std::get_if<PidRods>(&rods)) return pid->act(in);
    return std::get_if<TavgRods>(&rods)->act(in);
}

}
