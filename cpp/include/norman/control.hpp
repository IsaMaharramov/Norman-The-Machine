#pragma once

#include <variant>

namespace norman {

struct RodInputs {
    double power = 1.0;
    double target = 1.0;
    double target_15min = 1.0;
    double rod = 0.0;
    double coolant_deviation_10k = 0.0;
};

struct PidRodConfig {
    double kp = 0.6;
    double ki = 0.08;
    double feedforward = 1.0;
    double deadband = 0.002;
    double integral_limit = 0.05;
    double power_coefficient_pcm = 1300.0;
    double rod_worth_pcm = 2500.0;
    double rod_speed = 1.0 / 180.0;
    double interval_s = 60.0;
};

struct TavgRodConfig {
    double tavg_gain = 0.5;
    double mismatch_gain = 0.5;
    double temperature_coefficient_pcm = 27.5;
    double power_coefficient_pcm = 1300.0;
    double deadband_k = 0.8;
    double nominal_rise_k = 16.0;
    double rod_worth_pcm = 2500.0;
    double rod_speed = 1.0 / 180.0;
    double interval_s = 60.0;
};

class PidRods {
public:
    explicit PidRods(const PidRodConfig& config = {}, double integral = 0.0) : config_(config), integral_(integral) {}

    double act(const RodInputs& in);
    double integral() const { return integral_; }

private:
    PidRodConfig config_;
    double integral_;
};

class TavgRods {
public:
    explicit TavgRods(const TavgRodConfig& config = {}) : config_(config) {}

    double act(const RodInputs& in) const;

private:
    TavgRodConfig config_;
};

using RodController = std::variant<PidRods, TavgRods>;

double rod_command(RodController& rods, const RodInputs& in);

}
