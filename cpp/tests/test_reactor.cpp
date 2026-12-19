#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "norman/reactor.hpp"

using namespace norman;

namespace {

std::vector<Params> variants() {
    Params natural_circulation;
    natural_circulation.flow_exponent = 0.5;
    Params steam_side;
    steam_side.secondary = true;
    return {Params(), natural_circulation, steam_side};
}

Params without_feedback() {
    Params p;
    p.alpha_fuel = p.alpha_moderator = 0.0;
    p.sigma_xenon = p.sigma_samarium = 0.0;
    return p;
}

double inhour_reactivity(const Params& p, double omega) {
    double rho = omega * p.generation_time;
    for (int i = 0; i < kGroups; ++i)
        rho += p.beta * p.group_fractions[i] * omega / (omega + p.group_decay[i]);
    return rho;
}

double power_after_ramp(double substep) {
    Params p;
    p.substep = substep;
    Reactor r(p);
    r.reset(0.8, 0.3, 650.0);
    r.advance(60.0, 0.2, 0.0);
    return r.power();
}

}

TEST_CASE(equilibrium_is_steady) {
    for (const Params& p : variants()) {
        for (double power : {1.0, 0.5}) {
            Reactor r(p);
            r.reset(power, 0.25, 650.0);
            for (int minute = 0; minute < 10; ++minute) r.advance(60.0, 0.0, 0.0);
            CHECK_NEAR(r.power(), power, 1e-9);
            CHECK_NEAR(r.steam_power(), power, 1e-9);
            CHECK(r.newton_failures() == 0);
        }
    }
}

TEST_CASE(jacobian_matches_central_differences) {
    for (const Params& p : variants()) {
        Vec y = equilibrium_state(p, 0.8);
        y[kPower] *= 1.03;
        y[kPrecursor + 2] *= 0.97;
        y[kFuelTemp] += 9.0;
        y[kCoolantTemp] += 1.5;
        y[kXenon] *= 1.2;
        y[kSgPrimary] += 0.8;
        y[kSaturation] -= 1.1;
        const Mat j = jacobian(p, y, 0.3, 600.0, 0.08, 0.9);
        for (int c = 0; c < kStateSize; ++c) {
            const double h = 1e-6 * std::max(1.0, std::fabs(y[c]));
            Vec up = y, down = y;
            up[c] += h;
            down[c] -= h;
            const Vec f_up = derivatives(p, up, 0.3, 600.0, 0.08, 0.9);
            const Vec f_down = derivatives(p, down, 0.3, 600.0, 0.08, 0.9);
            for (int r = 0; r < kStateSize; ++r) {
                const double slope = (f_up[r] - f_down[r]) / (2.0 * h);
                CHECK_NEAR(j[r][c], slope, 1e-6 * (1.0 + std::fabs(slope)));
            }
        }
    }
}

TEST_CASE(jacobian_keeps_the_pattern_of_the_newton_solve) {
    const auto inside = [](int k, const std::vector<int>& set) {
        return std::find(set.begin(), set.end(), k) != set.end();
    };
    for (const Params& p : variants()) {
        std::vector<int> core{kPower, kFuelTemp, kCoolantTemp};
        if (p.secondary) core.insert(core.end(), {kHotLeg, kSgPrimary, kColdLeg, kSaturation});
        std::vector<int> power_row = core;
        for (int i = 0; i < kGroups; ++i) power_row.push_back(kPrecursor + i);
        power_row.insert(power_row.end(), {kXenon, kSamarium});
        Vec y = equilibrium_state(p, 0.7);
        y[kFuelTemp] += 6.0;
        y[kXenon] *= 1.3;
        y[kSamarium] *= 0.9;
        const Mat j = jacobian(p, y, 0.4, 700.0, 0.01, 0.8);
        for (int r = 0; r < kStateSize; ++r) {
            for (int c = 0; c < kStateSize; ++c) {
                bool allowed = false;
                if (r == kPower) {
                    allowed = inside(c, power_row);
                } else if (inside(r, core)) {
                    allowed = inside(c, core);
                } else if (r == kXenon) {
                    allowed = c == kXenon || c == kPower || c == kIodine;
                } else if (r == kSamarium) {
                    allowed = c == kSamarium || c == kPower || c == kPromethium;
                } else if (r < kHotLeg) {
                    allowed = c == r || c == kPower;
                }
                CHECK(allowed || j[r][c] == 0.0);
            }
        }
    }
}

TEST_CASE(newton_system_is_solved_to_rounding) {
    for (const Params& p : variants()) {
        Reactor r(p);
        r.reset(0.9, 0.3, 650.0);
        double worst = 0.0;
        for (int minute = 0; minute < 30; ++minute) {
            r.advance(60.0, minute % 3 == 0 ? 0.6 : -0.4, minute % 2 == 0 ? 0.5 : -0.5, 0.6 + 0.01 * minute);
            for (double h : {0.25, 2.0}) {
                const double hg = (1.0 - std::sqrt(2.0) / 2.0) * h;
                const Mat j = jacobian(p, r.state(), r.rod(), r.boron(), r.bias(), r.load());
                Vec b{};
                for (int k = 0; k < kStateSize; ++k) b[k] = std::sin(1.0 + 7.0 * k + minute);
                Vec x = b;
                CHECK(solve_newton_system(j, hg, p.secondary, x));
                for (int row = 0; row < kStateSize; ++row) {
                    double residual = b[row], size = std::fabs(b[row]);
                    for (int c = 0; c < kStateSize; ++c) {
                        const double a = (row == c ? 1.0 : 0.0) - hg * j[row][c];
                        residual -= a * x[c];
                        size += std::fabs(a * x[c]);
                    }
                    worst = std::max(worst, std::fabs(residual) / size);
                }
            }
        }
        CHECK(worst < 1e-14);
    }
}

TEST_CASE(stable_period_follows_the_inhour_equation) {
    const Params p = without_feedback();
    for (double rho : {20e-5, 100e-5}) {
        double low = 0.0, high = 1.0;
        for (int k = 0; k < 80; ++k) {
            const double middle = 0.5 * (low + high);
            (inhour_reactivity(p, middle) < rho ? low : high) = middle;
        }
        Reactor r(p);
        r.reset(1.0, 0.25, 650.0);
        r.set_state(r.state(), r.rod(), r.boron(), r.bias() + rho, 0.0);
        for (int minute = 0; minute < 6; ++minute) r.advance(60.0, 0.0, 0.0);
        const double start = r.power();
        r.advance(60.0, 0.0, 0.0);
        CHECK_NEAR(std::log(r.power() / start) / 60.0, low, 5e-3 * low);
    }
}

TEST_CASE(integrator_converges_at_second_order) {
    const double exact = power_after_ramp(1.0 / 64.0);
    const double coarse = std::fabs(power_after_ramp(1.0) - exact);
    const double fine = std::fabs(power_after_ramp(0.5) - exact);
    CHECK(coarse < 1e-4);
    CHECK(coarse / fine > 3.5 && coarse / fine < 4.5);
}

TEST_CASE(step_that_cannot_converge_throws) {
    Reactor r;
    Vec y = r.state();
    y[kFuelTemp] = std::numeric_limits<double>::quiet_NaN();
    r.set_state(y, 0.25, 0.0, 0.0, 0.0);
    CHECK_THROWS(r.advance(60.0, 0.0, 0.0), std::runtime_error);
    CHECK(r.newton_failures() > 0);
}

TEST_CASE(rod_worth_follows_the_table_or_the_s_curve) {
    Params p;
    CHECK_NEAR(rod_worth(p, 0.0), 0.0, 1e-15);
    CHECK_NEAR(rod_worth(p, 0.5), -0.5 * p.rod_bank_worth, 1e-15);
    CHECK_NEAR(rod_worth(p, 1.0), -p.rod_bank_worth, 1e-15);
    p.rod_worth_table = {0.0, -0.004, -0.020};
    CHECK_NEAR(rod_worth(p, 0.25), -0.002, 1e-15);
    CHECK_NEAR(rod_worth(p, 0.75), -0.012, 1e-15);
    CHECK_NEAR(rod_worth(p, 2.0), -0.020, 1e-15);
}

TEST_CASE(model_follows_the_state_and_reactivity_of_the_plant) {
    for (const Params& p : variants()) {
        Reactor plant(p);
        plant.reset(1.0, 0.25, 650.0);
        for (int minute = 0; minute < 4; ++minute) plant.advance(60.0, -0.3, 0.5, 0.9);
        Params wrong = p;
        wrong.alpha_fuel *= 1.1;
        wrong.rod_bank_worth *= 0.9;
        Reactor exact_model(p), wrong_model(wrong);
        exact_model.follow(plant);
        wrong_model.follow(plant);
        CHECK_NEAR(wrong_model.reactivity(), plant.reactivity(), 1e-15);
        for (Reactor* r : {&plant, &exact_model, &wrong_model}) r->advance(60.0, 0.2, 0.0, 0.95);
        CHECK_NEAR(exact_model.power(), plant.power(), 1e-10);
        CHECK(std::fabs(wrong_model.power() - plant.power()) > 1e-4);
    }
}

TEST_CASE(invalid_parameters_are_rejected) {
    Params fractions;
    fractions.group_fractions[0] = 0.5;
    CHECK_THROWS(Reactor{fractions}, std::invalid_argument);
    Params temperatures;
    temperatures.t_fuel_nominal = temperatures.t_inlet;
    CHECK_THROWS(Reactor{temperatures}, std::invalid_argument);
    Params flow;
    flow.flow_exponent = 0.5;
    flow.secondary = true;
    CHECK_THROWS(Reactor{flow}, std::invalid_argument);
    CHECK_THROWS(Reactor().advance(0.0, 0.0, 0.0), std::invalid_argument);
}
