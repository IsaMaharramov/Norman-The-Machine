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
