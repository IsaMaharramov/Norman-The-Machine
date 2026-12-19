#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <variant>
#include <vector>

#include "check.hpp"
#include "norman/planner.hpp"

using namespace norman;

namespace {

const std::vector<double> kHold(6, 0.0);

Reactor started_reactor(double power, bool secondary = false) {
    Params p;
    p.substep = 2.0;
    p.secondary = secondary;
    Reactor r(p);
    r.reset(power, 0.25, 650.0);
    return r;
}

}

TEST_CASE(demand_interpolates_the_preview) {
    const BoronPlanner planner(PlannerConfig{}, started_reactor(1.0), PidRods{}, {1.0, 0.72, 0.6, 0.5});
    CHECK_NEAR(planner.demand(0.0), 1.0, 1e-15);
    CHECK_NEAR(planner.demand(8.0), 0.86, 1e-15);
    CHECK_NEAR(planner.demand(15.0), 0.72, 1e-15);
    CHECK_NEAR(planner.demand(45.0), 0.55, 1e-15);
    CHECK_NEAR(planner.demand(240.0), 0.5, 1e-15);
    CHECK(planner.steps() == 240);
}

TEST_CASE(holding_at_steady_power_costs_nothing) {
    for (bool secondary : {false, true}) {
        const RodController rods = secondary ? RodController(TavgRods{}) : RodController(PidRods{});
        const BoronPlanner planner(PlannerConfig{}, started_reactor(0.8, secondary), rods, {0.8, 0.8, 0.8, 0.8});
        const std::vector<double> r = planner.residuals(kHold);
        CHECK(r.size() == static_cast<size_t>(planner.steps() * (secondary ? 6 : 4)) + kHold.size());
        for (double value : r) CHECK_NEAR(value, 0.0, 1e-4);
    }
}

TEST_CASE(rod_controllers_push_toward_the_demand) {
    RodInputs rising;
    rising.power = 0.98;
    rising.rod = 0.3;
    PidRods pid;
    const TavgRods tavg;
    CHECK(pid.act(rising) > 0.0);
    CHECK(tavg.act(rising) > 0.0);
    CHECK_NEAR(pid.integral(), 0.02, 1e-15);
    for (int k = 0; k < 10; ++k) pid.act(rising);
    CHECK_NEAR(pid.integral(), PidRodConfig().integral_limit, 1e-15);

    RodInputs hot;
    hot.rod = 0.3;
    hot.coolant_deviation_10k = 0.3;
    CHECK(tavg.act(hot) < 0.0);
    RodInputs steady;
    steady.rod = 0.3;
    CHECK(PidRods().act(steady) == 0.0);
    CHECK(tavg.act(steady) == 0.0);
}

TEST_CASE(sensitivities_do_not_depend_on_the_threads) {
    for (bool secondary : {false, true}) {
        const RodController rods = secondary ? RodController(TavgRods{}) : RodController(PidRods{});
        const BoronPlanner planner(PlannerConfig{}, started_reactor(1.0, secondary), rods, {0.95, 0.6, 0.6, 1.0});
        const std::vector<double> plan{0.5, -0.5, 1.0, 0.0, 0.2, -1.0};
        const std::vector<double> base = planner.residuals(plan);
        const std::vector<double> serial = planner.sensitivities(plan, base, 0.1, 1);
        CHECK(serial.size() == base.size() * plan.size());
        CHECK(planner.sensitivities(plan, base, 0.1, 6) == serial);
        CHECK(planner.sensitivities(plan, base, 0.1) == serial);

        std::vector<double> shifted = plan;
        shifted[2] -= 0.1;
        const std::vector<double> r = planner.residuals(shifted);
        for (size_t k = 0; k < base.size(); ++k)
            CHECK_NEAR(serial[k * plan.size() + 2], (r[k] - base[k]) / -0.1, 1e-12);
    }
}

TEST_CASE(failed_prediction_gets_the_penalty) {
    Reactor broken = started_reactor(1.0);
    Vec y = broken.state();
    y[kPower] = std::numeric_limits<double>::quiet_NaN();
    broken.set_state(y, 0.25, 650.0, 0.0, 0.0);
    const PlannerConfig config;
    const std::vector<double> r = BoronPlanner(config, broken, PidRods{}, {1.0, 1.0, 1.0, 1.0}).residuals(kHold);
    CHECK(std::all_of(r.begin(), r.end(), [&](double v) { return v == config.failure_penalty; }));
}

TEST_CASE(invalid_plans_are_rejected) {
    const Preview preview{1.0, 1.0, 1.0, 1.0};
    const BoronPlanner planner(PlannerConfig{}, started_reactor(1.0), PidRods{}, preview);
    CHECK_THROWS(planner.simulate({0.0, 0.0}), std::invalid_argument);
    CHECK_THROWS(planner.sensitivities(kHold, {0.0}, 0.1), std::invalid_argument);
    PlannerConfig empty;
    empty.block_steps.clear();
    CHECK_THROWS(BoronPlanner(empty, started_reactor(1.0), PidRods{}, preview), std::invalid_argument);
    PlannerConfig stalled;
    stalled.block_steps[1] = 0;
    CHECK_THROWS(BoronPlanner(stalled, started_reactor(1.0), PidRods{}, preview), std::invalid_argument);
}
