#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "norman/plant.hpp"

using namespace norman;

namespace {

constexpr double kPi = 3.14159265358979323846;

double mean(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

AxialPlant started_plant(const Params& p = Params(), double power = 1.0) {
    AxialPlant plant(p, AxialParams());
    plant.reset(power, 0.25, 650.0);
    return plant;
}

}

TEST_CASE(smallest_eigenvalue_matches_the_closed_form) {
    for (int n : {2, 7, 40, 200}) {
        const std::vector<double> diag(n, 2.0), off(n - 1, -1.0);
        CHECK_NEAR(smallest_eigenvalue(diag, off), 2.0 - 2.0 * std::cos(kPi / (n + 1)), 1e-14);
    }
}

TEST_CASE(uniform_local_reactivity_is_global_reactivity) {
    const AxialCore core(Params{}, AxialParams{});
    std::vector<double> shape;
    for (double rho : {0.0, -0.002, 0.004}) {
        const double lambda = core.solve_eigen(std::vector<double>(core.nodes(), rho), shape);
        CHECK_NEAR(1.0 - lambda, rho, 1e-12);
        CHECK_NEAR(mean(shape), 1.0, 1e-12);
        CHECK_NEAR(shape.front(), shape.back(), 1e-9);
    }
}

TEST_CASE(initialization_is_critical_at_the_design_offset) {
    AxialCore core(Params{}, AxialParams{});
    core.initialize(1.0, 0.25, 650.0);
    CHECK_NEAR(core.axial_offset(), AxialParams().design_axial_offset, 1e-9);
    CHECK_NEAR(core.reactivity(), 0.0, 1e-10);
    CHECK_NEAR(core.k_eff(), 1.0, 1e-10);
}

TEST_CASE(coolant_takes_up_the_heat_of_every_node) {
    const Params p;
    for (double power : {1.0, 0.6}) {
        AxialCore core(p, AxialParams());
        core.initialize(power, 0.25, 650.0);
        double inlet = p.t_inlet;
        for (int i = 0; i < core.nodes(); ++i) {
            const double outlet = 2.0 * core.coolant_temperature()[i] - inlet;
            const double share = p.coolant_flow_capacity() * (outlet - inlet) / p.rated_power;
            CHECK_NEAR(share, power * core.shape()[i] / core.nodes(), 1e-9);
            inlet = outlet;
        }
    }
}

TEST_CASE(full_insertion_takes_the_bank_worth) {
    const Params p;
    const AxialPlant plant = started_plant(p);
    const std::vector<double>& table = plant.rod_worth_table();
    CHECK(static_cast<int>(table.size()) == kRodTablePoints);
    CHECK_NEAR(table.front(), 0.0, 1e-15);
    CHECK_NEAR(table.back(), -p.rod_bank_worth, 0.02 * p.rod_bank_worth);
    CHECK(std::is_sorted(table.rbegin(), table.rend()));
}

TEST_CASE(axial_plant_holds_its_equilibrium) {
    for (bool secondary : {false, true}) {
        Params p;
        p.secondary = secondary;
        AxialPlant plant = started_plant(p, 0.8);
        const double offset = plant.core().axial_offset();
        for (int minute = 0; minute < 10; ++minute) plant.advance(60.0, 0.0, 0.0);
        CHECK_NEAR(plant.point().power(), 0.8, 1e-7);
        CHECK_NEAR(plant.core().axial_offset(), offset, 1e-7);
        CHECK_NEAR(plant.point().reactivity(), plant.core().reactivity(), 1e-12);
    }
}

TEST_CASE(axial_plant_copies_are_independent) {
    const AxialPlant plant = started_plant();
    AxialPlant copy = plant;
    copy.advance(60.0, -0.4, 0.0);
    CHECK(copy.core().axial_offset() < plant.core().axial_offset() - 0.02);
    CHECK_NEAR(plant.point().power(), 1.0, 1e-12);
    CHECK_NEAR(plant.point().rod(), 0.25, 1e-15);
}

TEST_CASE(axial_model_follows_the_plant) {
    AxialPlant plant = started_plant();
    Params wrong;
    wrong.alpha_moderator *= 1.1;
    wrong.rod_bank_worth *= 0.9;
    AxialPlant exact_model = started_plant(), wrong_model = started_plant(wrong);
    for (int minute = 0; minute < 5; ++minute) plant.advance(60.0, -0.3, 0.5);
    exact_model.follow(plant);
    wrong_model.follow(plant);
    CHECK_NEAR(wrong_model.point().reactivity(), plant.point().reactivity(), 1e-12);
    CHECK_NEAR(wrong_model.core().xenon_axial_offset(), plant.core().xenon_axial_offset(), 1e-15);
    for (AxialPlant* r : {&plant, &exact_model, &wrong_model}) r->advance(60.0, 0.2, -0.5);
    CHECK_NEAR(exact_model.point().power(), plant.point().power(), 1e-7);
    CHECK_NEAR(exact_model.core().axial_offset(), plant.core().axial_offset(), 1e-7);
    const double error = std::fabs(wrong_model.point().power() - plant.point().power());
    CHECK(error > 1e-4 && error < 0.03);
}

TEST_CASE(invalid_axial_settings_are_rejected) {
    AxialParams odd;
    odd.nodes = 41;
    CHECK_THROWS(AxialCore(Params{}, odd), std::invalid_argument);
    CHECK_THROWS(AxialPlant(Params{}, AxialParams{}, 0.0), std::invalid_argument);
    AxialCore core(Params{}, AxialParams{});
    const std::vector<double> full(core.nodes(), 1.0), one_short(core.nodes() - 1, 1.0);
    CHECK_THROWS(core.set_poisons(full, one_short, full, full), std::invalid_argument);
}
