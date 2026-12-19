#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace check {

struct Case {
    std::string name;
    std::function<void()> run;
};

inline std::vector<Case>& cases() {
    static std::vector<Case> all;
    return all;
}

struct Registration {
    Registration(std::string name, std::function<void()> run) { cases().push_back({std::move(name), std::move(run)}); }
};

[[noreturn]] inline void fail(const char* file, int line, const std::string& message) {
    std::ostringstream out;
    out << file << ":" << line << ": " << message;
    throw std::logic_error(out.str());
}

inline void near(const char* file, int line, const char* what, double actual, double expected, double tolerance) {
    if (std::fabs(actual - expected) <= tolerance) return;
    std::ostringstream out;
    out.precision(12);
    out << what << " is " << actual << ", expected " << expected << " within " << tolerance;
    fail(file, line, out.str());
}

inline int run_all() {
    int failures = 0;
    for (const Case& c : cases()) {
        try {
            c.run();
            std::printf("ok      %s\n", c.name.c_str());
        } catch (const std::exception& e) {
            ++failures;
            std::printf("FAILED  %s\n        %s\n", c.name.c_str(), e.what());
        }
    }
    std::printf("%zu tests, %d failed\n", cases().size(), failures);
    return failures == 0 ? 0 : 1;
}

}

#define TEST_CASE(name)                                          \
    static void name();                                          \
    static const check::Registration name##_case(#name, name);   \
    static void name()

#define CHECK(condition)                                                   \
    do {                                                                   \
        if (!(condition)) check::fail(__FILE__, __LINE__, #condition);     \
    } while (false)

#define CHECK_NEAR(actual, expected, tolerance) \
    check::near(__FILE__, __LINE__, #actual, (actual), (expected), (tolerance))

#define CHECK_THROWS(expression, exception)                                                      \
    do {                                                                                         \
        bool thrown = false;                                                                     \
        try {                                                                                    \
            expression;                                                                          \
        } catch (const exception&) {                                                             \
            thrown = true;                                                                       \
        }                                                                                        \
        if (!thrown) check::fail(__FILE__, __LINE__, #expression " does not throw " #exception); \
    } while (false)
