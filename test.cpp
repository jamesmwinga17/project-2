#include "Inference.h"
#include <cstdio>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int passed = 0;

void check(bool condition, const std::string& label) {

    if (!condition)
        throw std::runtime_error("FAILED: " + label);

    ++passed;

    std::cout << "PASS " << passed
              << ": " << label << '\n';
}

template <typename E, typename F>
void checkThrows(F action, const std::string& label) {

    bool caught = false;

    try {
        action();
    } catch (const E&) {
        caught = true;
    }

    check(caught, label);
}

int main() {

    try {

        Tensor<int> empty;

        check(empty.ndim() == 0 && empty.size() == 0,
              "default construction");

        checkThrows<std::domain_error>(
            [&] { (void)empty.mean(); },
            "empty mean rejected");

        Tensor<int> one({5});

        check(one.ndim() == 1 && one.size() == 5,
              "1D construction");

        one.at({3}) = 9;

        check(one.at({3}) == 9,
              "1D writing and reading");

        check(one.at({0}) == 0,
              "zero-initialized data");

        Tensor<double> a({2, 3, 4});

        check(a.ndim() == 3 && a.size() == 24,
              "3D dimensions and size");

        check(a.shape() ==
              std::vector<std::size_t>({2, 3, 4}),
              "shape accessor");

        a.at({1, 2, 3}) = 5.5;

        const Tensor<double>& constA = a;

        check(constA.at({1, 2, 3}) == 5.5,
              "const indexing");

        check(a.at({0, 0, 0}) == 0.0,
              "3D initial value");

        checkThrows<std::out_of_range>(
            [&] { (void)a.at({2, 0, 0}); },
            "first axis bounds");

        checkThrows<std::out_of_range>(
            [&] { (void)a.at({1, 2, 4}); },
            "last axis bounds");

        checkThrows<std::out_of_range>(
            [&] { (void)a.at({1, 2}); },
            "wrong index count");

        a.reshape({6, 4});

        check(a.shape() ==
              std::vector<std::size_t>({6, 4}) &&
              a.at({5, 3}) == 5.5,
              "reshape preserves order");

        checkThrows<std::invalid_argument>(
            [&] { a.reshape({5, 5}); },
            "invalid reshape rejected");

        check(a.shape() ==
              std::vector<std::size_t>({6, 4}),
              "failed reshape preserves shape");

        a.flatten();

        check(a.shape() ==
              std::vector<std::size_t>({24}) &&
              a.at({23}) == 5.5,
              "flatten preserves values");

        Tensor<int> x({2, 2}), y({2, 2});

        x.at({0, 0}) = 1;
        x.at({0, 1}) = 2;
        x.at({1, 0}) = 3;
        x.at({1, 1}) = 4;

        y.at({0, 0}) = 5;
        y.at({0, 1}) = 6;
        y.at({1, 0}) = 7;
        y.at({1, 1}) = 8;

        auto add = x + y;
        auto sub = x - y;
        auto mul = x * y;

        check(add.at({0, 0}) == 6 &&
              add.at({1, 1}) == 12,
              "element-wise addition");

        check(sub.at({0, 0}) == -4 &&
              sub.at({1, 1}) == -4,
              "element-wise subtraction");

        check(mul.at({0, 0}) == 5 &&
              mul.at({1, 1}) == 32,
              "element-wise multiplication");

        check(x.sum() == 10, "integer sum");

        check(x.mean() == 2.5,
              "integer mean returns double");

        check(x.at({0, 0}) == 1 &&
              y.at({0, 0}) == 5,
              "operators do not mutate operands");

        Tensor<int> incompatible({4});

        checkThrows<std::invalid_argument>(
            [&] { (void)(x + incompatible); },
            "addition shape mismatch");

        checkThrows<std::invalid_argument>(
            [&] { (void)(x - incompatible); },
            "subtraction shape mismatch");

        checkThrows<std::invalid_argument>(
            [&] { (void)(x * incompatible); },
            "multiplication shape mismatch");

        Tensor<float> f({2});

        f.at({0}) = 1.25f;
        f.at({1}) = 2.75f;

        check(std::abs(f.mean() - 2.0) < 1e-6,
              "float data type");

        Tensor<int> zero({2, 0});

        check(zero.ndim() == 2 && zero.size() == 0,
              "zero-sized dimension");

        checkThrows<std::out_of_range>(
            [&] { (void)zero.at({0, 0}); },
            "zero-sized tensor bounds");

        checkThrows<std::out_of_range>(
            [&] { (void)empty.at({}); },
            "default tensor bounds");

        checkThrows<std::invalid_argument>(
            [&] { one.reshape({2, 3}); },
            "reshape count mismatch");

        // Project 2 tests

        auto mm = x.matmul(y);

        check(mm.at({0, 0}) == 19 &&
              mm.at({0, 1}) == 22 &&
              mm.at({1, 0}) == 43 &&
              mm.at({1, 1}) == 50,
              "matrix multiplication");

        checkThrows<std::invalid_argument>(
            [&] { x.matmul(incompatible); },
            "invalid matmul rank");

        Tensor<int> wrong({3, 2});

        checkThrows<std::invalid_argument>(
            [&] { x.matmul(wrong); },
            "invalid matmul dimensions");

        Tensor<int> bias({2});

        bias.flat(0) = 10;
        bias.flat(1) = 20;

        auto broadcast = x + bias;

        check(broadcast.flat(0) == 11 &&
              broadcast.flat(1) == 22 &&
              broadcast.flat(2) == 13 &&
              broadcast.flat(3) == 24,
              "broadcast across rows");

        std::mt19937 rng(7);

        Linear linear(2, 2, rng);

        Tensor<double> w({2, 2});
        Tensor<double> b({2});
        Tensor<double> input({1, 2});

        w.flat(0) = 2;
        w.flat(3) = 3;

        b.flat(0) = 1;
        b.flat(1) = -1;

        input.flat(0) = 4;
        input.flat(1) = -2;

        linear.setParameters(w, b);

        auto output = linear.forward(input);

        check(output.flat(0) == 9 &&
              output.flat(1) == -7,
              "linear known output");

        ReLU relu;

        auto activated = relu.forward(output);

        check(activated.flat(0) == 9 &&
              activated.flat(1) == 0,
              "ReLU");

        check(argmax(output) ==
              std::vector<std::size_t>{0},
              "argmax");

        MLP model;

        auto l =
            std::make_unique<Linear>(3072, 5, rng);

        Tensor<double> weights({3072, 5});
        Tensor<double> biases({5});

        biases.flat(3) = 1;

        l->setParameters(weights, biases);

        model.addLayer(std::move(l));

        model.addLayer(std::make_unique<ReLU>());

        Tensor<double> images({5, 3, 32, 32});
        Tensor<int> labels({5, 1});

        for (std::size_t i = 0; i < 4; ++i)
            labels.flat(i) = 3;

        auto p = predict(model, images, 2);

        check(p == std::vector<std::size_t>(5, 3),
              "partial final batch");

        check(p == predict(model, images, 1) &&
              p == predict(model, images, 5),
              "batch size invariance");

        check(std::abs(accuracy(p, labels) - 0.8)
              < 1e-12,
              "known accuracy");

        checkThrows<std::invalid_argument>(
            [&] { predict(model, images, 0); },
            "zero batch rejected");

        checkThrows<std::invalid_argument>(
            [&] { predict(model, images, 6); },
            "oversized batch rejected");

        model.save("test_model.txt");

        MLP restored;

        restored.addLayer(
            std::make_unique<Linear>(3072, 5, rng));

        restored.addLayer(
            std::make_unique<ReLU>());

        restored.load("test_model.txt");

        check(
            restored.parameters()
                .at("layer0.bias").flat(3) == 1 &&
            predict(restored, images, 2) == p,
            "model round trip");

        MLP wrongModel;

        wrongModel.addLayer(
            std::make_unique<Linear>(2, 5, rng));

        checkThrows<std::runtime_error>(
            [&] { wrongModel.load("test_model.txt"); },
            "incompatible saved shape");

        {
            std::ofstream f("test_model.txt");
            f << 0;
        }

        checkThrows<std::runtime_error>(
            [&] { restored.load("test_model.txt"); },
            "missing parameters");

        std::remove("test_model.txt");

        checkThrows<std::runtime_error>(
            [&] { restored.load("test_model.txt"); },
            "missing file");

        std::cout << "\nRepresentative tensor info:\n";

        x.printInfo();

        std::cout << "\nALL " << passed
                  << " TESTS PASSED\n";

        return 0;

    } catch (const std::exception& e) {

        std::cerr << e.what() << '\n';

        return 1;
    }
}