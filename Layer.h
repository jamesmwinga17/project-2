#ifndef LAYER_H
#define LAYER_H

#include "Tensor.h"
#include <algorithm>
#include <random>
#include <cmath>

class Layer {
public:
    virtual ~Layer() = default;
    virtual Tensor<double> forward(
        const Tensor<double>& x) const = 0;
};

class Linear : public Layer {
    Tensor<double> w_, b_;

public:
    Linear(std::size_t in, std::size_t out,
           std::mt19937& rng)
        : w_({in, out}), b_({out}) {

        if (!in || !out)
            throw std::invalid_argument("Zero layer width");

        std::uniform_real_distribution<double> d(
            -1 / std::sqrt(double(in)),
             1 / std::sqrt(double(in)));

        for (std::size_t i = 0; i < w_.size(); ++i)
            w_.flat(i) = d(rng);
    }

    Tensor<double> forward(
        const Tensor<double>& x) const override {
        return x.matmul(w_) + b_;
    }

    const Tensor<double>& weight() const {
        return w_;
    }

    const Tensor<double>& bias() const {
        return b_;
    }

    void setParameters(const Tensor<double>& w,
                       const Tensor<double>& b) {
        if (w.shape() != w_.shape() ||
            b.shape() != b_.shape())
            throw std::invalid_argument(
                "Parameter shape mismatch");

        w_ = w;
        b_ = b;
    }
};

class ReLU : public Layer {
public:
    Tensor<double> forward(
        const Tensor<double>& x) const override {

        auto y = x;

        for (std::size_t i = 0; i < y.size(); ++i)
            y.flat(i) = std::max(0.0, y.flat(i));

        return y;
    }
};

#endif