#ifndef MLP_H
#define MLP_H

#include "Layer.h"
#include <memory>
#include <map>
#include <fstream>
#include <iomanip>
#include <string>

class MLP {
private:
    std::vector<std::unique_ptr<Layer>> layers_;

public:
    using Parameters =
        std::map<std::string, Tensor<double>>;

    void addLayer(std::unique_ptr<Layer> layer) {

        if (!layer)
            throw std::invalid_argument("Null layer");

        layers_.push_back(std::move(layer));
    }

    Tensor<double> forward(
        const Tensor<double>& x) const {

        if (x.ndim() != 2 || layers_.empty())
            throw std::invalid_argument(
                "Expected matrix and nonempty model");

        auto y = x;

        for (const auto& layer : layers_)
            y = layer->forward(y);

        return y;
    }

    Parameters parameters() const {

        Parameters p;

        for (std::size_t i = 0;
             i < layers_.size(); ++i) {

            if (auto l = dynamic_cast<const Linear*>(
                    layers_[i].get())) {

                auto k = "layer" + std::to_string(i);

                p.emplace(k + ".weight", l->weight());
                p.emplace(k + ".bias", l->bias());
            }
        }

        return p;
    }

    void save(const std::string& path) const {

        std::ofstream f(path);

        if (!f)
            throw std::runtime_error(
                "Cannot open output model");

        auto p = parameters();

        f << p.size() << '\n'
          << std::setprecision(
              std::numeric_limits<double>::max_digits10);

        for (const auto& [key, t] : p) {

            f << key << ' ' << t.ndim();

            for (auto d : t.shape())
                f << ' ' << d;

            f << '\n';

            for (std::size_t i = 0; i < t.size(); ++i)
                f << t.flat(i) << ' ';

            f << '\n';
        }

        f.close();

        if (!f)
            throw std::runtime_error(
                "Model write failed");
    }

    void load(const std::string& path) {

        std::ifstream f(path);

        if (!f)
            throw std::runtime_error(
                "Cannot open input model");

        auto expected = parameters();

        Parameters p;
        std::size_t count;

        if (!(f >> count) ||
            count != expected.size())
            throw std::runtime_error(
                "Parameter count mismatch");

        for (std::size_t i = 0; i < count; ++i) {

            std::string key;
            std::size_t rank;

            if (!(f >> key >> rank) ||
                !expected.count(key) ||
                p.count(key) ||
                rank != expected.at(key).ndim())
                throw std::runtime_error(
                    "Invalid parameter header");

            auto t = expected.at(key);

            for (auto d : t.shape()) {

                std::size_t actual;

                if (!(f >> actual) || actual != d)
                    throw std::runtime_error(
                        "Parameter shape mismatch");
            }

            for (std::size_t j = 0; j < t.size(); ++j) {

                if (!(f >> t.flat(j)) ||
                    !std::isfinite(t.flat(j)))
                    throw std::runtime_error(
                        "Invalid parameter value");
            }

            p.emplace(key, std::move(t));
        }

        std::string extra;

        if (f >> extra)
            throw std::runtime_error(
                "Unexpected model data");

        for (std::size_t i = 0;
             i < layers_.size(); ++i) {

            if (auto l = dynamic_cast<Linear*>(
                    layers_[i].get())) {

                auto k = "layer" + std::to_string(i);

                l->setParameters(
                    p.at(k + ".weight"),
                    p.at(k + ".bias"));
            }
        }
    }
};

#endif