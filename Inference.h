#ifndef INFERENCE_H
#define INFERENCE_H

#include "MLP.h"

inline std::vector<std::size_t> argmax(
    const Tensor<double>& scores) {

    if (scores.ndim() != 2 || !scores.shape()[1])
        throw std::invalid_argument("Invalid scores");

    std::vector<std::size_t> result(
        scores.shape()[0]);

    for (std::size_t i = 0; i < result.size(); ++i)
        for (std::size_t j = 1;
             j < scores.shape()[1]; ++j)

            if (scores.at({i, j}) >
                scores.at({i, result[i]}))

                result[i] = j;

    return result;
}

inline std::vector<std::size_t> predict(
    const MLP& model,
    const Tensor<double>& images,
    std::size_t batch) {

    if (images.ndim() != 4 ||
        images.shape()[1] != 3 ||
        images.shape()[2] != 32 ||
        images.shape()[3] != 32 ||
        !batch || batch > images.shape()[0])

        throw std::invalid_argument(
            "Invalid images or batch size");

    std::vector<std::size_t> result;

    for (std::size_t start = 0;
         start < images.shape()[0];) {

        auto n = std::min(
            batch, images.shape()[0] - start);

        Tensor<double> x({n, 3, 32, 32});

        for (std::size_t i = 0; i < x.size(); ++i)
            x.flat(i) = images.flat(start * 3072 + i);

        x.reshape({n, 3072});

        auto scores = model.forward(x);

        if (scores.shape() !=
            std::vector<std::size_t>{n, 5})

            throw std::invalid_argument(
                "Expected five scores per image");

        auto p = argmax(scores);

        result.insert(
            result.end(), p.begin(), p.end());

        start += n;
    }

    return result;
}

inline double accuracy(
    const std::vector<std::size_t>& p,
    const Tensor<int>& labels) {

    if (p.empty() ||
        labels.shape() !=
        std::vector<std::size_t>{p.size(), 1})

        throw std::invalid_argument("Invalid labels");

    std::size_t correct = 0;

    for (std::size_t i = 0; i < p.size(); ++i) {

        int y = labels.flat(i);

        if (y < 0 || y > 4 || p[i] > 4)
            throw std::invalid_argument("Invalid class");

        correct +=
            p[i] == static_cast<std::size_t>(y);
    }

    return double(correct) / p.size();
}

#endif