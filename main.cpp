#include "Inference.h"

int main() {

    try {

        std::mt19937 rng(42);

        constexpr std::size_t N = 103;
        constexpr std::size_t B = 16;

        Tensor<double> images({N, 3, 32, 32});
        Tensor<int> labels({N, 1});

        std::uniform_real_distribution<double>
            pixel(0, 1);

        std::uniform_int_distribution<int>
            label(0, 4);

        for (std::size_t i = 0; i < images.size(); ++i)
            images.flat(i) = pixel(rng);

        for (std::size_t i = 0; i < N; ++i)
            labels.flat(i) = label(rng);

        auto build = [&]() {

            MLP m;

            m.addLayer(
                std::make_unique<Linear>(3072, 128, rng));

            m.addLayer(
                std::make_unique<ReLU>());

            m.addLayer(
                std::make_unique<Linear>(128, 5, rng));

            return m;
        };

        auto model = build();

        auto p = predict(model, images, B);

        std::cout << "Images: " << N
                  << "; batch size: " << B
                  << "; final batch: " << N % B
                  << '\n';

        std::cout << "Accuracy: "
                  << 100 * accuracy(p, labels)
                  << "%\n";

        model.save("model.txt");

        auto restored = build();

        restored.load("model.txt");

        if (p != predict(restored, images, B))
            throw std::runtime_error("Reload mismatch");

        std::cout
            << "Saved and reloaded model: "
            << "predictions match\n";

    } catch (const std::exception& e) {

        std::cerr << e.what() << '\n';

        return 1;
    }

    return 0;
}