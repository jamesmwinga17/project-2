#ifndef TENSOR_H
#define TENSOR_H

#include <cstddef>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

template <typename T>
class Tensor {
private:
    std::vector<std::size_t> shape_;
    std::vector<T> data_;

    static std::size_t countElements(
        const std::vector<std::size_t>& dims) {

        if (dims.empty()) return 0;

        std::size_t total = 1;

        for (std::size_t d : dims) {
            if (d == 0) return 0;

            if (total >
                std::numeric_limits<std::size_t>::max() / d)
                throw std::overflow_error(
                    "Tensor shape is too large");

            total *= d;
        }

        return total;
    }

    std::size_t indexOf(
        const std::vector<std::size_t>& indices) const {

        if (indices.size() != shape_.size() ||
            shape_.empty())
            throw std::out_of_range(
                "Wrong number of tensor indices");

        std::size_t offset = 0;

        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] >= shape_[i])
                throw std::out_of_range(
                    "Tensor index out of bounds");

            offset = offset * shape_[i] + indices[i];
        }

        return offset;
    }

    void checkShape(const Tensor<T>& other) const {
        if (shape_ != other.shape_)
            throw std::invalid_argument(
                "Tensor shapes must match");
    }

public:
    Tensor() = default;

    explicit Tensor(
        const std::vector<std::size_t>& shape)
        : shape_(shape),
          data_(countElements(shape), T{}) {}

    std::size_t ndim() const {
        return shape_.size();
    }

    std::size_t size() const {
        return data_.size();
    }

    const std::vector<std::size_t>& shape() const {
        return shape_;
    }

    T& at(const std::vector<std::size_t>& indices) {
        return data_.at(indexOf(indices));
    }

    const T& at(
        const std::vector<std::size_t>& indices) const {
        return data_.at(indexOf(indices));
    }

    void reshape(
        const std::vector<std::size_t>& newShape) {

        if (countElements(newShape) != size())
            throw std::invalid_argument(
                "Reshape must preserve element count");

        shape_ = newShape;
    }

    void flatten() {
        shape_ = {size()};
    }

    T& flat(std::size_t i) {
        return data_.at(i);
    }

    const T& flat(std::size_t i) const {
        return data_.at(i);
    }

    Tensor matmul(const Tensor& other) const {

        if (ndim() != 2 || other.ndim() != 2 ||
            shape_[1] != other.shape_[0])
            throw std::invalid_argument(
                "Incompatible matrix shapes");

        const auto m = shape_[0];
        const auto k = shape_[1];
        const auto n = other.shape_[1];

        Tensor result({m, n});

        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t p = 0; p < k; ++p)
                for (std::size_t j = 0; j < n; ++j)
                    result.data_[i*n+j] +=
                        data_[i*k+p] *
                        other.data_[p*n+j];

        return result;
    }

    Tensor<T> operator+(const Tensor<T>& other) const {

        if (ndim() == 2 && other.ndim() == 1 &&
            shape_[1] == other.shape_[0]) {

            Tensor result(shape_);

            for (std::size_t i = 0; i < size(); ++i)
                result.data_[i] =
                    data_[i] +
                    other.data_[i % shape_[1]];

            return result;
        }

        checkShape(other);

        Tensor<T> result(shape_);

        for (std::size_t i = 0; i < size(); ++i)
            result.data_[i] =
                data_[i] + other.data_[i];

        return result;
    }

    Tensor<T> operator-(const Tensor<T>& other) const {

        checkShape(other);

        Tensor<T> result(shape_);

        for (std::size_t i = 0; i < size(); ++i)
            result.data_[i] =
                data_[i] - other.data_[i];

        return result;
    }

    Tensor<T> operator*(const Tensor<T>& other) const {

        checkShape(other);

        Tensor<T> result(shape_);

        for (std::size_t i = 0; i < size(); ++i)
            result.data_[i] =
                data_[i] * other.data_[i];

        return result;
    }

    T sum() const {
        return std::accumulate(
            data_.begin(), data_.end(), T{});
    }

    double mean() const {

        if (data_.empty())
            throw std::domain_error(
                "Mean undefined for empty tensor");

        return static_cast<double>(sum()) /
               static_cast<double>(size());
    }

    void printInfo() const {

        std::cout << "Shape: [";

        for (std::size_t i = 0; i < shape_.size(); ++i) {
            if (i) std::cout << ", ";
            std::cout << shape_[i];
        }

        std::cout << "]\nDimensions: " << ndim()
                  << "\nElements: " << size() << '\n';
    }
};

#endif