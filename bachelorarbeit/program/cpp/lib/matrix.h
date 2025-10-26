#ifndef CPP_MATRIX_H
#define CPP_MATRIX_H

#include <type_traits>
#include <valarray>
#include <cstdint>
#include <array>
#include <iostream>


template <typename T, std::size_t M, std::size_t N>
class Matrix
{
public:
    Matrix()
    {
//        static_assert(std::is_arithmetic<T>::value, "Only arithmetic data types are supported in the matrix");

        static_assert(M * N != 0, "Invalid Matrix size");
    }

    template <typename U>
    Matrix<typename std::common_type<T, U>::type, M, N> operator+(const Matrix<U, M, N>& rhs) {
        Matrix<typename std::common_type<T, U>::type, M, N> retVal;
        for (decltype(N) i{}; i < M; ++i)
            for (decltype(N) j{}; j < N; ++j)
                retVal.data_[i][j] = this->data_[i][j] + rhs.data_[i][j];
        return retVal;
    }

    template <typename U, decltype(M) O>
    Matrix<typename std::common_type<T, U>::type, M, O> operator*(const Matrix<U, N, O>& rhs)
    {
        Matrix<typename std::common_type<T, U>::type, M, O> retVal;
        for (decltype(M) i{}; i < M; ++i)
            for (decltype(O) k{}; k < O; ++k)
                for (decltype(N) j{}; j < N; ++j)
                    retVal.data_[i][k] += data_[i][j] * rhs.data_[j][k];
        return retVal;
    }

    const std::array<T, N>& operator[](decltype(M) index) const
    {
        return data_[index];
    }

    const std::array<T, N>& at(decltype(M) index) const 
    {
        if (index >= M) 
            throw std::invalid_argument("Index overflow");
        return data_[index];
    }

    std::array<T, N>& operator[](decltype(M) index)
    {
        return data_[index];
    }

    std::array<T, N>& at(decltype(M) index)
    {
        if (index >= M) 
            throw std::invalid_argument("Index overflow");
        return data_[index];
    }


    T& at(decltype(M) i, decltype(N) j)
    {
        if (i >= M || j >= N)
            throw std::invalid_argument("Index overflow");
        return data_[i][j];
    }

    std::array<std::array<T, N>, M> data_{};
};


template <typename T, std::size_t N>
using Vector = Matrix<T, N, 1>;

template <typename T, std::size_t N, std::size_t M>
std::ostream& operator<<(std::ostream& o, const Matrix<T, N, M>& mat)
{
    for (decltype(N) i{}; i < N; ++i) {
        for (decltype(M) j{}; j < M; ++j)
            o << mat.data_[i][j] << '\t';
        o << '\n';
    }
    return o;
}


#endif //CPP_MATRIX_H
