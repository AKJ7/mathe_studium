#ifndef RADON_FOURIER_H
#define RADON_FOURIER_H

#include <cmath>
#include <opencv2/core/mat.hpp>
#include <iostream>
#include <tuple>
#include <complex>
#include "matrix.h"



//cv::Mat fastFourier(const cv::Mat& mat)
void fastFourier(const cv::Mat& mat)
{
    assert(mat.size[0] == mat.size[1]);
    int N = mat.size[0];
//    cv::Mat retVal(N, N, CV_64FC2);
//    for (int k = 0; k < N; ++k)
//        for (int l = 0; l < N; ++l)
//            for (int m = 0; m < N; ++m)
//                for (int n = 0; n < N; ++n)
//                    retVal.at<std::complex<double>>(k, l) += mat.at<double>(m, n)*(std::exp(-std::complex<double>(0, (2*M_PI*(m*k+l*n)/N))));

    Matrix<std::complex<double >, 160, 160> retVal;
    for (int k = 0; k < N; ++k)
        for (int l = 0; l < N; ++l)
            for (int m = 0; m < N; ++m)
                for (int n = 0; n < N; ++n)
                    retVal.at(k, l) += mat.at<double>(m, n)*(std::exp(-std::complex<double>(0, (2*M_PI*(m*k+l*n)/N))));

    std::cout << retVal << '\n';
//    return retVal;
}




#endif //RADON_FOURIER_H
