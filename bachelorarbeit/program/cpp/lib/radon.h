#ifndef CPP_RADON_H
#define CPP_RADON_H

#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include "matrix.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <iostream>
#include <tuple>
#include <vector>
#include <thread>
#include <execution>
#include <mutex>
#include <atomic>
#include <utility>


void radon_normalize(cv::Mat &src, int type, bool sc);


class Fourier
{
public:
    /**
     * Replaces data[1, ... , 2*nn] by its discrete Fourier Transform, if isign is input as 1, or replaces
     * data[1, ... , 2*nn] by nn times its inverse discrete Fourier transform, if the isign is input as -1.
     * data is a complex array of length nn or, equivalently, a real array of length 2*nn. nn MUST be an
     * integer power of 2 (this is not checked for!)
     * @param data
     * @param nn
     * @param sign
     */
    static void four1(std::vector<double>& data, std::size_t nn, int isign)
    {
        unsigned long n, mmax, m, j, istep, i;
        double wtemp, wr, wpr, wpi, wi, theta;
        double tempr, tempi;
        n = nn << 1;
        j = 1;
        for (i = 1; i < n; i += 2)
        {
            if (j > i) {
                std::swap(data[j], data[i]);
                std::swap(data[j+1], data[i+1]);
            }
            m = nn;
            while (m >= 2 && j > m) {
                j -= m;
                m >>= 1;
            }
            j += m;
        }
        mmax = 2;
        while (n > mmax) {
            istep = mmax << 1;
            theta = isign * (2 * M_PI / mmax);
            wtemp = std::sin(0.5 * theta);
            wpr = -2.0 * wtemp * wtemp;
            wpi = std::sin(theta);
            wr = 1.0;
            wi = 0.0;
            for (m = 1; m < mmax; m += 2) {
                for (i = m; i <= n; i += istep) {
                    j = i + mmax;
                    tempr = wr * data[j] - wi* data[j+1];
                    tempi = wr * data[j+1] + wi * data[j];
                    data[j] = data[i] - tempr;
                    data[j+1] = data[i+1] - tempi;
                    data[i] += tempr;
                    data[i+1] += tempi;
                }
                wr = (wtemp = wr) * wpr - wi * wpi + wr;
                wi = wi * wpr + wtemp * wpi + wi;
            }
            mmax = istep;
        }
    }

    /**
     * Calculates the Fourier the Fourier transform of a set of n real-valued data points. Return data
     * (which is stored in an std::vector<double>) by the positive frequency half of its complex Fourier Transform.
     * The real-valued first and last components of the complex transform are returned as elements data[1] and data[2],
     *  respectively. n must be a power of 2. This routine also calculates the inverse transform of a complex data
     *  array if it is the transform of a complex data array if it is the transfomr of real data. (Result in this case
     *  must be multiplied by 2/n.)
     *  @cite Numerical Recipes in C. Page 513: FFT of Real Functions, Sine and Cosine Transforms
     * @param f
     * @return Fast fourier transformed values
     */
    static void FFT(std::vector<double>& data, std::size_t n, int isign)
    {
        unsigned long i, i1, i2, i3, i4, np3;
        double c1=0.5, c2, h1r, h1i, h2r, h2i;
        double wr, wi, wpr, wpi, wtemp;
        double theta = M_PI / (n >> 1u);
        if (isign == 1) {
            c2 = -0.5;
            four1(data, n >> 1u, 1);
        } else {
            c2 = 0.5;
            theta = -theta;
        }
        wtemp = std::sin(0.5 * theta);
        wpr = -2.0 * wtemp * wtemp;
        wpi = std::sin(theta);
        wr = 1.0 + wpr;
        wi = wpi;
        np3 = n + 3;
        for (i = 2; i <= (n >> 2u); ++i) {
            i4 = 1 + (i3 = np3 - (i2 = 1 + (i1= i + i - 1)));
            h1r = c1 * (data[i1] + data[i3]);
            h1i = c1 * (data[i2] - data[i4]);
            h2r = -c2 * (data[i2] + data[i4]);
            h2i = c2 * (data[i1] - data[i3]);
            data[i1] = h1r + wr * h2r - wi * h2i;
            data[i2] = h1i + wr * h2i + wi * h2r;
            data[i3] = h1r - wr * h2r + wi * h2i;
            data[i4] = -h1i + wr * h2i + wi * h2r;
            wr = (wtemp = wr) * wr - wi * wpi + wr;
            wi = wi * wpr + wtemp * wpi + wi;
        }
        if (isign == 1) {
            data[1] = (h1r = data[1]) + data[2];
            data[2] = h1r - data[2];
        } else {
            data[1] = c1 * ((h1r = data[i]) + data[2]);
            data[2] = c1 * (h1r - data[2]);
            four1(data, n >> 1u, -1);
        }
    }

    void fourn(std::vector<double>& data, std::vector<unsigned long>& nn, int ndim, int isign)
    {
        int idim;
        unsigned long i1, i2, i3, i2rev, i3rev, ip1, ip2, ip3, ifp1, ifp2;
        unsigned long ibit, k1, k2, n, nprev, nrem, ntot;
        double tempi, tempr;
        double theta, wi, wpi, wpr, wr, wtemp;

        for (ntot = 1, idim = 1; idim <= ndim; idim++)
            ntot *= nn[idim];
        nprev = 1;
        for (idim = ndim; idim >= 1; --idim) {
            n = nn[idim];
            nrem = ntot / (n * nprev);
            ip1 = nprev << 1;
            ip2 = ip1 * n;
            ip3 = ip2 * nrem;
            i2rev = 1;
            for (i2 = 1; i2 <= ip2; i2 += ip1) {
                if (i2 < i2rev) {
                    for (i1 = i2; i1 <= i2+ip1-2; i1 += 2) {
                        for (i3 = i1; i3 <= ip3; i3 += ip2) {
                            i3rev = i2rev + i3 - i2;
                            std::swap(data[i3], data[i3rev]);
                            std::swap(data[i3+1], data[i3rev+1]);
                        }
                    }
                }
                ibit = ip2 >> 1;
                while (ibit >= ip1 && i2rev > ibit) {
                    i2rev -= ibit;
                    ibit >>= 1;
                }
                i2rev += ibit;
            }
            ifp1 = ip1;
            while (ifp1 < ip2) {
                ifp2 = ifp1 << 1;
                theta = isign * 2 * M_PI / (ifp2 / ip1);
                wtemp = std::sin(0.5 * theta);
                wpr = -2.0 * wtemp * wtemp;
                wpi = std::sin(theta);
                wr = 1.0;
                wi = 0.0;
                for (i3 = 1; i3 <= ifp1; i3 += ip1) {
                    for (i1 = i3; i1 <= i3 + ip1 - 2; i1 += 2) {
                        for (i2 = i1; i2 <= ip3; i2 += ifp2) {
                            k1 = i2;
                            k2 = k1 + ifp1;
                            tempr = static_cast<double>(wr) * data[k2] - static_cast<double>(wi) * data[k2 + 1];
                            tempi = static_cast<double>(wr) * data[k2 + 2] + static_cast<double>(wi) * data[k2];
                            data[k2] = data[k1] - tempr;
                            data[k2 + 1] = data[k1 + 1] - tempi;
                            data[k1] += tempr;
                            data[k1 + 1] += tempi;
                        }
                    }
                    wr = (wtemp = wr)*wpr-wi*wpi*wr;
                    wi=wi*wpr+wtemp*wpi+wi;
                }
                ifp1 = ifp2;
            }
            nprev *= n;
        }
    }

    /**
     * @param speq
     * @param nn1
     * @param nn2
     * @param nn3
     * @param isign
     */
    void rlft3(std::vector<std::vector<std::vector<double>>>& data, std::vector<std::vector<double>>& speq, unsigned long nn1,
            unsigned long nn2, unsigned long nn3, int isign) {
        unsigned long i1, i2, i3, j1, j2, j3, ii3;
        std::vector<unsigned long> nn(4);
        double theta, wi, wpi, wpr, wr, wtemp;
        double c1, c2, h1r, h1i, h2r, h2i;

        // TODO
        if (data.size() * data[0].size() * data[0][0].size() != nn1 * nn2 * nn3)
            throw std::length_error("Invalid dimension");
        c1 = 0.5;
        c2 = -0.5 * isign;
        theta = isign * 2 * M_PI / nn3;
        wtemp = std::sin(0.5 * theta);
        wpr = -2.0 * wtemp * wtemp;
        wpi = std::sin(theta);
        nn[1] = nn1;
        nn[2] = nn2;
        nn[3] = nn3 >> 1u;
        if (isign == 1) {
            fourn(data[1][1], nn, 3, isign);
            for (i1 = 1; i1 <= nn1; i1++)
                for (i2 = 1, j2 = 0; i2 <= nn2; i2++) {
                    speq[i1][++j2] = data[i1][i2][1];
                    speq[i1][++j2] = data[i1][i2][2];
                }
        }
        for (i1 = 1; i1 <= nn1; i1++) {
            j1 = (i1 != 1 ? nn1 - i1 + 2 : 1);
            wr = 1.0;
            wi = 0.0;
            for (ii3 = 1, i3 = 1; i3 <= (nn3 >> 2) + 1; i3++, ii3 += 2) {
                for (i2 = 1; i2 <= nn2; i2++) {
                    if (i3 == 1) {
                        j2 = (i2 != 1 ? ((nn2 - i2) << 1) + 3: 1);
                        h1r = c1 * (data[i1][i2][1] + speq[j1][j2]);
                        h1i = c1 * (data[i1][i2][2] - speq[j1][j2+1]);
                        h2i = c2 * (data[i1][i2][1] - speq[j1][j2]);
                        h2r = -c2 * (data[i1][i2][2] + speq[j1][j2+1]);
                        data[i1][i2][1] = h1r + h2r;
                        data[i1][i2][2] = h1i + h2i;
                        speq[j1][j2] = h1r - h2r;
                        speq[j1][j2+1] = h2i - h1i;
                    } else {
                        j2 = (i2 != 1 ? nn2 - i2 + 2: 1);
                        j3 = nn3 + 3 - (i3 << 1);
                        h1r = c1 * (data[i1][i2][ii3] + data[j1][j2][j3]);
                        h1i = c1 * (data[i1][i2][ii3 + 1] - data[j1][j2][j3+1]);
                        h2i = c2 * (data[i1][i2][ii3] - data[j1][j2][j3]);
                        h2r = -c1 * (data[i1][i2][ii3+1] + data[j1][j2][j3+1]);
                        data[i1][i2][ii3] = h1r + wr * h2r - wi * h2i;
                        data[i1][i2][ii3+1] = h1i + wr * h2i + wi * h2r;
                        data[i1][i2][j3] = h1r + wr * h2r - wi * h2i;
                        data[i1][i2][j3+1] = -h1i + wr * h2i + wi * h2r;
                    }
                }
                wr = (wtemp = wr)*wpr - wi * wpi + wr;
                wi = wi * wpr + wtemp * wpi + wi;
            }
        }

        if (isign)
            fourn(data[1][1], nn, 3, isign);

    }


};


class Radon
{
public:
    template <typename T>
    static inline auto deg2rad(T value) -> typename std::enable_if<std::is_arithmetic<T>::value, double>::type
    {
        return static_cast<double>(value * M_PI) / 180;
    }

    static auto transform(const cv::Mat& image, const std::vector<double>& theta = {}) -> cv::Mat
    {
        if (image.dims != 2)
            throw std::length_error("Expected matrix of dimension 2. Got: " + std::to_string(image.dims));
        if (image.size[0] != image.size[1])
            throw std::length_error("Expected square matrix");
        auto size = image.size[0];
        cv::Mat sinogram(size, theta.size(), CV_64F);
        cv::Mat paddedImage;
        image.convertTo(paddedImage, CV_64F, 1.0/255, 0);
        uint64_t center = size/2, counter = 0;
        for (auto rawAngle: theta)
        {
            cv::Mat rotated;
            auto angle = deg2rad(rawAngle);
            auto cos_a = std::cos(angle), sin_a = std::sin(angle);
            cv::Mat transformMatrix(2, 3, CV_64F);
            transformMatrix.at<double>(0, 0) = cos_a;
            transformMatrix.at<double>(0, 1) = sin_a;
            transformMatrix.at<double>(0, 2) = -(center * (cos_a + sin_a - 1));
            transformMatrix.at<double>(1, 0) = -sin_a;
            transformMatrix.at<double>(1, 1) = cos_a;
            transformMatrix.at<double>(1, 2) = -(center * (cos_a - sin_a - 1));
            cv::warpAffine(paddedImage, rotated, transformMatrix, sinogram.size());
            for (auto i = 0; i < size; ++i) {
                sinogram.at<double>(i, counter) = cv::sum(rotated.col(i))[0];
            }
            ++counter;
        }
        radon_normalize(sinogram, CV_64F, true);
        sinogram.at<double>(0,0) = 1;
        return sinogram;
    }

    template <typename EXECUTION_POLICY>
    static auto transform(EXECUTION_POLICY&& policy, const cv::Mat& image, const std::vector<double>& theta) -> cv::Mat
    {
        if (image.dims != 2)
            throw std::length_error("Expected matrix of dimension 2. Got: " + std::to_string(image.dims));
        if (image.size[0] != image.size[1])
            throw std::length_error("Expected square matrix");
        auto size = image.size[0];
        cv::Mat sinogram(size, theta.size(), CV_64F);
        cv::Mat paddedImage;
        image.convertTo(paddedImage, CV_64F, 1.0/255, 0);
        uint64_t center = size/2;
        std::mutex m;
        std::atomic<std::uint64_t> counter{};
        std::vector<std::pair<std::uint64_t, double>> val;
        std::for_each(theta.begin(), theta.end(), [&](double value)
        {
            val.emplace_back(counter++, value);
        });
        auto singleAngle = [&](const std::pair<std::uint64_t, double>& val){
            auto [counter, rawAngle] = val;
            cv::Mat rotated;
            auto angle = deg2rad(rawAngle);
            auto cos_a = std::cos(angle), sin_a = std::sin(angle);
            cv::Mat transformMatrix(2, 3, CV_64F);
            transformMatrix.at<double>(0, 0) = cos_a;
            transformMatrix.at<double>(0, 1) = sin_a;
            transformMatrix.at<double>(0, 2) = -(center * (cos_a + sin_a - 1));
            transformMatrix.at<double>(1, 0) = -sin_a;
            transformMatrix.at<double>(1, 1) = cos_a;
            transformMatrix.at<double>(1, 2) = -(center * (cos_a - sin_a - 1));
            cv::warpAffine(paddedImage, rotated, transformMatrix, sinogram.size());
            for (auto i = 0; i < size; ++i) {
                sinogram.at<double>(i, counter) = cv::sum(rotated.col(i))[0];
            }
        };
        std::for_each(policy, val.begin(), val.end(), singleAngle);
        radon_normalize(sinogram, CV_64F, true);
        return sinogram;
    }

    template <typename T>
    static std::vector<T> arange(double start, double end, double step = 1)
    {
        std::vector<T> ret;
        assert(start <= end);
        if (start == end)
            return ret;
        double counter = start;
        do {
            ret.emplace_back(counter);
            counter += step;
        } while (counter < end && counter > start);
        return ret;
    }

    static cv::Mat getFourierFilter(std::size_t size, const std::string& filterName)
    {
        std::vector<int> left = arange<int>(1, (static_cast<double>(size) / 2) + 1, 2);
        std::vector<int> right = arange<int>((static_cast<double>(size) / 2 - 1), 0, -2);
        left.insert(left.end(), right.begin(), right.end());
        std::vector<double> f(size);
        f[0] = 0.25;
        decltype(f)::size_type counter{};
        auto iter = left.begin();
        for (counter = 1; counter < f.size(); counter += 2)
        {
            f[counter] = -1.0 / std::pow((M_PI * *iter++), 2);
        }


        // Computing the ramp filter from the fourier transform of its frequency domain representation lessens
        // artifacts and removes a small bias as explained in [1], chap 3. Equation 61
        Fourier::FFT(f, f.size(), 1);
        std::vector<double> fourierFilter(f.size());
        std::transform(f.begin(), f.end(), fourierFilter.begin(), [](double value) { return value * 2;});
        if (filterName == "ramp") {
        } else if (filterName == "shepp-logan") {

        } else if (filterName == "cosine") {

        } else if (filterName == "hamming") {

        } else if (filterName == "hann") {

        } else {

        }
        return cv::Mat(fourierFilter);
    }

    static auto invert(
            const cv::Mat& sinogram,
            const std::vector<double>& theta = {},
            const std::string& filter_name = "ramp",
            const std::string& interpolation = "linear",
            const bool circle = true
                    ) -> cv::Mat
    {
        if (sinogram.dims != 2)
            throw std::length_error("Expected matrix of dimension 2. Got: " + std::to_string(sinogram.dims));
        assert(!theta.empty());
        const std::size_t anglesCount = theta.size();
        if (anglesCount != sinogram.size[1])
            throw std::length_error("The given 'theta' does not match the number of projections in the sinogram");
        constexpr std::array<const char*, 3> interpolationType = {"linear", "nearest", "cubic"};
        if (std::find(interpolationType.begin(), interpolationType.end(), interpolation) == interpolationType.end())
            throw std::invalid_argument("Unknown interpolation: " + interpolation);
        constexpr std::array<const char*, 5> filter_type = {"ramp", "shepp-logan", "cosine", "hamming", "hann"};
        if (!filter_name.empty() && std::find(filter_type.begin(), filter_type.end(), filter_name) == filter_type.end())
            throw std::invalid_argument("Unknown filter type: " + filter_name);
        const std::size_t imgShape = sinogram.size[0];
        const std::size_t outputSize = imgShape;
        const std::size_t projectionSizePadded = std::max_element(64, static_cast<int>(std::pow(2, std::ceil(std::log2(2 * imgShape)))));
        std::array<std::pair<std::size_t, std::size_t>, 2> padWidth = {std::make_pair(std::size_t(0), projectionSizePadded - imgShape), {0, 0}};
        // Pad image
        cv::Mat img(projectionSizePadded, projectionSizePadded, sinogram.type(), cv::Scalar(0));
        sinogram.copyTo(img);

        // Apply filter in Fourier domain
        const auto fourierFilter = getFourierFilter(projectionSizePadded, filter_name);
//        const auto projection = Fourier::rlft3() * fourierFilter;
//        const auto radonFiltered =

        cv::Mat original;

        return original;
    }
};




using Coord = std::pair<float, float>;
using Map = std::vector<std::vector<Coord>>;

struct thread_data
{
    cv::Mat dst, src;
    int start, end;
    float d_theta, p_mid;
    Map* map;
};

void sinogram_p(thread_data thread)
{
    for (int x = 0; x < thread.map->size(); ++x) {
        for (int y = 0; y < (*thread.map)[0].size(); ++y) {
            float theta = (*thread.map)[x][y].second - thread.start * thread.d_theta;
            float r = (*thread.map)[x][y].first;
            for (int i = thread.start; i < thread.end; ++i) {
                float x_cart = r * std::cos(theta);
                int bin_idx = std::round(x_cart + thread.p_mid);
                thread.dst.at<double>(i, bin_idx) += thread.src.at<double>(x, y);
                theta -= thread.d_theta;
            }
        }
    }
}

void radon_normalize(cv::Mat& src, const int type, bool sc = true)
{
    double min, max;
    cv::minMaxLoc(src, &min, &max);
    if (sc)
        src = src / max;
    double scale = 1;
    bool offset = false;
    switch (type)
    {
        case CV_8U:
            scale = 255;
            break;
        case CV_8S:
            scale = 127;
            offset = true;
            break;
        case CV_16U:
            scale = pow(256, 2) - 1;
            break;
        case CV_16S:
            scale = pow(256, 2)/2 - 1;
            offset = true;
            break;
        case CV_32S:
            scale = pow(256, 4)/2 - 1;
            offset = true;
            break;
        case CV_USRTYPE1:
            std::cerr << "Unsupported type";
            break;
    }
    src *= scale;
    if (offset)
        src -= scale/ 2;
    src.convertTo(src, type);
}


cv::Mat sinogram(const cv::Mat& src, const int theta_bin, const int n_threads)
{
    const unsigned p_bin = std::round(std::sqrt(std::pow(src.rows, 2) + pow(src.cols, 2)));
    cv::Mat dst(theta_bin, p_bin, CV_64F, cv::Scalar(0));
    cv::Mat copy;
    src.copyTo(copy);
    copy.convertTo(copy, CV_64F);
    Map map;
    map.resize(src.cols);
    for (auto it = map.begin(); it != map.end(); ++it)
        it->resize(src.rows);
    const Coord origin = {std::floor(src.cols / 2.0), std::floor(src.rows / 2.0)};
    for (size_t x = 0; x < map.size(); ++x)
    {
        for (size_t y = 0; y < map[x].size(); ++y)
        {
            Coord cartesian = {x - origin.first, origin.second - y};
            float r = std::sqrt(std::pow(cartesian.first, 2) + std::pow(cartesian.second, 2));
            float theta = std::atan2(cartesian.second, cartesian.first);
            Coord polar = {r, theta};
            map[x][y] = polar;
        }
    }

    const float p_mid = p_bin / 2, d_theta = M_PI / theta_bin;
    std::vector<std::thread> threads(n_threads);
    std::vector<thread_data> data(n_threads);
    const int bin_per_thread = theta_bin / n_threads;
    for (int i = 0; i < n_threads; ++i)
    {
        const int start = i * bin_per_thread;
        int end = (i + 1) * bin_per_thread;
        if (i == n_threads - 1)
            end = theta_bin;
        data[i].dst = dst;
        data[i].src = copy;
        data[i].start = start;
        data[i].end = end;
        data[i].d_theta = d_theta;
        data[i].p_mid = p_mid;
        data[i].map = &map;
        threads[i] = std::thread(sinogram_p, std::ref(data[i]));
    }
    for (auto it = threads.begin(); it != threads.end(); ++it)
        it->join();
    radon_normalize(dst, src.type());
    return dst;
}

/*
auto radon(const cv::Mat& image, std::valarray<double> theta = {}, bool circle = true, bool preserveRange=false) -> cv::Mat
{
    if (image.dims != 2)
        throw std::invalid_argument("The input image must be 2-Dimensional");
    if (!theta.size()) {
        theta.resize(180);
        std::iota(std::begin(theta), std::end(theta), 0);
    }
    cv::Mat retVal;
    image.convertTo(retVal, CV_64F, 1.0 / 255, 0);

    if (circle) {
        auto shapeMin = std::min(retVal.size[0], retVal.size[1]);
        auto radius = shapeMin / 2;
        auto imageShape = cv::Mat(retVal, false);
//        auto coords = cv::
    } else {
        auto diagonal = cv::sqrt(2) * cv::max(image.size[0]os_a, sin_a = np.cos(angle), np.sin(angle)
        R = np.array([[cos_a, sin_a, -center * (cos_a + sin_a - 1)],
                      [-sin_a, cos_a, -center * (cos_a - sin_a - 1)],
                      [0, 0, 1]])
        rotated = warp(padded_image, R, clip=False)
        radon_image[:, i] = rotated.sum(0), image.size[1]);
        auto pad = []
    }




    std::cout << retVal << '\n';
    return retVal;
}
*/

#endif //CPP_RADON_H
