#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <execution>
#include "lib/fourier.h"
#include "lib/radon.h"
#include "lib/matrix.h"
#include <chrono>


struct Linspace
{
    Linspace(double start, double end, std::size_t max = 50): end{end}, step{(end - start) / max} {
        current = start - step;
    }

    double operator()()
    {
        return current += step;
    }

    double end, current, step;
};


int main(int argc, char** argv)
{
#if !RADON_DEBUG
    cv::Mat image = cv::imread("800px-SheppLogan_Phantom.svg.png", CV_LOAD_IMAGE_GRAYSCALE);
//    cv::Mat image = cv::imread("phantom.png", CV_LOAD_IMAGE_GRAYSCALE);
#else
    if (argc != 2) {
        std::cerr << "Usage: " << *argv << " <input_file>\n";
        return EXIT_FAILURE;
    }
    cv::Mat image = cv::imread(argv[1], 1);
#endif
    if (!image.data) {
        std::cerr << "No image data";
        return EXIT_FAILURE;
    }
    cv::resize(image, image, cv::Size(800, 800));
    std::vector<double> theta(image.size[0]);
    auto start = std::chrono::high_resolution_clock::now();
    std::generate(theta.begin(), theta.end(), Linspace(0, 180, image.size[0]));
    auto ret = Radon::transform(std::execution::par_unseq, image, theta);
//    auto ret = sinogram(image, 360, 4);
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "Duration: " << std::chrono::duration<double>(end - start).count() << " Seconds \n";
//    cv::namedWindow("Sinogram", cv::WINDOW_NORMAL);
    cv::namedWindow("Sinogram", cv::WINDOW_KEEPRATIO);
    cv::imshow("Sinogram", ret);
    cv::waitKey(0);
    return EXIT_SUCCESS;
}

