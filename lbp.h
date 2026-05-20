#pragma once
#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ─────────────────────────────────────────────────────────────
//  LBP 이미지 계산 (8-점 원형 LBP, 지정 radius)
//  border 픽셀은 0으로 설정
// ─────────────────────────────────────────────────────────────
cv::Mat computeLBP(const cv::Mat& src, int radius = 1) {
    const int rows = src.rows, cols = src.cols;
    const int P = 8;  // 샘플링 포인트 수
    cv::Mat lbp(rows, cols, CV_8UC1, cv::Scalar(0));

    for (int y = radius; y < rows - radius; y++) {
        for (int x = radius; x < cols - radius; x++) {
            uchar center = src.at<uchar>(y, x);
            uchar code = 0;
            for (int p = 0; p < P; p++) {
                double angle = 2.0 * M_PI * p / P;
                // 이웃 픽셀 좌표
                int nx = x + static_cast<int>(std::round(radius * std::cos(angle)));
                int ny = y - static_cast<int>(std::round(radius * std::sin(angle)));
                // 경계
                nx = std::max(0, std::min(cols - 1, nx));
                ny = std::max(0, std::min(rows - 1, ny));
                if (src.at<uchar>(ny, nx) >= center)
                    code |= static_cast<uchar>(1 << p);
            }
            lbp.at<uchar>(y, x) = code;
        }
    }
    return lbp;
}

// ─────────────────────────────────────────────────────────────
//  LBP 히스토그램 특징 계산
//  28×28 이미지를 14×14 블록 4개(2×2)로 분할하여 각 블록의
//  256-bin 히스토그램을 이어 붙임 → 256×4 = 1024 차원
// ─────────────────────────────────────────────────────────────
std::vector<double> computeLBPHistogram(const cv::Mat& lbpImg) {
    const int BLOCK = 14;
    const int BINS = 256;
    std::vector<double> features;
    features.reserve(BINS * 4);

    for (int br = 0; br < 2; br++) {
        for (int bc = 0; bc < 2; bc++) {
            cv::Rect roi(bc * BLOCK, br * BLOCK, BLOCK, BLOCK);
            cv::Mat block = lbpImg(roi);
            std::vector<int> hist(BINS, 0);
            for (int r = 0; r < block.rows; r++)
                for (int c = 0; c < block.cols; c++)
                    hist[block.at<uchar>(r, c)]++;
            for (int v : hist)
                features.push_back(static_cast<double>(v));
        }
    }
    return features;  // 1024-dim
}

// ─────────────────────────────────────────────────────────────
//  픽셀 특징 벡터 추출 (28×28 = 784 차원, row-major)
// ─────────────────────────────────────────────────────────────
std::vector<double> computePixelFeature(const cv::Mat& img) {
    const int dim = img.rows * img.cols;
    std::vector<double> feat(dim);
    for (int i = 0; i < dim; i++)
        feat[i] = static_cast<double>(img.at<uchar>(i / img.cols, i % img.cols));
    return feat;
}