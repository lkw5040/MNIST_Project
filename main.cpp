/*
 * 과제5: MNIST Naive Bayes Classifier
 *
 * 실험 구성
 *   - Gaussian blur 크기: 1(없음), 3×3, 5×5  (sigma=3)
 *   - LBP radius: 1, 3, 5
 *   - 각 (blur, radius) 조합에 대해
 *       crop=0: 테스트 이미지 그대로 사용
 *       crop=1: left-top을 [0,4] 범위로 임의 이동 후 28×28로 resize
 *   - 특징 3종: 픽셀(784-dim), LBP 픽셀(784-dim), LBP 히스토그램(1024-dim)
 *
 * 출력 형식:
 *   Gaussian: G, radius: R, crop: C,
 *     pixel_ok, pixel_%, lbp_ok, lbp_%, hist_ok, hist_%
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdexcept>

#include "mnist_reader.h"
#include "lbp.h"
#include <filesystem>


 // ═══════════════════════════════════════════════
 //  Gaussian Naive Bayes 모델
 //  - 학습: 클래스별 각 특징 차원의 mean, std 계산
 //  - 예측: log-likelihood 합산 (수치 안정성을 위해 log 사용)
 //  - smoothing: std에 작은 상수 더해 0 방지 (요구사항 8)
 // ═══════════════════════════════════════════════
class GaussianNB {
public:
    int numClasses;
    int dim;
    double smoothing;

    // params[class][feature] = {mean, std_dev}
    std::vector<std::vector<std::pair<double, double>>> params;
    std::vector<int> counts;

    // 학습 중 누적용
    std::vector<std::vector<double>> sumX;
    std::vector<std::vector<double>> sumX2;

    GaussianNB(int numClasses, int dim, double smoothing = 1e-2)
        : numClasses(numClasses), dim(dim), smoothing(smoothing),
        // initialize params' std to smoothing to avoid zero sigma
        params(numClasses, std::vector<std::pair<double, double>>(dim, { 0.0, smoothing })),
        counts(numClasses, 0),
        sumX(numClasses, std::vector<double>(dim, 0.0)),
        sumX2(numClasses, std::vector<double>(dim, 0.0))
    {
    }

    // 학습 샘플 추가
    void addSample(int label, const std::vector<double>& feat) {
        counts[label]++;
        for (int j = 0; j < dim; j++) {
            sumX[label][j] += feat[j];
            sumX2[label][j] += feat[j] * feat[j];
        }
    }

    // 누적 통계
    void finalize() {
        for (int c = 0; c < numClasses; c++) {
            if (counts[c] == 0) continue;
            for (int j = 0; j < dim; j++) {
                double mean = sumX[c][j] / counts[c];
                double var = sumX2[c][j] / counts[c] - mean * mean;
                if (var < 0.0) var = 0.0;  
                double std = std::sqrt(var) + smoothing; 
                params[c][j] = { mean, std };
            }
        }
    }

    int predict(const std::vector<double>& feat) const {
        int    bestClass = 0;
        double bestScore = -std::numeric_limits<double>::infinity();

        for (int c = 0; c < numClasses; c++) {
            if (counts[c] == 0) continue;
            double score = 0.0;
            for (int j = 0; j < dim; j++) {
                double diff = feat[j] - params[c][j].first;
                double s = params[c][j].second;
                score += -std::log(s) - 0.5 * diff * diff / (s * s);
            }
            if (score > bestScore) {
                bestScore = score;
                bestClass = c;
            }
        }
        return bestClass;
    }
};

// ═══════════════════════════════════════════════
//  테스트 이미지 전처리 (crop 적용 후 28×28 resize)
// ═══════════════════════════════════════════════
static cv::Mat preprocessTest(const cv::Mat& src, bool doCrop) {
    cv::Mat result;
    if (!doCrop) {
        result = src.clone();
    }
    else {
        int x1 = rand() % 5, y1 = rand() % 5;
        int x2 = src.cols - 1 - rand() % 5;
        int y2 = src.rows - 1 - rand() % 5;
        if (x2 <= x1) x2 = x1 + 1;
        if (y2 <= y1) y2 = y1 + 1;
        cv::Rect roi(cv::Point(x1, y1), cv::Point(x2, y2));
        result = cv::Mat(src, roi).clone();
    }
    cv::resize(result, result, cv::Size(28, 28));
    return result;
}

// ═══════════════════════════════════════════════
//  메인
// ═══════════════════════════════════════════════
int main() {

        std::cout << std::filesystem::current_path() << std::endl;
    srand(42);  // 재현성을 위해 시드 고정

    // ── 데이터 로드 ─────────────────────────────
    std::vector<cv::Mat> images, t_images;
    std::vector<int>     labels, t_labels;
    try {
        images = ReadMnistImage("x64/Debug/train-images.idx3-ubyte");
        labels = ReadMnistLabel("x64/Debug/train-labels.idx1-ubyte");

        t_images = ReadMnistImage("x64/Debug/t10k-images.idx3-ubyte");
        t_labels = ReadMnistLabel("x64/Debug/t10k-labels.idx1-ubyte");
    }
    catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << std::endl;
        std::cerr << "MNIST 파일을 실행 파일과 같은 디렉토리에 두세요." << std::endl;
        return 1;
    }

    const int trainN = static_cast<int>(images.size());
    const int testN = static_cast<int>(t_images.size());
    printf("Train: %d, Test: %d\n\n", trainN, testN);

    const int NUM_CLASSES = 10;
    const int PIXEL_DIM = 28 * 28;        // 784
    const int LBP_DIM = 28 * 28;        // 784
    const int HIST_DIM = 256 * 4;        // 1024
    const double SMOOTH = 1e-2;           // 표준편차 평활화 값 (요구사항 8-1)

    // ── 실험 : Gaussian blur 크기별 × LBP radius 별─
    for (int g = 1; g <= 5; g += 2) {          // g = 1, 3, 5
        for (int d = 1; d <= 5; d += 2) {      // d = radius 1, 3, 5

            // ── 모델 초기화 ──────────────────────
            GaussianNB pixelModel(NUM_CLASSES, PIXEL_DIM, SMOOTH);
            GaussianNB lbpModel(NUM_CLASSES, LBP_DIM, SMOOTH);
            GaussianNB histModel(NUM_CLASSES, HIST_DIM, SMOOTH);

            // ── 학습 ─────────────────────────────
            for (int i = 0; i < trainN; i++) {
                // GaussianBlur
                cv::Mat filtered;
                cv::GaussianBlur(images[i], filtered, cv::Size(g, g), 3);

                int label = labels[i];

                // 픽셀 특징
                pixelModel.addSample(label, computePixelFeature(filtered));

                // LBP 특징
                cv::Mat lbpImg = computeLBP(filtered, d);
                lbpModel.addSample(label, computePixelFeature(lbpImg));

                // LBP 히스토그램 특징
                histModel.addSample(label, computeLBPHistogram(lbpImg));
            }

            pixelModel.finalize();
            lbpModel.finalize();
            histModel.finalize();

            // ── 테스트: crop=0 (원본) / crop=1 (임의 잘라내기) ──
            for (int crop = 0; crop < 2; crop++) {
                int okPix = 0, okLbp = 0, okHist = 0;

                for (int i = 0; i < testN; i++) {
                    // 전처리
                    cv::Mat resized = preprocessTest(t_images[i], crop == 1);

                    cv::Mat filtered;
                    cv::GaussianBlur(resized, filtered, cv::Size(g, g), 3);

                    // 픽셀 예측
                    if (pixelModel.predict(computePixelFeature(filtered)) == t_labels[i])
                        okPix++;

                    // LBP 예측
                    cv::Mat lbpImg = computeLBP(filtered, d);
                    if (lbpModel.predict(computePixelFeature(lbpImg)) == t_labels[i])
                        okLbp++;

                    // LBP 히스토그램 예측
                    if (histModel.predict(computeLBPHistogram(lbpImg)) == t_labels[i])
                        okHist++;
                }

                // ── 결과 출력 (요구사항 결과 예 형식) ──
                const char* suffix = (crop == 0) ? " (pixel, LBP, LBP histogram)" : "";
                printf("Gaussian: %d, radius: %d, crop: %d, "
                    "%d, %f, %d, %f, %d, %f%s\n",
                    g, d, crop,
                    okPix, 100.0 * okPix / testN,
                    okLbp, 100.0 * okLbp / testN,
                    okHist, 100.0 * okHist / testN,
                    suffix);
            }
        }
    }

    return 0;
}