#pragma once
#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <string>

// MNIST 파일은 big-endian이므로 바이트 순서 변환 필요
static int reverseInt(int i) {
    unsigned char c1 = i & 255;
    unsigned char c2 = (i >> 8) & 255;
    unsigned char c3 = (i >> 16) & 255;
    unsigned char c4 = (i >> 24) & 255;
    return ((int)c1 << 24) | ((int)c2 << 16) | ((int)c3 << 8) | (int)c4;
}

// MNIST 이미지 파일 읽기 → cv::Mat 벡터 반환 (CV_8UC1, 28x28)
std::vector<cv::Mat> ReadMnistImage(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open())
        throw std::runtime_error("Cannot open image file: " + filename);

    int magic = 0, n = 0, rows = 0, cols = 0;
    file.read(reinterpret_cast<char*>(&magic), 4); magic = reverseInt(magic);
    file.read(reinterpret_cast<char*>(&n), 4); n = reverseInt(n);
    file.read(reinterpret_cast<char*>(&rows), 4); rows = reverseInt(rows);
    file.read(reinterpret_cast<char*>(&cols), 4); cols = reverseInt(cols);

    if (magic != 2051)
        throw std::runtime_error("Invalid MNIST image file magic: " + filename);

    std::vector<cv::Mat> images(n);
    for (int i = 0; i < n; i++) {
        images[i] = cv::Mat(rows, cols, CV_8UC1);
        file.read(reinterpret_cast<char*>(images[i].data), rows * cols);
    }
    return images;
}

// MNIST 레이블 파일 읽기 → int 벡터 반환
std::vector<int> ReadMnistLabel(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open())
        throw std::runtime_error("Cannot open label file: " + filename);

    int magic = 0, n = 0;
    file.read(reinterpret_cast<char*>(&magic), 4); magic = reverseInt(magic);
    file.read(reinterpret_cast<char*>(&n), 4); n = reverseInt(n);

    if (magic != 2049)
        throw std::runtime_error("Invalid MNIST label file magic: " + filename);

    std::vector<int> labels(n);
    for (int i = 0; i < n; i++) {
        unsigned char label = 0;
        file.read(reinterpret_cast<char*>(&label), 1);
        labels[i] = static_cast<int>(label);
    }
    return labels;
}