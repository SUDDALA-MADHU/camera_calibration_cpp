#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <numeric>
#include <cmath>
#include <iomanip>

int CHECKERBOARD[2] = {10, 7};
float square_size = 25.0f;
cv::Size imageSize(1280, 720);

double computeLaplacianVariance(const cv::Mat &image) {
    cv::Mat lap;
    cv::Laplacian(image, lap, CV_64F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(lap, mean, stddev);
    return stddev[0] * stddev[0];
}

std::vector<double> computeReprojectionErrors(
    const std::vector<std::vector<cv::Point3f>> &objpoints,
    const std::vector<std::vector<cv::Point2f>> &imgpoints,
    const std::vector<cv::Mat> &rvecs,
    const std::vector<cv::Mat> &tvecs,
    const cv::Mat &cameraMatrix,
    const cv::Mat &distCoeffs,
    const std::vector<cv::String> &images)
{
    std::vector<double> errors;
    double total_error = 0;
    double total_points = 0;

    for (size_t i = 0; i < objpoints.size(); ++i) {
        std::vector<cv::Point2f> projected;
        cv::projectPoints(objpoints[i], rvecs[i], tvecs[i], cameraMatrix, distCoeffs, projected);
        double error = cv::norm(imgpoints[i], projected, cv::NORM_L2);
        double per_image_error = std::sqrt(error * error / objpoints[i].size());
        std::cout << "    Image " << i + 1 << ": " << images[i] << " | Reprojection error: " << per_image_error << std::endl;
        errors.push_back(per_image_error);
        total_error += error * error;
        total_points += objpoints[i].size();
    }

    double mean_error = std::sqrt(total_error / total_points);
    std::cout << ">> Mean reprojection error: " << mean_error << "\n" << std::endl;
    return errors;
}

void printMatrix(const cv::Mat &matrix, const std::string &label) {
    std::cout << label << ":\n";
    for (int i = 0; i < matrix.rows; ++i) {
        std::cout << "    ";
        for (int j = 0; j < matrix.cols; ++j) {
            std::cout << std::fixed << std::setprecision(4) << matrix.at<double>(i, j) << "  ";
        }
        std::cout << "\n";
    }
    std::cout << std::endl;
}

int main() {
    std::string path = "/home/Madhu/Desktop/new_calib_v2/camer_calibration_images/*";
    std::vector<cv::String> all_images;
    cv::glob(path, all_images);
    std::cout << "Total images found: " << all_images.size() << std::endl;

    std::vector<cv::Point3f> objp;
    for (int i = 0; i < CHECKERBOARD[1]; ++i)
        for (int j = 0; j < CHECKERBOARD[0]; ++j)
            objp.push_back(cv::Point3f(j * square_size, i * square_size, 0));

    std::vector<std::vector<cv::Point3f>> objpoints_all;
    std::vector<std::vector<cv::Point2f>> imgpoints_all;
    std::vector<cv::String> valid_images_all;
    std::vector<double> blur_values;

    std::cout << "\n>>> Detecting checkerboards in images...\n";
    for (const auto &image_path : all_images) {
        cv::Mat img = cv::imread(image_path);
        if (img.empty() || img.size() != imageSize) {
            std::cout << "    Skipping invalid image: " << image_path << std::endl;
            continue;
        }

        cv::Mat gray;
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
        std::vector<cv::Point2f> corners;
        bool found = cv::findChessboardCorners(gray, cv::Size(CHECKERBOARD[0], CHECKERBOARD[1]), corners,
                                               cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_FAST_CHECK | cv::CALIB_CB_NORMALIZE_IMAGE);

        if (found) {
            cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.001));
            objpoints_all.push_back(objp);
            imgpoints_all.push_back(corners);
            valid_images_all.push_back(image_path);
            blur_values.push_back(computeLaplacianVariance(gray));
        } else {
            std::cout << "    Chessboard not found in: " << image_path << std::endl;
        }
    }

    std::cout << "\n>>> Total valid images with corners detected: " << valid_images_all.size() << std::endl;

    // Round 1
    std::cout << "\n==================== ROUND 1 ====================\n";
    cv::Mat cameraMatrix1, distCoeffs1;
    std::vector<cv::Mat> rvecs1, tvecs1;
    cv::calibrateCamera(objpoints_all, imgpoints_all, imageSize, cameraMatrix1, distCoeffs1, rvecs1, tvecs1);
    printMatrix(cameraMatrix1, "Camera Matrix (Round 1)");
    auto errors1 = computeReprojectionErrors(objpoints_all, imgpoints_all, rvecs1, tvecs1, cameraMatrix1, distCoeffs1, valid_images_all);

    // Round 2 - Remove blurry
    std::cout << "\n==================== ROUND 2 ====================\n";
    double mean_blur = std::accumulate(blur_values.begin(), blur_values.end(), 0.0) / blur_values.size();
    double std_blur = std::sqrt(std::accumulate(blur_values.begin(), blur_values.end(), 0.0,
                            [mean_blur](double sum, double val) { return sum + (val - mean_blur) * (val - mean_blur); }) / blur_values.size());
    double blur_thresh = mean_blur - std_blur;
    double blur_max = *std::max_element(blur_values.begin(), blur_values.end());
    double blur_min = *std::min_element(blur_values.begin(), blur_values.end());

    std::cout << ">> Blur Thresholds:\n";
    std::cout << "    Min: " << blur_min << ", Max: " << blur_max << ", Mean: " << mean_blur << ", StdDev: " << std_blur << std::endl;
    std::cout << "    Filtering images with Laplacian variance < " << blur_thresh << "\n";

    std::vector<std::vector<cv::Point3f>> objpoints_no_blur;
    std::vector<std::vector<cv::Point2f>> imgpoints_no_blur;
    std::vector<cv::String> images_no_blur;

    for (size_t i = 0; i < blur_values.size(); ++i) {
        if (blur_values[i] >= blur_thresh) {
            objpoints_no_blur.push_back(objpoints_all[i]);
            imgpoints_no_blur.push_back(imgpoints_all[i]);
            images_no_blur.push_back(valid_images_all[i]);
        } else {
            std::cout << "    Removed blurry image: " << valid_images_all[i] << " (blur: " << blur_values[i] << ")\n";
        }
    }

    std::cout << ">> Images remaining after blur filter: " << images_no_blur.size() << "\n";

    cv::Mat cameraMatrix2, distCoeffs2;
    std::vector<cv::Mat> rvecs2, tvecs2;
    cv::calibrateCamera(objpoints_no_blur, imgpoints_no_blur, imageSize, cameraMatrix2, distCoeffs2, rvecs2, tvecs2);
    printMatrix(cameraMatrix2, "Camera Matrix (Round 2)");
    auto errors2 = computeReprojectionErrors(objpoints_no_blur, imgpoints_no_blur, rvecs2, tvecs2, cameraMatrix2, distCoeffs2, images_no_blur);

    // Round 3 - Remove high reprojection error images
    std::cout << "\n==================== ROUND 3 ====================\n";
    std::vector<std::vector<cv::Point3f>> objpoints_final;
    std::vector<std::vector<cv::Point2f>> imgpoints_final;
    std::vector<cv::String> images_final;

    for (size_t i = 0; i < errors2.size(); ++i) {
        if (errors2[i] <= 2.0) {
            objpoints_final.push_back(objpoints_no_blur[i]);
            imgpoints_final.push_back(imgpoints_no_blur[i]);
            images_final.push_back(images_no_blur[i]);
        } else {
            std::cout << "    Removed due to high reprojection error (>2): " << images_no_blur[i] << " (error: " << errors2[i] << ")\n";
        }
    }

    std::cout << ">> Images remaining after reprojection filter: " << images_final.size() << "\n";

    cv::Mat cameraMatrix3, distCoeffs3;
    std::vector<cv::Mat> rvecs3, tvecs3;
    cv::calibrateCamera(objpoints_final, imgpoints_final, imageSize, cameraMatrix3, distCoeffs3, rvecs3, tvecs3);
    printMatrix(cameraMatrix3, "Camera Matrix (Final)");
    auto errors3 = computeReprojectionErrors(objpoints_final, imgpoints_final, rvecs3, tvecs3, cameraMatrix3, distCoeffs3, images_final);

    std::cout << "\n==================== FINAL SUMMARY ====================\n";
    std::cout << "    Total images found: " << all_images.size() << "\n";
    std::cout << "    Images with valid corners: " << valid_images_all.size() << "\n";
    std::cout << "    After blur filtering: " << images_no_blur.size() << "\n";
    std::cout << "    After reprojection error filtering: " << images_final.size() << "\n";

    return 0;
}

