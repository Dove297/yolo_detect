#include <opencv2/opencv.hpp>
#include <iostream>
#include <memory>
#include "deploy/model.hpp"
#include "deploy/option.hpp"
#include "deploy/result.hpp"
#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>
#include <curl/curl.h>
#include <chrono>
#include <yaml-cpp/yaml.h>
#include <optional>

#define FRAME_WIDTH 640
#define FRAME_HEIGHT 416
#define FPS 15
#define INFER_INTERVAL 1   // 每 几 帧推理 1 帧
//这东西需要加到参数，外面的gstreamer也要改
//fps也要参数化


// 从文件中生成标签
std::vector<std::string> generate_labels(const std::string& label_file) 
{
    std::ifstream file(label_file);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open labels file: " + label_file);
    }

    std::vector<std::string> labels;
    std::string label;
    while (std::getline(file, label)) {
        labels.emplace_back(label);
    }
    return labels;
}


// 在图像上可视化推理结果
void visualize(cv::Mat& image, const deploy::DetectRes& result, const std::vector<std::string>& labels) 
{
    for (size_t i = 0; i < result.num; ++i) 
    {
        const auto& box        = result.boxes[i];
        int         cls        = result.classes[i];
        float       score      = result.scores[i];
        const auto& label      = labels[cls];
        std::string label_text = label + " " + cv::format("%.3f", score);

        if(score < 0.6)
        {
            continue;
        }
        // 计算目标的中心点 (u, v)
        int u = (box.left + box.right) / 2;
        int v = (box.top + box.bottom) / 2;

        // 绘制矩形和标签
        int      base_line;
        cv::Size label_size = cv::getTextSize(label_text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &base_line);
        cv::rectangle(image, cv::Point(box.left, box.top), cv::Point(box.right, box.bottom), cv::Scalar(251, 81, 163), 2, cv::LINE_AA);
        cv::rectangle(image, cv::Point(box.left, box.top - label_size.height), cv::Point(box.left + label_size.width, box.top), cv::Scalar(125, 40, 81), -1);
        cv::putText(image, label_text, cv::Point(box.left, box.top), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(253, 168, 208), 1);
    
    }
}

// 捕获摄像头图像并进行推理
void process_camera_input(deploy::DetectModel& model, const std::vector<std::string>& labels, bool show_image, const std::string& video_source, bool show_video, const std::string& video_sink) {
    cv::VideoWriter writer;
    if (show_video) {
        int frame_width = FRAME_WIDTH;
        int frame_height = FRAME_HEIGHT;
        int fps = FPS;

        std::cout << "video_sink:" << video_sink << std::endl;
        writer.open(video_sink, cv::CAP_GSTREAMER, 0, fps, cv::Size(frame_width, frame_height), true);
        if (!writer.isOpened()) {
            throw std::runtime_error("Failed to open GStreamer writer pipeline: " + video_sink);
            return;
        }
    }
    
    // 打开摄像头
    std::cout << "video_source:" << video_source << std::endl;
    cv::VideoCapture cap(video_source, cv::CAP_GSTREAMER);
    if (!cap.isOpened()) {
        throw std::runtime_error("PHY: Failed to open GStreamer pipeline: " + video_source);
        return;
    }


    // 设置视频流的分辨率
    cap.set(cv::CAP_PROP_FRAME_WIDTH, FRAME_WIDTH);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT);
    //cap.set(cv::CAP_PROP_FPS, 30);


    // FPS / 每秒图像数量统计
    using clock = std::chrono::steady_clock;
    auto last_time = clock::now();

    int input_frame_index = 0; // 总输入帧编号，不清零
    int infer_count = 0;       // 每秒推理帧数，会清零
    int input_count = 0;       // 每秒读取帧数，会清零

    cv::Mat frame;
    

    while (true) {
        cap >> frame;
        // std::cout << "1 pic" << std::endl;
        if (frame.empty()) {
            std::cerr << "Failed to capture image." << std::endl;
            break;
        }

        input_frame_index++;
        input_count++;

        // 每两帧只取一帧做推理
        if (input_frame_index % INFER_INTERVAL != 0)
        {
            continue;
        }

        // 将图像转换为 deploy::Image 格式
        deploy::Image img(frame.data, frame.cols, frame.rows);
        // 进行推理
        auto result = model.predict(img);
        
        //可视化推理结果
        visualize(frame, result, labels);

        //显示结果
        if (show_image) {
            cv::imshow("Detection", frame);
            if (cv::waitKey(1) == 'q') break;
        }
        if (show_video) {
            writer.write(frame);
        }

        // 统计成功处理的图像数量
        infer_count++;

        auto now = clock::now();
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_time).count();

        if (elapsed_ms >= 1000)
        {
            double input_fps = input_count * 1000.0 / elapsed_ms;
            double infer_fps = infer_count * 1000.0 / elapsed_ms;

            std::cout << "[FPS] input fps: "
                      << input_fps
                      << " , infer fps: "
                      << infer_fps
                      << " , input count: "
                      << input_count
                      << " , infer count: "
                      << infer_count
                      << std::endl;

            input_count = 0;
            infer_count = 0;
            last_time = now;
        }

        // 按下 'q' 键退出
        if (cv::waitKey(1) == 'q')
        {
            break;
        }
    }

    // 释放摄像头资源
    cap.release();
    //cv::destroyAllWindows();
}

int main(int argc, char **argv)
{
    // setenv("GST_DEBUG", "3", 1);  // 输出详细日志

    try {
        // 读取配置
        YAML::Node config = YAML::LoadFile("../config/config.yaml");
        bool show_image = config["show_image"].as<bool>();
        std::string video_source = config["video_source"].as<std::string>();

        bool show_video = config["show_video"].as<bool>();
        std::string video_sink = config["video_sink"].as<std::string>();

        // 提供的模型路径
        std::string engine_path = "../input/yolo11n.engine";
        std::string label_path = "../input/labels.txt";
        
        // 加载标签
        std::vector<std::string> labels = generate_labels(label_path);

        // 创建模型
        deploy::InferOption option;
        option.enableSwapRB();
        auto model = std::make_unique<deploy::DetectModel>(engine_path, option);

        // 处理摄像头输入
        process_camera_input(*model, labels, show_image, video_source, show_video, video_sink);

        std::cout << "Inference completed." << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return 0;
}
