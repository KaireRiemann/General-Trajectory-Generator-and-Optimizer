#pragma once

#include <opencv2/opencv.hpp>
#include <Eigen/Eigen>
#include <vector>
#include <iostream>
#include <memory>

#include "navigation_tools/map/grid_map.hpp"
#include "NUBSTrajectory.hpp" 
namespace visualizer {

class Visualizer {
private:
    int img_width;
    int img_height;
    double map_size_x, map_size_y;
    double resolution;
    Eigen::Vector2d origin; // 地图左下角物理坐标

    // 物理坐标 (x, y) 映射到图像像素坐标 (u, v)
    cv::Point worldToPixel(const Eigen::Vector2d& pt) const {
        int u = static_cast<int>((pt.x() - origin.x()) / map_size_x * img_width);
        int v = static_cast<int>((1.0 - (pt.y() - origin.y()) / map_size_y) * img_height); // OpenCV y轴向下
        return cv::Point(u, v);
    }

    // 2D 技巧：将 H-rep (Ax+d<=0) 转换为 OpenCV 凸多边形顶点
    std::vector<cv::Point> hrepToVertices(const Eigen::MatrixXd& poly) const {
        std::vector<cv::Point2f> valid_pts;
        int n = poly.rows();
        
        // 1. 计算所有直线的两两交点
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                double a1 = poly(i, 0), b1 = poly(i, 1), c1 = poly(i, 2);
                double a2 = poly(j, 0), b2 = poly(j, 1), c2 = poly(j, 2);
                
                double det = a1 * b2 - a2 * b1;
                if (std::abs(det) > 1e-6) { // 直线不平行
                    double x = (-c1 * b2 - (-c2) * b1) / det;
                    double y = (a1 * (-c2) - a2 * (-c1)) / det;
                    
                    // 2. 验证该交点是否满足所有不等式约束
                    bool valid = true;
                    for (int k = 0; k < n; ++k) {
                        if (poly(k, 0) * x + poly(k, 1) * y + poly(k, 2) > 1e-4) {
                            valid = false; 
                            break;
                        }
                    }
                    if (valid) {
                        valid_pts.push_back(cv::Point2f(x, y));
                    }
                }
            }
        }
        
        // 3. 极角排序 (构建凸包) 供 OpenCV 渲染
        std::vector<cv::Point> hull_pixels;
        if (valid_pts.size() >= 3) {
            std::vector<cv::Point2f> hull_pts;
            cv::convexHull(valid_pts, hull_pts);
            for (const auto& pt : hull_pts) {
                hull_pixels.push_back(worldToPixel(Eigen::Vector2d(pt.x, pt.y)));
            }
        }
        return hull_pixels;
    }

public:
    Visualizer(double size_x, double size_y, double res, int width = 800) 
        : map_size_x(size_x), map_size_y(size_y), resolution(res), img_width(width) 
    {
        img_height = static_cast<int>(width * (size_y / size_x));
        origin = Eigen::Vector2d(-size_x / 2.0, -size_y / 2.0);
    }

    /**
     * @brief 渲染环境与轨迹
     * @param opt_traj 优化后的最终 NUBSTrajectory 对象
     */
    void render(const std::shared_ptr<grid_map::GridMap>& map,
                const std::vector<Eigen::Vector2d>& astar_path,
                const std::vector<Eigen::MatrixX3d>& sfcs,
                const nubs::NUBSTrajectory<2, 7>& opt_traj, // ★ 变动：直接接收生成的最优轨迹
                const Eigen::Vector2d& start_pt,
                const Eigen::Vector2d& goal_pt) 
    {
        // 1. 创建白色背景画布
        cv::Mat image(img_height, img_width, CV_8UC3, cv::Scalar(255, 255, 255));

        // 2. 绘制 GridMap 障碍物 (灰色填充)
        Eigen::Vector2i voxels = map->getVoxelNum();
        for (int x = 0; x < voxels.x(); ++x) {
            for (int y = 0; y < voxels.y(); ++y) {
                if (map->isOccupied(Eigen::Vector2i(x, y))) {
                    Eigen::Vector2d p_center, p_min, p_max;
                    map->indexToPos(Eigen::Vector2i(x, y), p_center);
                    p_min = p_center.array() - resolution / 2.0;
                    p_max = p_center.array() + resolution / 2.0;
                    
                    cv::Rect rect(worldToPixel(Eigen::Vector2d(p_min.x(), p_max.y())), 
                                  worldToPixel(Eigen::Vector2d(p_max.x(), p_min.y())));
                    cv::rectangle(image, rect, cv::Scalar(180, 180, 180), cv::FILLED);
                }
            }
        }

        // 3. 绘制安全走廊 SFCs (浅绿色半透明多边形)
        cv::Mat overlay;
        image.copyTo(overlay);
        for (const auto& poly : sfcs) {
            std::vector<cv::Point> pts = hrepToVertices(poly);
            if (!pts.empty()) {
                cv::fillConvexPoly(overlay, pts, cv::Scalar(200, 255, 200));
                cv::polylines(image, pts, true, cv::Scalar(50, 200, 50), 1, cv::LINE_AA);
            }
        }
        cv::addWeighted(overlay, 0.4, image, 0.6, 0, image); // 混合透明度

        // 4. 绘制 A* 初始路径 (红色细虚线)
        if (astar_path.size() >= 2) {
            for (size_t i = 0; i < astar_path.size() - 1; ++i) {
                cv::line(image, worldToPixel(astar_path[i]), worldToPixel(astar_path[i+1]), 
                         cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
                cv::circle(image, worldToPixel(astar_path[i]), 3, cv::Scalar(0, 0, 255), cv::FILLED);
            }
            cv::circle(image, worldToPixel(astar_path.back()), 3, cv::Scalar(0, 0, 255), cv::FILLED);
        }

        // 5. 绘制 NUBS 优化后的连续轨迹 (深蓝色粗线)
        double total_time = opt_traj.getTotalDuration();
        if (total_time > 0) {
            double dt_eval = 0.02; // 评估步长
            cv::Point prev_pt = worldToPixel(start_pt);
            
            for (double t = dt_eval; t <= total_time; t += dt_eval) {
                Eigen::Vector2d pos = opt_traj.evaluate(t, 0); // 0阶导数，即位置
                cv::Point curr_pt = worldToPixel(pos);
                cv::line(image, prev_pt, curr_pt, cv::Scalar(255, 0, 0), 2, cv::LINE_AA);
                prev_pt = curr_pt;
            }
        }

        // 6. 绘制起点和终点
        cv::circle(image, worldToPixel(start_pt), 6, cv::Scalar(0, 200, 0), cv::FILLED); // 起点: 绿色
        cv::circle(image, worldToPixel(goal_pt), 6, cv::Scalar(0, 0, 255), cv::FILLED);  // 终点: 红色

        // 显示并等待
        cv::imshow("FIRI-NUBS Trajectory Optimization", image);
        cv::waitKey(0);
    }
};

} // namespace visualizer