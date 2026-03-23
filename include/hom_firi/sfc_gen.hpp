#pragma once

// 引入我们的核心依赖组件
#include "navigation_tools/map/grid_map.hpp"
#include "navigation_tools/path_searcher/astar.hpp"
#include "hom_firi/hom_firi.hpp"

#include <chrono>
#include <deque>
#include <memory>
#include <vector>
#include <Eigen/Eigen>
#include <iostream>

namespace sfc_gen_opt_2d
{
    // =========================================================================
    // 1. 基于 A* 的前端路径生成 (替代原先的 OMPL RRT*)
    // =========================================================================
    inline double planPath(const Eigen::Vector2d &s,
                           const Eigen::Vector2d &g,
                           grid_map::GridMap *mapPtr,
                           const int &timeout_ms,
                           const double &safe_distance,
                           std::vector<Eigen::Vector2d> &p)
    {
        // 实例化 A* 规划器，传入地图与期望的安全膨胀距离
        path_planning::AStar planner(*mapPtr, safe_distance);
        
        // 设定动力学约束评估参数 (影响启发式时间与轨迹修剪)
        planner.setMaxVelocity(3.0);
        planner.setMaxAcceleration(2.0);

        // 调用带后处理的 A* 规划，包含去除冗余共线航点的优化
        auto traj = planner.planWithPostProcessing(s, g, timeout_ms);
        
        p = traj.optimized_path;

        if (p.empty()) {
            return INFINITY; // 规划失败，返回无穷大代价
        }

        // 返回平滑处理后的物理路径总长度
        return traj.total_length; 
    }

    // =========================================================================
    // 2. 基于 Hom-FIRI 的 2D 凸多边形走廊生成
    // =========================================================================
    inline void convexCover(const std::vector<Eigen::Vector2d> &path,
                            const std::vector<Eigen::Vector2d> &points,
                            const Eigen::Vector2d &lowCorner,
                            const Eigen::Vector2d &highCorner,
                            const double &progress,
                            const double &range,
                            std::vector<Eigen::MatrixX3d> &hpolys_new,
                            const double eps = 1.0e-6)
    {
        hpolys_new.clear();
        const int n = path.size();
        if (n < 2) return;

        // 2D 全局/局部边界框 (4 个面: +x, -x, +y, -y)
        Eigen::Matrix<double, 4, 3> bd = Eigen::Matrix<double, 4, 3>::Zero();
        bd(0, 0) = 1.0;
        bd(1, 0) = -1.0;
        bd(2, 1) = 1.0;
        bd(3, 1) = -1.0;

        Eigen::MatrixX3d hp_new, gap_new;
        Eigen::Vector2d a, b = path[0];
        std::vector<Eigen::Vector2d> valid_pc;
        valid_pc.reserve(points.size());

        double total_time_new = 0.0;

        for (int i = 1; i < n;)
        {
            a = b;
            if ((a - path[i]).norm() > progress) {
                b = (path[i] - a).normalized() * progress + a;
            } else {
                b = path[i];
                i++;
            }

            // 更新局部框范围
            bd(0, 2) = -std::min(std::max(a(0), b(0)) + range, highCorner(0));
            bd(1, 2) = +std::max(std::min(a(0), b(0)) - range, lowCorner(0));
            bd(2, 2) = -std::min(std::max(a(1), b(1)) + range, highCorner(1));
            bd(3, 2) = +std::max(std::min(a(1), b(1)) - range, lowCorner(1));

            // 过滤有效点云
            valid_pc.clear();
            for (const Eigen::Vector2d &p : points) {
                if ((bd.leftCols<2>() * p + bd.rightCols<1>()).maxCoeff() < 0.0) {
                    valid_pc.emplace_back(p);
                }
            }

            Eigen::Matrix<double, 2, Eigen::Dynamic> pc;
            if (!valid_pc.empty()) {
                pc = Eigen::Map<const Eigen::Matrix<double, 2, Eigen::Dynamic, Eigen::ColMajor>>(valid_pc[0].data(), 2, valid_pc.size());
            } else {
                pc.resize(2, 0); 
            }

            // 生成走廊
            auto t1 = std::chrono::high_resolution_clock::now();
            hom_firi::firi_opt<2>(bd, pc, a, b, hp_new);
            auto t2 = std::chrono::high_resolution_clock::now();
            total_time_new += std::chrono::duration<double, std::milli>(t2 - t1).count();

            // 缝隙修补 (Gap Bridging)
            if (hpolys_new.size() != 0) {
                const Eigen::Vector3d ah(a(0), a(1), 1.0);
                if (2 <= ((hp_new * ah).array() > -eps).cast<int>().sum() +
                             ((hpolys_new.back() * ah).array() > -eps).cast<int>().sum())
                {
                    auto t3 = std::chrono::high_resolution_clock::now();
                    hom_firi::firi_opt<2>(bd, pc, a, a, gap_new, 1);
                    auto t4 = std::chrono::high_resolution_clock::now();
                    total_time_new += std::chrono::duration<double, std::milli>(t4 - t3).count();
                    hpolys_new.emplace_back(gap_new);
                }
            }
            hpolys_new.emplace_back(hp_new);
        }
        // std::cout << "hom-firi 2D Generate Time : " << total_time_new << " ms" << std::endl;
    }

    // =========================================================================
    // 3. 多边形相交测试 (借助 hom_firi 中的 sdlp 线性规划器)
    // 检查 A1*x <= b1 和 A2*x <= b2 是否有交集
    // =========================================================================
    inline bool overlap(const Eigen::MatrixX3d& poly1, const Eigen::MatrixX3d& poly2, double margin)
    {
        int m1 = poly1.rows();
        int m2 = poly2.rows();
        
        // 构造 LP 问题: Alp * x <= blp
        Eigen::Matrix<double, Eigen::Dynamic, 2> Alp(m1 + m2, 2);
        Eigen::VectorXd blp(m1 + m2);
        
        Alp.topRows(m1) = poly1.leftCols<2>();
        Alp.bottomRows(m2) = poly2.leftCols<2>();
        
        // poly(k, 2) 是偏置项 d，使得 n^T x + d <= 0 ==> n^T x <= -d
        // 添加 margin 进行松弛判定
        blp.head(m1) = -poly1.rightCols<1>().array() + margin;
        blp.tail(m2) = -poly2.rightCols<1>().array() + margin;

        Eigen::Vector2d c = Eigen::Vector2d::Zero(); // 寻找任意可行解即可
        Eigen::Vector2d x;
        
        // sdlp 返回最优值，如果约束无解 (相离) 会返回 -INFINITY 或抛出
        double res = sdlp::linprog<2>(c, Alp, blp, x);
        
        return !std::isinf(res) && !std::isnan(res);
    }

    // =========================================================================
    // 4. 走廊去重优化 (Shortcut)
    // =========================================================================
    inline void shortCut(std::vector<Eigen::MatrixX3d> &hpolys)
    {
        std::vector<Eigen::MatrixX3d> htemp = hpolys;
        if (htemp.size() == 1) {
            Eigen::MatrixX3d headPoly = htemp.front();
            htemp.insert(htemp.begin(), headPoly);
        }
        hpolys.clear();

        int M = htemp.size();
        bool is_overlap;
        std::deque<int> idices;
        idices.push_front(M - 1);
        
        for (int i = M - 1; i >= 0; i--) {
            for (int j = 0; j < i; j++) {
                if (j < i - 1) {
                    is_overlap = overlap(htemp[i], htemp[j], 0.01);
                } else {
                    is_overlap = true; // 相邻走廊默认相交
                }
                
                if (is_overlap) {
                    idices.push_front(j);
                    i = j + 1;
                    break;
                }
            }
        }
        for (const auto &ele : idices) {
            hpolys.push_back(htemp[ele]);
        }
    }
}