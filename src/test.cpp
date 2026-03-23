#include "NUBSTrajectory.hpp"
#include <iostream>
#include <iomanip>
#include<chrono>

using namespace nubs;

int main() {
    std::cout << "=== NUBS Trajectory Basic Example ===" << std::endl;

    constexpr int Dim = 3;
    int s_order = 3; 
    int M = 4;      

    // 1. 设置时间分配 T
    Eigen::VectorXd T(M);
    T << 1.0, 1.2, 1.5, 1.1;

    // 2. 设置内部航点 P_inner (注意，行数为 M-1)
    Eigen::MatrixXd P_inner(M - 1, Dim);
    P_inner << 1.0, 2.0, 1.0,
               3.0, 1.0, 2.0,
               4.0, 3.0, 0.5;

    // 3. 设置边界条件 headState 和 tailState (维度: Dim x s_order)
    // 包含 [位置, 速度, 加速度]
    Eigen::MatrixXd headState = Eigen::MatrixXd::Zero(Dim, s_order);
    headState.col(0) << 0.0, 0.0, 0.0; // 起点位置
    headState.col(1) << 0.5, 0.0, 0.0; // 起点速度

    Eigen::MatrixXd tailState = Eigen::MatrixXd::Zero(Dim, s_order);
    tailState.col(0) << 5.0, 0.5, 1.5; // 终点位置
    tailState.col(1) << 0.0, 0.0, 0.0; // 终点速度

    NUBSTrajectory<Dim, 7> traj(s_order);
    Eigen::MatrixXd P_full;

    auto t1 = std::chrono::high_resolution_clock::now();
    traj.generate(P_inner, headState, tailState, T, P_full);
    auto t2 = std::chrono::high_resolution_clock::now();
    double t = std::chrono::duration_cast<std::chrono::microseconds>(t2-t1).count();
    std::cout<<"trajectory generate time : "<<t<<" us"<<std::endl;

    std::cout << "轨迹总时长: " << traj.getTotalDuration() << " s\n";
    std::cout << "生成的控制点数量: " << P_full.rows() << "\n\n";

    std::cout << std::fixed << std::setprecision(3);
    for (double t = 0.0; t <= traj.getTotalDuration(); t += 0.5) {
        Eigen::Vector3d pos = traj.evaluate(t, 0); // 0阶导数: 位置
        Eigen::Vector3d vel = traj.evaluate(t, 1); // 1阶导数: 速度
        std::cout << "t=" << t << " | Pos: " << pos.transpose() 
                  << " | Vel: " << vel.transpose() << std::endl;
    }

    return 0;
}