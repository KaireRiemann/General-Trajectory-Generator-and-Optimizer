#include <iostream>
#include <vector>
#include <iomanip>
#include <chrono>
#include <Eigen/Eigen>

#include "gcopter/minco.hpp"       
#include "NUBSTrajectory.hpp" 
#include "NUBSOptimizer.hpp"   

using namespace std;
using namespace Eigen;
using namespace nubs;

// ============================================================================
// 1. 无约束时间映射逻辑 (参考 SplineTrajectory 的 QuadInvTimeMap)
// ============================================================================
inline double tauToT(double tau) {
    return tau > 0 ? ((0.5 * tau + 1.0) * tau + 1.0) 
                   : (1.0 / ((0.5 * tau - 1.0) * tau + 1.0));
}
inline double dTdtau(double tau) {
    if (tau > 0) return tau + 1.0;
    double den = (0.5 * tau - 1.0) * tau + 1.0;
    return (1.0 - tau) / (den * den);
}

// ============================================================================
// 主测试函数
// ============================================================================
int main() {
    cout << "======================================================\n";
    cout << "   MINCO vs NUBS Trajectory Generation & Optimization \n";
    cout << "======================================================\n\n";

    int M = 3;
    int s_order = 3; // Minimum Jerk
    
    // 时间与航点定义
    VectorXd ts(M);
    ts << 1.5, 2.0, 1.5; 
    
    Matrix3d inPs; 
    inPs.col(0) << 2.0,  3.0, 1.0;
    inPs.col(1) << 5.0, -1.0, 2.0;

    // NUBS 边界格式
    MatrixX3d headState = MatrixX3d::Zero(s_order, 3);
    headState.row(0) << 0.0,  0.0, 0.0; // P0
    headState.row(1) << 1.0,  0.0, 0.5; // V0
    headState.row(2) << 0.0,  0.0, 0.0; // A0

    MatrixX3d tailState = MatrixX3d::Zero(s_order, 3);
    tailState.row(0) << 8.0,  2.0, 0.0; // Pf
    tailState.row(1) << 0.0,  0.0, 0.0; // Vf
    tailState.row(2) << 0.0,  0.0, 0.0; // Af

    // MINCO 边界格式转置
    Matrix3d headPVA = headState.transpose();
    Matrix3d tailPVA = tailState.transpose();

    // ========================================================================
    // Part 1: 轨迹生成速度与精度对标
    // ========================================================================
    cout << "[ 1. 轨迹生成对标 (生成完整系数/控制点) ]\n";
    
    // --- MINCO ---
    minco::MINCO_S3NU minco_gen;
    auto t1 = std::chrono::high_resolution_clock::now();
    minco_gen.setConditions(headPVA, tailPVA, M);
    minco_gen.setParameters(inPs, ts);
    auto t2 = std::chrono::high_resolution_clock::now();
    
    // --- NUBS ---
    NUBSTrajectory<3, 7> nubs_traj(s_order);
    MatrixXd P_full;
    auto t3 = std::chrono::high_resolution_clock::now();
    nubs_traj.generate(inPs.transpose(), headState.transpose(), tailState.transpose(), ts, P_full);
    auto t4 = std::chrono::high_resolution_clock::now();

    cout << "MINCO Generate Time : " << std::chrono::duration_cast<std::chrono::microseconds>(t2-t1).count() << " us\n";
    cout << "NUBS  Generate Time : " << std::chrono::duration_cast<std::chrono::microseconds>(t4-t3).count() << " us\n";

    // 精度对标
    double max_pos_err = 0.0;
    double max_vel_err = 0.0;
    double max_acc_err = 0.0;
    Trajectory<5> minco_trajectory;
    minco_gen.getTrajectory(minco_trajectory);

    for (double t = 0.0; t <= ts.sum(); t += 0.1) {
        Vector3d p_minco = minco_trajectory.getPos(t);
        Vector3d p_nubs = nubs_traj.evaluate(t, 0);
        max_pos_err = max(max_pos_err, (p_minco - p_nubs).norm());

        Vector3d v_minco = minco_trajectory.getVel(t);
        Vector3d v_nubs = nubs_traj.evaluate(t,1);
        max_vel_err = max(max_vel_err,(v_minco - v_nubs).norm());

        Vector3d a_minco = minco_trajectory.getAcc(t);
        Vector3d a_nubs = nubs_traj.evaluate(t,2);
        max_acc_err = max(max_acc_err,(a_minco - a_nubs).norm());

    }
    cout << "-> 最大位置等价误差: " << scientific << max_pos_err << " m\n\n";
    cout << "-> 最大速度等价误差: " << scientific << max_vel_err << " m/s\n\n";
    cout << "-> 最大加速度等价误差: " << scientific << max_acc_err << " m/s^2\n\n";



    double energy_minco;
    auto t5 = std::chrono::high_resolution_clock::now();
    minco_gen.getEnergy(energy_minco);
    auto t6 = std::chrono::high_resolution_clock::now();
    cout<<"minco trajectory erengy : "<<energy_minco<<endl;
    cout<<"minco get trajectory energy time : "<< std::chrono::duration_cast<std::chrono::microseconds>(t6-t5).count() << " us"<<endl;

   
    auto t7 = std::chrono::high_resolution_clock::now();
    double energy_nubs = nubs_traj.getEnergy();
    auto t8 = std::chrono::high_resolution_clock::now();
    cout<<"nubs trajectory erengy : "<<energy_nubs<<endl;
    cout<<"nubs get trajectory energy time : "<< std::chrono::duration_cast<std::chrono::microseconds>(t8-t7).count() << " us"<<endl;

    double e_err = abs((energy_minco - energy_nubs));
    cout<<"energe error"<< setw(15) << scientific << setprecision(2)<<e_err<<endl;

    cout<<"gradient test : "<<endl;
    MatrixX3d minco_gdC;
    minco_gen.getEnergyPartialGradByCoeffs(minco_gdC);
    
    VectorXd minco_gdT_direct;
    minco_gen.getEnergyPartialGradByTimes(minco_gdT_direct);

    Matrix3Xd minco_gradP_inner; // MINCO 的空间梯度是 3 x (M-1)
    VectorXd minco_gradT;        // MINCO 的时间梯度是 M x 1
    auto t9 = std::chrono::high_resolution_clock::now();
    minco_gen.propogateGrad(minco_gdC, minco_gdT_direct, minco_gradP_inner, minco_gradT);
    auto t10 = std::chrono::high_resolution_clock::now();
    cout<<"minco propagate gradient time : "<< std::chrono::duration_cast<std::chrono::microseconds>(t10-t9).count() << " us"<<endl;

    double dummy_cost;
    MatrixXd nubs_gdC;
    nubs_traj.getEnergyPartialGradByCoeffs(dummy_cost, nubs_gdC);

    // 步骤2：直接时间梯度 gdT_direct
    VectorXd nubs_gdT_direct;
    nubs_traj.getEnergyPartialGradByTimes(ts, nubs_gdT_direct);

    // 步骤3：伴随传导
    MatrixXd nubs_gradP_inner; // NUBS 的空间梯度是 (M-1) x 3
    VectorXd nubs_gradT;       // NUBS 的时间梯度是 M x 1
    auto t11 = std::chrono::high_resolution_clock::now();
    nubs_traj.propagateGrad(nubs_gdC, nubs_gdT_direct, ts, nubs_gradP_inner, nubs_gradT);
    auto t12 = std::chrono::high_resolution_clock::now();
    cout<<"nubs propagate gradient time : "<< std::chrono::duration_cast<std::chrono::microseconds>(t12-t11).count() << " us"<<endl;


    // ========================================================================
    // 4. 对比与验证
    // ========================================================================
    cout << fixed << setprecision(9);
    
    // 2. 空间梯度对标 (P_inner)
    cout << fixed << setprecision(6);
    cout << "[ 2. Spatial Gradient (dJ / dP_inner) ]\n";
    cout << "--- MINCO ---\n" << minco_gradP_inner.transpose() << "\n\n";
    cout << "--- NUBS  ---\n" << nubs_gradP_inner << "\n\n";
    
    double gradP_err = (minco_gradP_inner.transpose() - nubs_gradP_inner).norm();
    cout << "-> Spatial Gradient Error Norm: " << scientific << gradP_err << "\n\n";

    // 3. 时间梯度对标 (T)
    cout << fixed << setprecision(6);
    cout << "[ 3. Temporal Gradient (dJ / dT) ]\n";
    cout << "--- MINCO ---\n" << minco_gradT.transpose() << "\n\n";
    cout << "--- NUBS  ---\n" << nubs_gradT.transpose() << "\n\n";
    
    double gradT_err = (minco_gradT - nubs_gradT).norm();
    cout << "-> Temporal Gradient Error Norm: " << scientific << gradT_err << "\n\n";

    // 结论输出
    cout << "======================================================\n";
    if (abs(energy_minco - energy_nubs) < 1e-8 && gradP_err < 1e-6 && gradT_err < 1e-5) {
        cout << " SUCCESS! NUBS framework mathematically matches MINCO!\n";
    } else {
        cout << " FAILED! Mismatches found.\n";
    }
    cout << "======================================================\n";


    return 0;
}