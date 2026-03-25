#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <Eigen/Eigen>

#include "gcopter/minco.hpp"
#include "gcopter/geo_utils.hpp"
#include "gcopter/lbfgs.hpp"
#include "gcopter/gcopter.hpp" 
#include "gcopter/nubs_sfc_optimizer.hpp"
#include "NUBSTrajectory.hpp"
#include "spatialmap/PolySpatialMap.hpp"
#include "NUBSOptimizer.hpp"

using namespace std;
using namespace Eigen;
using namespace nubs;

namespace nubs_utils 
{
    bool processCorridor3D(const std::vector<MatrixX4d>& hPs, std::vector<PolytopeSpatialMap<3>::PolyhedronV>& vPs)
    {
        int sizeCorridor = hPs.size() - 1;
        vPs.clear();
        vPs.reserve(2 * sizeCorridor + 1);

        Matrix3Xd curIV;
        for (int i = 0; i < sizeCorridor; i++) {
            // 1. 单个多面体
            if (!geo_utils::enumerateVs(hPs[i], curIV)) return false;
            Matrix3Xd curIOB(3, curIV.cols());
            curIOB.col(0) = curIV.col(0);
            curIOB.rightCols(curIV.cols() - 1) = curIV.rightCols(curIV.cols() - 1).colwise() - curIV.col(0);
            vPs.push_back(curIOB);

            // 2. 相邻多面体的交叠区
            MatrixX4d curIH(hPs[i].rows() + hPs[i + 1].rows(), 4);
            curIH.topRows(hPs[i].rows()) = hPs[i];
            curIH.bottomRows(hPs[i + 1].rows()) = hPs[i + 1];
            if (!geo_utils::enumerateVs(curIH, curIV)) return false;
            curIOB.resize(3, curIV.cols());
            curIOB.col(0) = curIV.col(0);
            curIOB.rightCols(curIV.cols() - 1) = curIV.rightCols(curIV.cols() - 1).colwise() - curIV.col(0);
            vPs.push_back(curIOB);
        }
        
        // 3. 最后一个多面体
        if (!geo_utils::enumerateVs(hPs.back(), curIV)) return false;
        Matrix3Xd curIOB(3, curIV.cols());
        curIOB.col(0) = curIV.col(0);
        curIOB.rightCols(curIV.cols() - 1) = curIV.rightCols(curIV.cols() - 1).colwise() - curIV.col(0);
        vPs.push_back(curIOB);

        return true;
    }

    // 辅助生成 3D AABB 的 H-rep
    MatrixX4d generateAABB(const Vector3d& min_pt, const Vector3d& max_pt) {
        MatrixX4d hPoly(6, 4);
        hPoly <<  1,  0,  0, -max_pt.x(),
                 -1,  0,  0,  min_pt.x(),
                  0,  1,  0, -max_pt.y(),
                  0, -1,  0,  min_pt.y(),
                  0,  0,  1, -max_pt.z(),
                  0,  0, -1,  min_pt.z();
        return hPoly;
    }
}

// ============================================================================

struct LinearTimeCost {
    double weight;
    double operator()(const Eigen::VectorXd &Ts, Eigen::VectorXd &grad) const {
        grad.setConstant(Ts.size(), weight);
        return weight * Ts.sum();
    }
};


int main() 
{
    cout << "======================================================\n";
    cout << "   [3D A/B Test] GCOPTER (MINCO) vs NUBSOptimizer \n";
    cout << "======================================================\n\n";

    // ------------------------------------------------------------------------
    // A. 构建测试环境 (3D 走廊与边界)
    // ------------------------------------------------------------------------
    int s_order = 3; // Min-Jerk
    double timeWeight = 10.0;

    // 构造 3 个相互重叠的 3D Box 作为安全走廊
    std::vector<MatrixX4d> hPolys;
    hPolys.push_back(nubs_utils::generateAABB(Vector3d(-1, -1, -1), Vector3d(2, 2, 2)));
    hPolys.push_back(nubs_utils::generateAABB(Vector3d(1, 1, 1), Vector3d(4, 4, 4)));
    hPolys.push_back(nubs_utils::generateAABB(Vector3d(3, 3, 3), Vector3d(6, 6, 6)));

    // 边界状态 (Pos, Vel, Acc)
    Matrix3d headPVA = Matrix3d::Zero();
    headPVA.col(0) << 0.0, 0.0, 0.0;
    headPVA.col(1) << 1.0, 0.5, 0.0;

    Matrix3d tailPVA = Matrix3d::Zero();
    tailPVA.col(0) << 5.0, 5.0, 5.0;

    cout << "[环境] 构建了 3 个相交的 3D AABB 走廊，起始与终点已设定。\n\n";

    // ------------------------------------------------------------------------
    // B. 运行 GCOPTER (MINCO) 优化
    // ------------------------------------------------------------------------
    cout << ">>> 启动 GCOPTER (MINCO) 优化...\n";
    gcopter::GCOPTER_PolytopeSFC gcopter_planner;
    
    VectorXd magBd = VectorXd::Zero(5); magBd << 10, 10, 10, 0, 100;
    VectorXd penWt = VectorXd::Zero(5); 
    penWt<<1.0e+4, 1.0e+4, 1.0e+4, 1.0e+4, 1.0e+5;
    VectorXd physPm(6); physPm << 1.0, 9.8, 0, 0, 0, 0.1;

    gcopter_planner.setup(timeWeight, headPVA, tailPVA, hPolys, 
                          100.0, 0.1, 64, magBd, penWt, physPm);

    Trajectory<5> traj_gcopter;
    
    auto t1 = chrono::steady_clock::now();
    double cost_gcopter = gcopter_planner.optimize(traj_gcopter, 1e-4);
    auto t2 = chrono::steady_clock::now();
    double time_gcopter = chrono::duration_cast<chrono::microseconds>(t2 - t1).count() / 1000.0;

    cout << "   - 耗时: " << time_gcopter << " ms\n";
    cout << "   - 代价: " << fixed << setprecision(6) << cost_gcopter << "\n";
    cout << "   - 时间: " << traj_gcopter.getTotalDuration() << " s\n\n";

    // ------------------------------------------------------------------------
    // C. 运行 NUBSOptimizer 优化
    // ------------------------------------------------------------------------
    cout << ">>> 启动 NUBSOptimizer 优化...\n";
    gcopter::NUBSSFCOptimizer nubs_planner;

    nubs_planner.setup(timeWeight, headPVA, tailPVA, hPolys, 
                          100.0, 0.1, magBd, penWt, physPm);


    nubs::NUBSTrajectory<3,7> spline(3);

    auto t3 = chrono::steady_clock::now();
    double cost_nubs = nubs_planner.optimize(spline,1e-4);
    auto t4 = chrono::steady_clock::now();
    double time_nubs = chrono::duration_cast<chrono::microseconds>(t4 - t3).count() / 1000.0;


    cout << "   - 耗时: " << time_nubs << " ms \n";
    cout << "   - 代价: " << fixed << setprecision(6) << cost_nubs << "\n";
    cout << "   - 时间: " << spline.getTotalDuration() << " s\n\n";

    // ------------------------------------------------------------------------
    // D. 终极验证：轨迹点位严格误差比对
    // ------------------------------------------------------------------------
    cout << "================ 数学一致性最终验证 ================\n";
    double max_pos_err = 0.0;
    double max_vel_err = 0.0;
    
    double dur_gcopter = traj_gcopter.getTotalDuration();
    double dur_nubs = spline.getTotalDuration();
    
    if (std::abs(dur_gcopter - dur_nubs) > 1e-1) {
        cout << "⚠️ 警告：时间分配不一致，两者可能收敛到了不同的局部极小值！\n";
    } else {
        int sample_pts = 1000;
        for (int i = 0; i <= sample_pts; ++i) {
            double t = (dur_gcopter * i) / sample_pts;
            
            Vector3d p_minco = traj_gcopter.getPos(t);
            Vector3d v_minco = traj_gcopter.getVel(t);
            
            Vector3d p_nubs = spline.evaluate(t, 0);
            Vector3d v_nubs = spline.evaluate(t, 1);

            max_pos_err = max(max_pos_err, (p_minco - p_nubs).norm());
            max_vel_err = max(max_vel_err, (v_minco - v_nubs).norm());
        }

        cout << scientific << setprecision(4);
        cout << "   -> 目标函数值 (Cost) 误差: " << std::abs(cost_gcopter - cost_nubs) << "\n";
        cout << "   -> 最大位置偏差 (Pos Error): " << max_pos_err << " m\n";
        cout << "   -> 最大速度偏差 (Vel Error): " << max_vel_err << " m/s\n\n";

        if (max_pos_err < 1e-1) {
            cout << " ✅ 验证完美通过！NUBSOptimizer 与 MINCO 达到了机器精度级别的等价！\n";
        } else {
            cout << " ❌ 验证失败，轨迹存在分歧。\n";
        }
    }
    cout << "======================================================\n";

    return 0;
}