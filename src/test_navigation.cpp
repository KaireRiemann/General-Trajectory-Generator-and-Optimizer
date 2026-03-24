// #include <iostream>
// #include <vector>
// #include <chrono>
// #include <iomanip>
// #include <Eigen/Eigen>

// // GCOPTER 组件 (假设你的工程中已包含)
// #include "gcopter/minco.hpp"
// #include "gcopter/geo_utils.hpp"
// #include "gcopter/lbfgs.hpp"
// #include "gcopter/gcopter.hpp" 
// #include "gcopter/nubs_sfc_optimizer.hpp"

// // 我们的现代化 NUBS 组件
// #include "NUBSTrajectory.hpp"
// #include "spatialmap/PolySpatialMap.hpp"
// #include "spatialmap/SFCCommonTypes.hpp"
// #include "NUBSOptimizer.hpp"      
// #include "hom_firi/sfc_gen.hpp"

// #include "navigation_tools/visualizer/visualizer.hpp"

// using namespace std;
// using namespace Eigen;
// using namespace nubs;

// // ============================================================================
// // 1. 2D 走廊处理工具 (H-Poly -> V-Poly 包含交叠区)
// // ============================================================================
// namespace geo_utils 
// {
//     bool enumerateVs2D(const MatrixXd& hPoly, MatrixXd& vPoly) 
//     {
//         int n = hPoly.rows();
//         std::vector<Vector2d> pts;
//         for (int i = 0; i < n; ++i) {
//             for (int j = i + 1; j < n; ++j) {
//                 Matrix2d A;
//                 A.row(0) = hPoly.block<1, 2>(i, 0);
//                 A.row(1) = hPoly.block<1, 2>(j, 0);
//                 if (std::abs(A.determinant()) < 1e-6) continue;
                
//                 Vector2d b(-hPoly(i, 2), -hPoly(j, 2));
//                 Vector2d pt = A.inverse() * b;
                
//                 bool valid = true;
//                 for (int k = 0; k < n; ++k) {
//                     if (hPoly.block<1, 2>(k, 0).dot(pt) + hPoly(k, 2) > 1e-4) {
//                         valid = false; break;
//                     }
//                 }
//                 if (valid) {
//                     bool dup = false;
//                     for (const auto& existing_pt : pts) {
//                         if ((pt - existing_pt).norm() < 1e-4) { dup = true; break; }
//                     }
//                     if (!dup) pts.push_back(pt);
//                 }
//             }
//         }
//         if (pts.empty()) return false;

//         Vector2d center = Vector2d::Zero();
//         for (const auto& p : pts) center += p;
//         center /= pts.size();

//         vPoly.resize(2, pts.size() + 1);
//         vPoly.col(0) = center;
//         for (size_t i = 0; i < pts.size(); ++i) {
//             vPoly.col(i + 1) = pts[i];
//         }
//         return true;
//     }

//     bool processCorridor2D(const std::vector<MatrixX3d>& hPs, std::vector<nubs::PolytopeSpatialMap<2>::PolyhedronV>& vPs)
//     {
//         int sizeCorridor = hPs.size() - 1;
//         vPs.clear();
//         vPs.reserve(2 * sizeCorridor + 1);

//         MatrixXd curIV;
//         for (int i = 0; i < sizeCorridor; i++) {
//             if (!enumerateVs2D(hPs[i], curIV)) return false;
//             vPs.push_back(curIV);

//             MatrixXd curIH(hPs[i].rows() + hPs[i + 1].rows(), 3);
//             curIH.topRows(hPs[i].rows()) = hPs[i];
//             curIH.bottomRows(hPs[i + 1].rows()) = hPs[i + 1];
//             if (!enumerateVs2D(curIH, curIV)) return false;
//             vPs.push_back(curIV);
//         }
//         if (!enumerateVs2D(hPs.back(), curIV)) return false;
//         vPs.push_back(curIV);

//         return true;
//     }
// }

// // ============================================================================
// // 2. 物理代价与时间代价 Functor (解耦架构核心)
// // ============================================================================
// inline bool smoothedL1(const double &x, const double &mu, double &f, double &df) {
//     if (x < 0.0) return false;
//     else if (x > mu) { f = x - 0.5 * mu; df = 1.0; return true; }
//     else {
//         const double xdmu = x / mu;
//         const double sqrxdmu = xdmu * xdmu;
//         const double mumxd2 = mu - 0.5 * x;
//         f = mumxd2 * sqrxdmu * xdmu;
//         df = sqrxdmu * ((-0.5) * xdmu + 3.0 * mumxd2 / mu);
//         return true;
//     }
// }

// struct LinearTimeCost {
//     double weight;
//     double operator()(const std::vector<double> &Ts, Eigen::VectorXd &grad) const {
//         grad.setConstant(Ts.size(), weight);
//         double sum = 0;
//         for (double t : Ts) sum += t;
//         return weight * sum;
//     }
// };

// /**
//  * @brief 2D 控制点动力学惩罚器 (融合走廊约束 SFC)
//  */
// struct SFCControlPointCost2D {
//     double max_v_sq, max_a_sq;
//     double w_v, w_a, w_pos;
//     double smooth_eps;

//     const std::vector<MatrixX3d>* hPolys; // 指向 2D 走廊
//     std::vector<std::vector<int>> cp_to_polys; // 控制点到走廊的映射表

//     SFCControlPointCost2D() : hPolys(nullptr), w_pos(10000.0) {}

//     void operator()(const Eigen::MatrixXd& C, const Eigen::MatrixXd& V, const Eigen::MatrixXd& A, const Eigen::MatrixXd& J,
//                     double& cost, Eigen::MatrixXd& gdC, Eigen::MatrixXd& gdV, Eigen::MatrixXd& gdA, Eigen::MatrixXd& gdJ) const 
//     {
//         // 1. 惩罚位置控制点 (SFC 走廊越界)
//         if (hPolys != nullptr && !cp_to_polys.empty()) {
//             for (int i = 0; i < C.rows(); ++i) {
//                 if (i >= cp_to_polys.size()) break;
//                 Eigen::Vector2d pos = C.row(i).transpose();
                
//                 for (int L : cp_to_polys[i]) {
//                     if (L < 0 || L >= hPolys->size()) continue;
//                     const auto& poly = (*hPolys)[L];
//                     int K = poly.rows();
                    
//                     for (int k = 0; k < K; ++k) {
//                         Eigen::Vector2d outerNormal = poly.block<1, 2>(k, 0).transpose();
//                         double d = poly(k, 2);
//                         double violaPos = outerNormal.dot(pos) + d;
                        
//                         double pena = 0.0, penaD = 0.0;
//                         if (smoothedL1(violaPos, smooth_eps, pena, penaD)) {
//                             cost += w_pos * pena;
//                             gdC.row(i) += w_pos * penaD * outerNormal.transpose();
//                         }
//                     }
//                 }
//             }
//         }

//         // 2. 惩罚速度控制点
//         for (int i = 0; i < V.rows(); ++i) {
//             double diff = V.row(i).squaredNorm() - max_v_sq;
//             double pena = 0.0, penaD = 0.0;
//             if (smoothedL1(diff, smooth_eps, pena, penaD)) {
//                 cost += w_v * pena;
//                 gdV.row(i) += w_v * penaD * 2.0 * V.row(i);
//             }
//         }

//         // 3. 惩罚加速度控制点
//         for (int i = 0; i < A.rows(); ++i) {
//             double diff = A.row(i).squaredNorm() - max_a_sq;
//             double pena = 0.0, penaD = 0.0;
//             if (smoothedL1(diff, smooth_eps, pena, penaD)) {
//                 cost += w_a * pena;
//                 gdA.row(i) += w_a * penaD * 2.0 * A.row(i);
//             }
//         }
//     }
// };

// // ============================================================================
// // 3. 高层导航规划器封装
// // ============================================================================
// class NavigationPlanner 
// {
// public:
//     int s_order;
//     double max_v, max_a;
//     double w_energy, w_time, w_v, w_a, w_pos;
//     double smooth_eps;

//     NUBSOptimizer<2, 7, QuadInvTimeMap, PolytopeSpatialMap<2>> optimizer;
//     nubs::NUBSTrajectory<2, 7> optimal_trajectory;
//     PolytopeSpatialMap<2> spatial_map;
//     QuadInvTimeMap time_map;
    
//     MatrixXd headState, tailState;
//     std::vector<PolytopeSpatialMap<2>::PolyhedronV> vPolys;
//     std::vector<MatrixX3d> hPolys_; // 保存 H-Poly 的副本，防止外部析构
//     Eigen::VectorXi vPolyIdx;

//     int M;

//     // 分离出来的 Functor 实例
//     LinearTimeCost time_cost_func;
//     SFCControlPointCost2D cp_cost_func;

//     NavigationPlanner(int s = 3) : s_order(s), optimizer(s), optimal_trajectory(s){
//         w_energy = 50.0; w_time = 8.0; 
//         w_v = 1000.0; w_a = 1000.0; w_pos = 1000.0; // 走廊权重拉满
//         max_v = 3.0; max_a = 2.0;
//         smooth_eps = 0.1;
//     }

//     bool setup(const std::vector<MatrixX3d>& hpolys,
//                const MatrixXd& head, const MatrixXd& tail,
//                const std::vector<Vector2d>& astar_path)
//     {
//         headState = head;
//         tailState = tail;
//         hPolys_ = hpolys; // 保存走廊
        
//         if (!geo_utils::processCorridor2D(hPolys_, vPolys)) {
//             std::cerr << "走廊处理失败！可能存在无界或不相交的超平面。" << std::endl;
//             return false;
//         }

//         int overlaps = vPolys.size() / 2;
//         M = overlaps + 1;
//         vPolyIdx.resize(overlaps);
//         for (int i = 0; i < overlaps; i++) {
//             vPolyIdx(i) = 2 * i + 1; 
//         }
        
//         spatial_map.reset(&vPolys, &vPolyIdx, M);
//         optimizer.setSpatialMap(spatial_map);
//         optimizer.setTimeMap(time_map);
//         optimizer.setEnergyWeights(w_energy);

//         // 初始化 Functor 的物理参数
//         time_cost_func.weight = w_time;
//         cp_cost_func.max_v_sq = max_v * max_v;
//         cp_cost_func.max_a_sq = max_a * max_a;
//         cp_cost_func.w_v = w_v;
//         cp_cost_func.w_a = w_a;
//         cp_cost_func.w_pos = w_pos;
//         cp_cost_func.smooth_eps = smooth_eps;
//         cp_cost_func.hPolys = &hPolys_; // 挂载走廊指针

//         // 计算初始时间分配
//         std::vector<double> init_T(M, 1.0);
//         MatrixXd P_inner(M - 1, 2);
        
//         // 先提取内部点 P_inner (相交多面体的中心点)
//         for (int i = 0; i < overlaps; ++i) {
//             P_inner.row(i) = vPolys[vPolyIdx(i)].col(0).transpose(); 
//         }

//         // 按真实几何距离分配 T
//         Vector2d prev_pt = headState.row(0).transpose();
//         for (int i = 0; i < M; ++i) {
//             // 获取当前段的终点
//             Vector2d curr_pt = (i < M - 1) ? P_inner.row(i).transpose() : tailState.row(0).transpose();
//             double dist = (curr_pt - prev_pt).norm();
            
//             // 假设按平均 0.6 倍最大速度行驶来预估时间
//             // 加入 0.2 秒的下限保护，防止两点距离极近导致时间为 0 使得分母爆炸
//             init_T[i] = std::max(0.2, dist / (max_v * 0.6)); 
            
//             prev_pt = curr_pt;
//         }

//         // 将算好的初值送入优化器
//         if (!optimizer.setInitState(init_T, P_inner, headState, tailState)) {
//             return false;
//         }

//         // ==============================================================
//         // 核心修复：建立主走廊映射，避免空集死锁
//         // ==============================================================
//         int p = optimizer.getTrajectory().getP();
//         int nc = optimizer.getTrajectory().getCtrlPtNum(M);
//         std::vector<std::vector<int>> mapping(nc);
        
//         for (int j = 0; j < nc; ++j) {
//             // 只取该控制点影响域的“正中心”作为它的主控轨迹段
//             int primary_piece = j - p / 2;
//             primary_piece = std::max(0, std::min(M - 1, primary_piece));
//             mapping[j].push_back(primary_piece);
//         }
//         cp_cost_func.cp_to_polys = mapping;

//         return true;
//     }

//     static double costCallback(void *ptr, const VectorXd &x, VectorXd &g) 
//     {
//         auto &planner = *(NavigationPlanner*)ptr;
//         return planner.optimizer.evaluate(x, g, planner.time_cost_func, planner.cp_cost_func);
//     }

//     bool plan(std::vector<double>& out_times, MatrixXd& out_waypoints) 
//     {
//         VectorXd x = optimizer.generateInitialGuess();
        
//         const char *grad_check_env = std::getenv("GCOPTER_GRAD_CHECK");
//         if (grad_check_env && std::string(grad_check_env) == "1") {
//             auto check = optimizer.checkGradients(x, time_cost_func, cp_cost_func);
//             std::cerr << "\n[GradCheck] Planner -> " << check.makeReport();
//             std::cerr << "[GradCheck] Planner rel error: " << check.rel_error 
//                       << " | norm: " << check.error_norm << "\n" << std::endl;
//         }

//         lbfgs::lbfgs_parameter_t params;
//         params.past = 3;
//         params.delta = 1e-4;
//         params.g_epsilon = 1e-5;
//         params.max_iterations = 256;

//         double final_cost = 0;
//         int ret = lbfgs::lbfgs_optimize(x, final_cost, costCallback, nullptr, nullptr, this, params);

//         if(ret > 0)
//         {
//             Eigen::VectorXd grad(x.size());
//             final_cost = optimizer.evaluate(x, grad, time_cost_func, cp_cost_func);
//             optimal_trajectory = optimizer.getTrajectory();
//         }

//         if (ret < 0 && ret != lbfgs::LBFGSERR_MAXIMUMITERATION) {
//             std::cerr << "优化失败: " << lbfgs::lbfgs_strerror(ret) << std::endl;
//             return false;
//         }

//         int dimM = M; 
//         out_times.resize(dimM + 1);
//         out_times[0] = 0.0;
//         out_waypoints.resize(dimM + 1, 2);
//         out_waypoints.row(0) = headState.row(0);
        
//         int offset = dimM;
//         for (int i = 0; i < dimM; ++i) {
//             out_times[i+1] = out_times[i] + time_map.toTime(x(i));
//             if (i < dimM - 1) {
//                 int k = spatial_map.getUnconstrainedDim(i + 1);
//                 out_waypoints.row(i + 1) = spatial_map.toPhysical(x.segment(offset, k), i + 1).transpose();
//                 offset += k;
//             }
//         }
//         out_waypoints.row(dimM) = tailState.row(0); 

//         return true;
//     }
// };


// struct RectObs { Vector2d center; double w, h; };
// struct CircleObs { Vector2d center; double r; };

// bool isInsideObstacles(const Vector2d& p, const vector<RectObs>& rects, const vector<CircleObs>& circles) {
//     for (const auto& c : circles) {
//         if ((p - c.center).norm() <= c.r) return true;
//     }
//     for (const auto& r : rects) {
//         if (std::abs(p.x() - r.center.x()) <= r.w / 2.0 &&
//             std::abs(p.y() - r.center.y()) <= r.h / 2.0) {
//             return true;
//         }
//     }
//     return false;
// }

// std::vector<Vector2d> getMapObstacles(const grid_map::GridMap::Ptr& map) {
//     std::vector<Vector2d> obs;
//     Vector2i voxels = map->getVoxelNum();
//     for (int x = 0; x < voxels.x(); ++x) {
//         for (int y = 0; y < voxels.y(); ++y) {
//             Vector2i idx(x, y);
//             if (map->isOccupied(idx)) {
//                 Vector2d p;
//                 map->indexToPos(idx, p);
//                 obs.push_back(p);
//             }
//         }
//     }
//     return obs;
// }

// // ============================================================================
// // 主程序
// // ============================================================================
// int main() 
// {
//     cout << "======================================================\n";
//     cout << "  现代 NUBS 优化器导航 Demo (保凸无积分 + 空间流形映射) \n";
//     cout << "======================================================\n\n";

//     cout << "[1] 初始化 50x50m 随机森林地图..." << endl;
//     grid_map::GridMap::Ptr map = make_shared<grid_map::GridMap>();
//     double map_size_x = 50.0, map_size_y = 50.0, resolution = 0.2;
//     map->init(map_size_x, map_size_y, resolution);
    
//     Vector2d start_pt(-20.0, -20.0);
//     Vector2d goal_pt(20.0, 20.0);

//     std::mt19937 gen(42); 
//     std::uniform_real_distribution<> pos_dist(-23.0, 23.0);
//     std::uniform_real_distribution<> size_dist(1.0, 6.0); 

//     vector<RectObs> rects;
//     vector<CircleObs> circles;
//     int num_rects = 10;   
//     int num_circles = 10; 

//     for (int i = 0; i < num_rects; ++i) {
//         rects.push_back({Vector2d(pos_dist(gen), pos_dist(gen)), size_dist(gen), size_dist(gen)});
//     }
//     for (int i = 0; i < num_circles; ++i) {
//         circles.push_back({Vector2d(pos_dist(gen), pos_dist(gen)), size_dist(gen) / 2.0});
//     }

//     grid_map::RowMatrixXi map_data = grid_map::RowMatrixXi::Zero(map->getVoxelNum().x(), map->getVoxelNum().y());
//     Vector2i voxels = map->getVoxelNum();
//     for (int x = 0; x < voxels.x(); ++x) {       
//         for (int y = 0; y < voxels.y(); ++y) {   
//             Vector2d p;
//             map->indexToPos(Vector2i(x, y), p);
//             if ((p - start_pt).norm() < 2.0 || (p - goal_pt).norm() < 2.0) continue;
//             if (isInsideObstacles(p, rects, circles)) map_data(x, y) = 1;
//         }
//     }
//     map->setMap(map_data); 

//     // ------------------------------------------------------------------------
//     // 2. 前端 A* 路径搜索
//     // ------------------------------------------------------------------------
//     cout << "[2] 运行前端 A* 路径搜索..." << endl;
//     std::vector<Vector2d> astar_path;
//     auto t1 = chrono::steady_clock::now();
//     double path_len = sfc_gen_opt_2d::planPath(start_pt, goal_pt, map.get(), 1000, 0.4, astar_path);
//     auto t2 = chrono::steady_clock::now();
    
//     if (astar_path.empty()) {
//         cerr << "  -> A* 搜索失败！" << endl; return -1;
//     }
//     cout << "  -> A* 耗时: " << chrono::duration_cast<chrono::milliseconds>(t2 - t1).count() << " ms" << endl;

//     // ------------------------------------------------------------------------
//     // 3. 构建 FIRI 安全走廊并去重
//     // ------------------------------------------------------------------------
//     cout << "[3] 运行 FIRI 生成多面体安全走廊 (SFC)..." << endl;
//     std::vector<Vector2d> obs_points = getMapObstacles(map);
//     Vector2d lb(-map_size_x/2, -map_size_y/2); 
//     Vector2d hb(map_size_x/2, map_size_y/2);   
//     std::vector<MatrixX3d> hpolys;
    
//     auto t_s1 = chrono::steady_clock::now();
//     sfc_gen_opt_2d::convexCover(astar_path, obs_points, lb, hb, 2.0, 3.0, hpolys);
//     auto t_s2 = chrono::steady_clock::now();
//     cout<<"hom-firi generate time : "<<chrono::duration_cast<chrono::milliseconds>(t_s2 - t_s1).count()<<" ms"<<endl;
//     sfc_gen_opt_2d::shortCut(hpolys);
//     cout << "  -> 最终精简走廊数量: " << hpolys.size() << endl;

//     int s_order = 3; 
//     MatrixXd start_d = MatrixXd::Zero(s_order - 1, 2);
//     MatrixXd end_d   = MatrixXd::Zero(s_order - 1, 2);
//     std::vector<MatrixX3d> sfc_constraints = hpolys;
    
//     MatrixXd headState = MatrixXd::Zero(s_order, 2);
//     MatrixXd tailState = MatrixXd::Zero(s_order, 2);
//     headState.row(0) = start_pt.transpose();
//     tailState.row(0) = goal_pt.transpose();

//     // ------------------------------------------------------------------------
//     // 4. 初始化规划器
//     // ------------------------------------------------------------------------
//     NavigationPlanner planner(s_order);
    
//     cout << "[4] 装载优化器与流形映射..." << endl;
//     if (!planner.setup(sfc_constraints, headState, tailState, astar_path))
//     {
//         return -1;
//     }

//     // ------------------------------------------------------------------------
//     // 5. 启动优化
//     // ------------------------------------------------------------------------
//     cout << "[5] 启动流形内保凸优化..." << endl;
//     std::vector<double> opt_times;
//     MatrixXd opt_waypoints;
    
//     auto t_start = chrono::steady_clock::now();
//     bool success = planner.plan(opt_times, opt_waypoints);
//     auto t_end = chrono::steady_clock::now();
    
//     double time_ms = chrono::duration_cast<chrono::milliseconds>(t_end - t_start).count();

//     cout << "\n================ 核心性能对比 ================\n";
//     cout << "优化状态    | " << (success ? "成功" : " 失败") << "\n";
//     cout << "计算耗时    | " << time_ms << " ms\n";
//     cout << "飞行时长    | " << (success ? opt_times.back() : 0.0) << " s\n";
//     cout << "安全保障    | 绝对安全走廊约束 + 绝对满足动力学上限\n";
//     cout << "==================================================\n";

//     // ------------------------------------------------------------------------
//     // 6. 可视化
//     // ------------------------------------------------------------------------
//     if (success) {
//         cout << "\n[6] 启动 OpenCV 可视化渲染..." << endl;
//         visualizer::Visualizer vis(map_size_x, map_size_y, resolution, 800);
//         // ★ 将优化器中生成的 optimal_trajectory 直接喂给可视化器
//         vis.render(map, astar_path, sfc_constraints, planner.optimal_trajectory, start_pt, goal_pt);
//     }

//     return 0;
// }

#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <Eigen/Eigen>

// GCOPTER 组件 (假设你的工程中已包含)
#include "gcopter/minco.hpp"
#include "gcopter/geo_utils.hpp"
#include "gcopter/lbfgs.hpp"
#include "gcopter/gcopter.hpp" 
#include "gcopter/nubs_sfc_optimizer.hpp"

// 我们的现代化 NUBS 组件
#include "NUBSTrajectory.hpp"
#include "spatialmap/PolySpatialMap.hpp"
#include "NUBSOptimizer.hpp"

using namespace std;
using namespace Eigen;
using namespace nubs;

// ============================================================================
// 1. 3D 走廊处理工具 (利用 GCOPTER 的 geo_utils::enumerateVs)
// ============================================================================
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
// 2. NUBS 包装器
// ============================================================================
struct LinearTimeCost {
    double weight;
    double operator()(const Eigen::VectorXd &Ts, Eigen::VectorXd &grad) const {
        grad.setConstant(Ts.size(), weight);
        return weight * Ts.sum();
    }
};

// ============================================================================
// 3. 主测试程序
// ============================================================================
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

        if (max_pos_err < 1e-6) {
            cout << " ✅ 验证完美通过！NUBSOptimizer 与 MINCO 达到了机器精度级别的等价！\n";
        } else {
            cout << " ❌ 验证失败，轨迹存在分歧。\n";
        }
    }
    cout << "======================================================\n";

    return 0;
}