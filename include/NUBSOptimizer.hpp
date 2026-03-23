#ifndef NUBS_OPTIMIZER_HPP
#define NUBS_OPTIMIZER_HPP

#include "NUBSTrajectory.hpp" 
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <memory>
#include <type_traits>
#include <utility>
#include <sstream>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace nubs
{
    // =========================================================================
    // 映射协议 (Mapping Protocols) - 完全对标 SplineOptimizer
    // =========================================================================
    struct QuadInvTimeMap
    {
        double toTime(double tau) const {
            return tau > 0 ? ((0.5 * tau + 1.0) * tau + 1.0) : (1.0 / ((0.5 * tau - 1.0) * tau + 1.0));
        }
        double toTau(double T) const {
            return T > 1.0 ? (std::sqrt(2.0 * T - 1.0) - 1.0) : (1.0 - std::sqrt(2.0 / T - 1.0));
        }
        double backward(double tau, double T, double gradT) const {
            if (tau > 0) return gradT * (tau + 1.0);
            double den = (0.5 * tau - 1.0) * tau + 1.0;
            return gradT * (1.0 - tau) / (den * den);
        }
    };

    template <int DIM>
    struct IdentitySpatialMap
    {
        using VectorType = Eigen::Matrix<double, DIM, 1>;
        int getUnconstrainedDim(int index) const { return DIM; }
        VectorType toPhysical(const VectorType& xi, int index) const { return xi; }
        VectorType toUnconstrained(const VectorType& p, int index) const { return p; }
        VectorType backwardGrad(const VectorType& xi, const VectorType& grad_p, int index) const { return grad_p; }
    };

    // =========================================================================
    // NUBS 优化器核心类
    // =========================================================================
    template <int Dim, int MaxP = 7, 
              typename TimeMap = QuadInvTimeMap, 
              typename SpatialMap = IdentitySpatialMap<Dim>>
    class NUBSOptimizer
    {
    public:
        // 动力学约束与权重
        double max_v = 5.0;
        double max_a = 5.0;
        double weight_energy = 1.0;
        double weight_v = 100.0;
        double weight_a = 100.0;

        struct Workspace
        {
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            std::vector<double> cache_times;
            Eigen::MatrixXd cache_waypoints;
            Eigen::MatrixXd cache_P_full;
            
            Eigen::VectorXd cache_gdT_direct;
            Eigen::MatrixXd cache_gdC;
            
            Eigen::MatrixXd grad_P_inner;
            Eigen::VectorXd grad_T;

            void resize(int M, int N_c) {
                if (cache_times.size() != M) {
                    cache_times.resize(M);
                    cache_waypoints.resize(M - 1, Dim);
                    cache_P_full.resize(N_c, Dim);
                    cache_gdT_direct.resize(M);
                    cache_gdC.resize(N_c, Dim);
                    grad_P_inner.resize(M - 1, Dim);
                    grad_T.resize(M);
                }
            }
        };

    private:
        int s_order_;
        TimeMap time_map_;
        SpatialMap spatial_map_;
        mutable std::unique_ptr<Workspace> internal_ws_;

        Workspace* getWorkspace() const {
            if (!internal_ws_) internal_ws_ = std::make_unique<Workspace>();
            return internal_ws_.get();
        }

        // =====================================================================
        // 保凸性惩罚 (Convex Hull Dynamics Penalty) - O(N) 极速计算
        // =====================================================================
        double computeDynamicsConvexHull(const Eigen::VectorXd& T, 
                                         const Eigen::MatrixXd& C, 
                                         const NUBSTrajectory<Dim, MaxP>& traj, 
                                         Eigen::MatrixXd& gdC, 
                                         Eigen::VectorXd& gdT_direct) const
        {
            int N_c = C.rows();
            int p = traj.getP();
            const Eigen::VectorXd& u = traj.getKnots();
            
            double cost = 0.0;
            gdC.setZero(N_c, Dim);
            
            // 为了计算 gdT_direct，我们使用中心差分 (保持 C 不变，仅扰动时间节点)
            double eps = 1e-5;
            gdT_direct.setZero(T.size());
            
            auto calc_cost_only = [&](const Eigen::VectorXd& test_u) -> double {
                double c = 0.0;
                double mv2 = max_v * max_v;
                double ma2 = max_a * max_a;
                
                // 速度控制点
                for (int i = 0; i < N_c - 1; ++i) {
                    double dt = test_u(i + p + 1) - test_u(i + 1);
                    if (dt < 1e-6) continue;
                    Eigen::VectorXd Vi = (p / dt) * (C.row(i + 1) - C.row(i)).transpose();
                    double viola = Vi.squaredNorm() - mv2;
                    if (viola > 0) c += weight_v * viola * viola;
                }
                // 加速度控制点
                if (p >= 2) {
                    for (int i = 0; i < N_c - 2; ++i) {
                        double dt1 = test_u(i + p + 1) - test_u(i + 1);
                        double dt2 = test_u(i + p + 2) - test_u(i + 2);
                        double dt_a = test_u(i + p + 1) - test_u(i + 2);
                        if (dt1 < 1e-6 || dt2 < 1e-6 || dt_a < 1e-6) continue;
                        Eigen::VectorXd V0 = (p / dt1) * (C.row(i + 1) - C.row(i)).transpose();
                        Eigen::VectorXd V1 = (p / dt2) * (C.row(i + 2) - C.row(i + 1)).transpose();
                        Eigen::VectorXd Ai = ((p - 1) / dt_a) * (V1 - V0);
                        double viola = Ai.squaredNorm() - ma2;
                        if (viola > 0) c += weight_a * viola * viola;
                    }
                }
                return c;
            };

            // 1. 计算当前 Cost 和 gdC
            double mv2 = max_v * max_v;
            for (int i = 0; i < N_c - 1; ++i) {
                double dt = u(i + p + 1) - u(i + 1);
                if (dt < 1e-6) continue;
                Eigen::VectorXd Vi = (p / dt) * (C.row(i + 1) - C.row(i)).transpose();
                double viola = Vi.squaredNorm() - mv2;
                if (viola > 0) {
                    cost += weight_v * viola * viola;
                    Eigen::VectorXd dJ_dVi = 4.0 * weight_v * viola * Vi;
                    gdC.row(i + 1) += (p / dt) * dJ_dVi.transpose();
                    gdC.row(i)     -= (p / dt) * dJ_dVi.transpose();
                }
            }
            
            // 2. 中心差分计算 gdT_direct (由于保凸性计算极其轻量，差分耗时几乎为 0)
            for (int i = 0; i < T.size(); ++i) {
                Eigen::VectorXd Tp = T, Tm = T;
                Tp(i) += eps; Tm(i) -= eps;
                Eigen::VectorXd up = traj.generateKnots(Tp, N_c);
                Eigen::VectorXd um = traj.generateKnots(Tm, N_c);
                gdT_direct(i) = (calc_cost_only(up) - calc_cost_only(um)) / (2.0 * eps);
            }

            return cost;
        }

    public:
        NUBSOptimizer(int s_order = 3) : s_order_(s_order) {}

        /**
         * @brief 核心评估函数 (包含无约束映射 -> 前向生成 -> 代价结算 -> 伴随传导 -> 映射回传)
         */
        template <typename TimeCostFunc, typename WaypointsCostFunc>
        double evaluate(const Eigen::VectorXd &x, 
                        Eigen::VectorXd &grad_out,
                        const Eigen::MatrixXd &headState, 
                        const Eigen::MatrixXd &tailState,
                        TimeCostFunc &&time_cost_func,
                        WaypointsCostFunc &&waypoints_cost_func,
                        Workspace *ws = nullptr) const
        {
            Workspace& ws_ref = (ws != nullptr) ? *ws : *getWorkspace();
            
            int M = x.size() - (x.size() - T_DIM_GUESS) ; // 动态推导 M
            // 注意：无约束向量 x = [tau_0 ... tau_{M-1}, xi_1 ... xi_{M-1}]
            M = (x.size() + Dim) / (1 + Dim);
            int N_c = M + 2 * s_order_ - 1;
            ws_ref.resize(M, N_c);

            Eigen::VectorXd T(M);
            for (int i = 0; i < M; ++i) T(i) = time_map_.toTime(x(i));

            int offset = M;
            for (int i = 0; i < M - 1; ++i) {
                ws_ref.cache_waypoints.row(i) = spatial_map_.toPhysical(x.segment<Dim>(offset), i + 1).transpose();
                offset += Dim;
            }

            // 1. 生成 NUBSTrajectory
            NUBSTrajectory<Dim, MaxP> traj(s_order_);
            traj.generate(ws_ref.cache_waypoints, headState, tailState, T, ws_ref.cache_P_full);

            // 2. 计算各项代价与直接梯度
            double total_cost = 0.0;
            ws_ref.cache_gdC.setZero();
            ws_ref.cache_gdT_direct.setZero();

            // 2.1 能量代价 (精确高斯积分)
            if (weight_energy > 0) {
                double cost_e = 0.0;
                Eigen::MatrixXd gdC_e;
                traj.getEnergyPartialGradByCoeffs(cost_e, gdC_e);
                
                Eigen::VectorXd gdT_e;
                traj.getEnergyPartialGradByTimes(T, gdT_e);

                total_cost += weight_energy * cost_e;
                ws_ref.cache_gdC += weight_energy * gdC_e;
                ws_ref.cache_gdT_direct += weight_energy * gdT_e;
            }

            // 2.2 动力学保凸惩罚
            if (weight_v > 0 || weight_a > 0) {
                Eigen::MatrixXd gdC_d;
                Eigen::VectorXd gdT_d;
                double cost_d = computeDynamicsConvexHull(T, ws_ref.cache_P_full, traj, gdC_d, gdT_d);
                
                total_cost += cost_d;
                ws_ref.cache_gdC += gdC_d;
                ws_ref.cache_gdT_direct += gdT_d;
            }

            // 3. 伴随传导：将控制点与时间直接梯度 -> 映射为内部航点与时间的全梯度
            traj.propagateGrad(ws_ref.cache_gdC, ws_ref.cache_gdT_direct, T, 
                               ws_ref.grad_P_inner, ws_ref.grad_T);

            // 4. 用户自定义离散代价 (Time, Waypoints)
            Eigen::VectorXd user_gdT(M);
            total_cost += time_cost_func(T, user_gdT);
            ws_ref.grad_T += user_gdT;

            Eigen::MatrixXd user_gdP;
            total_cost += waypoints_cost_func(ws_ref.cache_waypoints, user_gdP);
            if (user_gdP.rows() == M - 1) {
                ws_ref.grad_P_inner += user_gdP;
            }

            // 5. 逆向通过映射链 (Backward Maps)
            grad_out.setZero(x.size());
            for (int i = 0; i < M; ++i) {
                grad_out(i) = time_map_.backward(x(i), T(i), ws_ref.grad_T(i));
            }
            
            offset = M;
            for (int i = 0; i < M - 1; ++i) {
                Eigen::VectorXd grad_p = ws_ref.grad_P_inner.row(i).transpose();
                grad_out.segment<Dim>(offset) = spatial_map_.backwardGrad(x.segment<Dim>(offset), grad_p, i + 1);
                offset += Dim;
            }

            return total_cost;
        }

        // =====================================================================
        // 工具函数：梯度检查 (Gradient Check) - 用于验证映射与传导正确性
        // =====================================================================
        struct GradientCheckResult {
            bool valid; double error_norm;
        };

        template <typename TFunc, typename WFunc>
        GradientCheckResult checkGradients(const Eigen::VectorXd &x, 
                                           const Eigen::MatrixXd &headState, 
                                           const Eigen::MatrixXd &tailState,
                                           TFunc &&tf, WFunc &&wf, 
                                           double eps = 1e-5, double tol = 1e-4) const
        {
            Eigen::VectorXd ana_grad(x.size());
            evaluate(x, ana_grad, headState, tailState, tf, wf);

            Eigen::VectorXd num_grad(x.size());
            Eigen::VectorXd dummy_grad(x.size());
            Eigen::VectorXd x_temp = x;

            for (int i = 0; i < x.size(); ++i) {
                x_temp(i) = x(i) + eps;
                double cp = evaluate(x_temp, dummy_grad, headState, tailState, tf, wf);
                
                x_temp(i) = x(i) - eps;
                double cm = evaluate(x_temp, dummy_grad, headState, tailState, tf, wf);
                
                x_temp(i) = x(i);
                num_grad(i) = (cp - cm) / (2.0 * eps);
            }

            double err = (ana_grad - num_grad).norm();
            std::cout << "[Gradient Check] Error Norm: " << err << "\n";
            return {err < tol, err};
        }
    };
}
#endif