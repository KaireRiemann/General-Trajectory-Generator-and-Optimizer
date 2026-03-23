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
    // 映射协议 (Mapping Protocols)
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
        VectorType toPhysical(const Eigen::VectorXd& xi, int index) const { return xi; }
        VectorType toUnconstrained(const VectorType& p, int index) const { return p; }
        VectorType backwardGrad(const Eigen::VectorXd& xi, const VectorType& grad_p, int index) const { return grad_p; }
    };

    struct VoidWaypointsCost
    {
        double operator()(const Eigen::MatrixXd &/*waypoints*/, Eigen::MatrixXd &/*grad_q*/) const { return 0.0; }
    };

    struct VoidTimeCost
    {
        double operator()(const Eigen::VectorXd &/*Ts*/, Eigen::VectorXd &grad) const { 
            grad.setZero(); return 0.0; 
        }
    };

    //General Optimizer
    template <int Dim, int MaxP = 7, 
              typename SplineType = NUBSTrajectory<Dim, MaxP>,
              typename TimeMap = QuadInvTimeMap, 
              typename SpatialMap = IdentitySpatialMap<Dim>>
    class NUBSOptimizer
    {
    public:
        using MatrixType = Eigen::MatrixXd; 
        using VectorType = Eigen::Matrix<double, Dim, 1>;

        struct Workspace
        {
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            
            SplineType spline; 
            Eigen::VectorXd T;
            MatrixType P_inner;
            MatrixType P_full;
            
            Eigen::VectorXd gdT_direct;
            MatrixType gdC;
            
            Eigen::VectorXd grad_T;
            MatrixType grad_P_inner;

            Eigen::VectorXd user_gdT_buffer;
            MatrixType discrete_grad_q_buffer;

            void resize(int M, int N_c, int s_order)
            {
                if (spline.getS() != s_order) {
                    spline = SplineType(s_order);
                }
                if (T.size() != M) {
                    T.resize(M);
                    P_inner.resize(M - 1, Dim);
                    P_full.resize(N_c, Dim);
                    
                    gdT_direct.resize(M);
                    gdC.resize(N_c, Dim);
                    
                    grad_T.resize(M);
                    grad_P_inner.resize(M - 1, Dim);

                    user_gdT_buffer.resize(M);
                    discrete_grad_q_buffer.resize(M - 1, Dim);
                }
            }
        };

    private:
        struct SpatialVariableLayout {
            int point_index = 0; 
            int offset = 0;      
            int dof = 0;         
        };

        int s_order_;
        double rho_energy_ = 1.0;
        
        int num_segments_ = 0;
        Eigen::MatrixXd headState_;
        Eigen::MatrixXd tailState_;

        std::vector<double> ref_times_;
        MatrixType ref_p_inner_;

        TimeMap time_map_;
        SpatialMap spatial_map_;
        mutable std::unique_ptr<Workspace> internal_ws_;

        mutable std::vector<SpatialVariableLayout> spatial_layout_;
        mutable int total_dimension_ = 0;

        Workspace* getOrCreateInternalWorkspace() const {
            if (!internal_ws_) internal_ws_ = std::make_unique<Workspace>();
            return internal_ws_.get();
        }

        void buildLayoutCache() const {
            spatial_layout_.clear();
            int offset = num_segments_; 
            for (int i = 0; i < num_segments_ - 1; ++i) {
                int dof = spatial_map_.getUnconstrainedDim(i + 1); 
                spatial_layout_.push_back({i, offset, dof});
                offset += dof;
            }
            total_dimension_ = offset;
        }

    public:
        NUBSOptimizer(int s_order = 3) : s_order_(s_order) {}

        void setEnergyWeights(double w) { rho_energy_ = w; }
        void setTimeMap(const TimeMap& map) { time_map_ = map; }
        void setSpatialMap(const SpatialMap& map) { spatial_map_ = map; }

        bool setInitState(const std::vector<double> &times,
                          const MatrixType &p_inner,
                          const Eigen::MatrixXd &headState,
                          const Eigen::MatrixXd &tailState)
        {
            if (times.size() != static_cast<size_t>(p_inner.rows() + 1)) return false;
            
            num_segments_ = times.size();
            ref_times_ = times;
            ref_p_inner_ = p_inner;
            headState_ = headState;
            tailState_ = tailState;

            buildLayoutCache();
            return true;
        }

        int getDimension() const { return total_dimension_; }

        const SplineType *getOptimalSpline() const
        {
            if (internal_ws_)
                return &(internal_ws_->spline);
            return nullptr;
        }

        Eigen::VectorXd generateInitialGuess() const
        {
            Eigen::VectorXd x(total_dimension_);
            for (int i = 0; i < num_segments_; ++i) {
                x(i) = time_map_.toTau(ref_times_[i]);
            }
            for (const auto &var : spatial_layout_) 
            {
                x.segment(var.offset, var.dof) =  spatial_map_.toUnconstrained(ref_p_inner_.row(var.point_index).transpose(), var.point_index + 1);
            }
            return x;
        }

        template <typename TimeCostFunc, typename WaypointsCostFunc, typename ControlPointCostFunc>
        double evaluate(const Eigen::VectorXd &x, 
                        Eigen::VectorXd &grad_out,
                        TimeCostFunc &&time_cost_func,
                        WaypointsCostFunc &&waypoints_cost_func,
                        ControlPointCostFunc &&cp_cost_func,
                        Workspace *ws = nullptr) const
        {
            Workspace& ws_ref = (ws != nullptr) ? *ws : *getOrCreateInternalWorkspace();
            
            int M = num_segments_;
            int N_c = M + 2 * s_order_ - 1;
            
            ws_ref.resize(M, N_c, s_order_);
            grad_out.setZero(x.size());

            for (int i = 0; i < M; ++i) {
                ws_ref.T(i) = time_map_.toTime(x(i));
            }
            for (const auto &var : spatial_layout_) {
                ws_ref.P_inner.row(var.point_index) = 
                    spatial_map_.toPhysical(x.segment(var.offset, var.dof), var.point_index + 1).transpose();
            }

            ws_ref.spline.generate(ws_ref.P_inner, headState_, tailState_, ws_ref.T, ws_ref.P_full);

            double total_cost = 0.0;
            ws_ref.gdC.setZero();
            ws_ref.gdT_direct.setZero();

            if (rho_energy_ > 0) {
                double cost_e; MatrixType gdC_e; Eigen::VectorXd gdT_e;
                ws_ref.spline.getEnergyPartialGradByCoeffs(cost_e, gdC_e);
                ws_ref.spline.getEnergyPartialGradByTimes(ws_ref.T, gdT_e);

                total_cost += rho_energy_ * cost_e;
                ws_ref.gdC += rho_energy_ * gdC_e;
                ws_ref.gdT_direct += rho_energy_ * gdT_e;
            }

            MatrixType gdC_cp = MatrixType::Zero(N_c, Dim);
            double cost_cp = cp_cost_func(ws_ref.P_full, ws_ref.spline.getKnots(), ws_ref.spline.getP(), &gdC_cp);
            total_cost += cost_cp;
            ws_ref.gdC += gdC_cp;

            double eps = 1e-5;
            for (int i = 0; i < M; ++i) {
                Eigen::VectorXd Tp = ws_ref.T; Tp(i) += eps;
                Eigen::VectorXd Tm = ws_ref.T; Tm(i) -= eps;
                
                double cp = cp_cost_func(ws_ref.P_full, ws_ref.spline.generateKnots(Tp, N_c), ws_ref.spline.getP(), nullptr);
                double cm = cp_cost_func(ws_ref.P_full, ws_ref.spline.generateKnots(Tm, N_c), ws_ref.spline.getP(), nullptr);
                
                ws_ref.gdT_direct(i) += (cp - cm) / (2.0 * eps);
            }

            ws_ref.spline.propagateGrad(ws_ref.gdC, ws_ref.gdT_direct, ws_ref.T, 
                                        ws_ref.grad_P_inner, ws_ref.grad_T);

            ws_ref.user_gdT_buffer.setZero();
            total_cost += time_cost_func(ws_ref.T, ws_ref.user_gdT_buffer);
            ws_ref.grad_T += ws_ref.user_gdT_buffer;

            ws_ref.discrete_grad_q_buffer.setZero();
            total_cost += waypoints_cost_func(ws_ref.P_inner, ws_ref.discrete_grad_q_buffer);
            ws_ref.grad_P_inner += ws_ref.discrete_grad_q_buffer;

            for (int i = 0; i < M; ++i) {
                grad_out(i) = time_map_.backward(x(i), ws_ref.T(i), ws_ref.grad_T(i));
            }
            
            for (const auto &var : spatial_layout_) 
            {
                const auto xi = x.segment(var.offset, var.dof);
                VectorType p_grad = ws_ref.grad_P_inner.row(var.point_index).transpose();

                Eigen::VectorXd g_xi = spatial_map_.backwardGrad(xi, p_grad, var.point_index + 1);
                
                spatial_map_.addNormPenalty(xi, total_cost, g_xi);
                
                grad_out.segment(var.offset, var.dof) = g_xi;
            }

            return total_cost;
        }

        template <typename TimeCostFunc, typename ControlPointCostFunc>
        double evaluate(const Eigen::VectorXd &x, Eigen::VectorXd &grad_out,
                        TimeCostFunc &&time_cost_func,
                        ControlPointCostFunc &&cp_cost_func,
                        Workspace *ws = nullptr) const
        {
            return evaluate(x, grad_out, 
                            std::forward<TimeCostFunc>(time_cost_func), 
                            VoidWaypointsCost(), 
                            std::forward<ControlPointCostFunc>(cp_cost_func), 
                            ws);
        }

        struct GradientCheckResult {
            bool valid; double error_norm; double rel_error;
            Eigen::VectorXd analytical; Eigen::VectorXd numerical;
            std::string makeReport() const {
                std::stringstream ss;
                ss << "Valid: " << (valid ? "YES" : "NO") << " | Norm: " << error_norm << " | RelErr: " << rel_error << "\n";
                return ss.str();
            }
        };

        template <typename TFunc, typename WFunc, typename CPFunc>
        GradientCheckResult checkGradients(const Eigen::VectorXd &x, 
                                           TFunc &&tf, WFunc &&wf, CPFunc &&cpf,
                                           double eps = 1e-5, double tol = 1e-4) const
        {
            GradientCheckResult res;
            res.analytical.resize(x.size());
            res.numerical.resize(x.size());
            Eigen::VectorXd dummy_grad(x.size());

            evaluate(x, res.analytical, tf, wf, cpf);

            Eigen::VectorXd x_temp = x;
            for (int i = 0; i < x.size(); ++i) {
                x_temp(i) = x(i) + eps;
                double c_p = evaluate(x_temp, dummy_grad, tf, wf, cpf);
                
                x_temp(i) = x(i) - 2 * eps;
                double c_m = evaluate(x_temp, dummy_grad, tf, wf, cpf);
                
                x_temp(i) = x(i) + eps; 
                res.numerical(i) = (c_p - c_m) / (2.0 * eps);
            }

            Eigen::VectorXd diff = res.analytical - res.numerical;
            res.error_norm = diff.norm();
            double grad_norm = res.analytical.norm();
            res.rel_error = (grad_norm > 1e-9) ? (res.error_norm / grad_norm) : res.error_norm;
            res.valid = (res.error_norm < tol);

            return res;
        }
    };

} // namespace nubs
#endif