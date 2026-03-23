#ifndef NUBS_SFC_OPTIMIZER_HPP
#define NUBS_SFC_OPTIMIZER_HPP

#include "NUBSOptimizer.hpp"
#include "NUBSTrajectory.hpp"
#include "spatialmap/PolySpatialMap.hpp"
#include "gcopter/flatness.hpp"
#include "gcopter/geo_utils.hpp"
#include "gcopter/lbfgs.hpp"


#include <Eigen/Eigen>
#include <cmath>
#include <vector>

namespace gcopter
{
    class NUBS_SFC_Optimizer
    {
    public:
        typedef Eigen::Matrix3Xd PolyhedronV;
        typedef Eigen::MatrixX4d PolyhedronH;
        typedef std::vector<PolyhedronV> PolyhedraV;
        typedef std::vector<PolyhedronH> PolyhedraH;
        
        using SplineType = nubs::NUBSTrajectory<3, 7>;
        using OptimizerType = nubs::NUBSOptimizer<3, 7, SplineType, 
                                                  nubs::QuadInvTimeMap, 
                                                  nubs::PolytopeSpatialMap<3>>;

    private:
        OptimizerType optimizer_;
        nubs::PolytopeSpatialMap<3> spatial_map_;
        nubs::QuadInvTimeMap time_map_;
        flatness::FlatnessMap flatmap_;

        Eigen::Matrix3d headPVA_;
        Eigen::Matrix3d tailPVA_;

        nubs::PolytopeSpatialMap<3>::PolyhedraV vPolytopes_;
        std::vector<Eigen::MatrixX4d> hPolytopes_;
        Eigen::Matrix3Xd shortPath_;

        Eigen::VectorXi pieceIdx_;
        Eigen::VectorXi vPolyIdx_;
        Eigen::VectorXi hPolyIdx_;

        int polyN_ = 0;
        int pieceN_ = 0;

        double smoothEps_ = 0.0;
        double timeWeight_ = 0.0;
        Eigen::VectorXd magnitudeBd_;
        Eigen::VectorXd penaltyWt_;
        Eigen::VectorXd physicalPm_;
        double allocSpeed_ = 0.0;

        lbfgs::lbfgs_parameter_t lbfgs_params_{};

        std::vector<double> ref_times_;
        Eigen::MatrixXd ref_waypoints_;

    private:
        // --------------------------------------------------------------------
        // 平滑 L1 惩罚
        // --------------------------------------------------------------------
        static inline bool smoothedL1(const double &x, const double &mu, double &f, double &df) {
            if (x < 0.0) return false;
            else if (x > mu) { f = x - 0.5 * mu; df = 1.0; return true; }
            else {
                const double xdmu = x / mu;
                const double sqrxdmu = xdmu * xdmu;
                const double mumxd2 = mu - 0.5 * x;
                f = mumxd2 * sqrxdmu * xdmu;
                df = sqrxdmu * ((-0.5) * xdmu + 3.0 * mumxd2 / mu);
                return true;
            }
        }

        // --------------------------------------------------------------------
        // L-BFGS 回调主函数
        // --------------------------------------------------------------------
        static inline double costFunctional(void *ptr, const Eigen::VectorXd &x, Eigen::VectorXd &g)
        {
            auto &obj = *(NUBS_SFC_Optimizer *)ptr;

            auto time_cost = [&](const Eigen::VectorXd &Ts, Eigen::VectorXd &grad) {
                grad.setConstant(Ts.size(), obj.timeWeight_);
                return obj.timeWeight_ * Ts.sum();
            };

            auto cp_cost = [&](const Eigen::MatrixXd& C, const Eigen::VectorXd& u, int p_deg, Eigen::MatrixXd* gdC) -> double {
                double cost = 0.0;
                if (gdC) gdC->setZero(C.rows(), 3);

                int N_c = C.rows();
                if (N_c < 4 || p_deg < 3) return 0.0;

                const double velSqrMax = obj.magnitudeBd_(0) * obj.magnitudeBd_(0);
                const double omgSqrMax = obj.magnitudeBd_(1) * obj.magnitudeBd_(1);
                const double thetaMax = obj.magnitudeBd_(2);
                const double thrustMean = 0.5 * (obj.magnitudeBd_(3) + obj.magnitudeBd_(4));
                const double thrustRadi = 0.5 * fabs(obj.magnitudeBd_(4) - obj.magnitudeBd_(3));
                const double thrustSqrRadi = thrustRadi * thrustRadi;

                // A. 空间多面体约束惩罚 (Order = 0)
                for (int i = 0; i < N_c; ++i) {
                    int sfc_idx;
                    if (i < p_deg) sfc_idx = 0;
                    else if (i >= N_c - p_deg) sfc_idx = obj.polyN_ - 1;
                    else {
                        // 将控制点粗略映射到最近的走廊 (简化映射)
                        double ratio = double(i - p_deg + 1) / (N_c - 2 * p_deg + 1);
                        sfc_idx = std::min((int)(ratio * obj.polyN_), obj.polyN_ - 1);
                    }

                    const Eigen::MatrixX4d& hpoly = obj.hPolytopes_[sfc_idx];
                    Eigen::Vector3d pt = C.row(i).transpose();
                    for (int k = 0; k < hpoly.rows(); ++k) {
                        Eigen::Vector3d n = hpoly.block<1, 3>(k, 0).transpose();
                        double d = hpoly(k, 3);
                        double dist = n.dot(pt) + d; // n^T * p + d <= 0
                        double p_pos, dp_pos;
                        if (smoothedL1(dist, obj.smoothEps_, p_pos, dp_pos)) {
                            cost += obj.penaltyWt_(0) * p_pos;
                            if (gdC) gdC->row(i) += obj.penaltyWt_(0) * dp_pos * n.transpose();
                        }
                    }
                }

                // B. 微分平坦动力学约束 (对控制点求导并送入 FlatnessMap)
                for (int i = 0; i < N_c - 3; ++i) {
                    // 计算局部差分节点跨度
                    double dt1_i   = u(i + p_deg + 1) - u(i + 1);
                    double dt1_ip1 = u(i + 1 + p_deg + 1) - u(i + 1 + 1);
                    double dt1_ip2 = u(i + 2 + p_deg + 1) - u(i + 2 + 1);

                    double dt2_i   = u(i + p_deg + 1) - u(i + 2);
                    double dt2_ip1 = u(i + 1 + p_deg + 1) - u(i + 1 + 2);

                    double dt3_i   = u(i + p_deg + 1) - u(i + 3);

                    if(dt1_i<1e-6 || dt1_ip1<1e-6 || dt1_ip2<1e-6 || dt2_i<1e-6 || dt2_ip1<1e-6 || dt3_i<1e-6) continue;

                    // B样条求导公式 -> 生成 V, A, J 控制点
                    Eigen::Vector3d V_i   = (p_deg / dt1_i)   * (C.row(i+1) - C.row(i)).transpose();
                    Eigen::Vector3d V_ip1 = (p_deg / dt1_ip1) * (C.row(i+2) - C.row(i+1)).transpose();
                    Eigen::Vector3d V_ip2 = (p_deg / dt1_ip2) * (C.row(i+3) - C.row(i+2)).transpose();

                    Eigen::Vector3d A_i   = ((p_deg-1) / dt2_i)   * (V_ip1 - V_i);
                    Eigen::Vector3d A_ip1 = ((p_deg-1) / dt2_ip1) * (V_ip2 - V_ip1);

                    Eigen::Vector3d J_i   = ((p_deg-2) / dt3_i)   * (A_ip1 - A_i);

                    // 代入 FlatnessMap 前向传播
                    double thr, cos_theta;
                    Eigen::Vector4d quat;
                    Eigen::Vector3d omg;
                    obj.flatmap_.forward(V_ip1, A_i, J_i, 0, 0, thr, quat, omg);

                    // 评估惩罚项
                    double violaVel = V_ip1.squaredNorm() - velSqrMax;
                    double violaOmg = omg.squaredNorm() - omgSqrMax;
                    cos_theta = 1.0 - 2.0 * (quat(1)*quat(1) + quat(2)*quat(2));
                    double violaTheta = acos(cos_theta) - thetaMax;
                    double violaThrust = (thr - thrustMean)*(thr - thrustMean) - thrustSqrRadi;

                    double p_v=0, dp_v=0, p_o=0, dp_o=0, p_t=0, dp_t=0, p_f=0, dp_f=0;
                    double pena = 0;

                    Eigen::Vector3d gradPos=Eigen::Vector3d::Zero(), gradVel=Eigen::Vector3d::Zero(), gradOmg=Eigen::Vector3d::Zero();
                    double gradThr = 0; Eigen::Vector4d gradQuat=Eigen::Vector4d::Zero();

                    if(smoothedL1(violaVel, obj.smoothEps_, p_v, dp_v)) {
                        gradVel += obj.penaltyWt_(1) * dp_v * 2.0 * V_ip1;
                        pena += obj.penaltyWt_(1) * p_v;
                    }
                    if(smoothedL1(violaOmg, obj.smoothEps_, p_o, dp_o)) {
                        gradOmg += obj.penaltyWt_(2) * dp_o * 2.0 * omg;
                        pena += obj.penaltyWt_(2) * p_o;
                    }
                    if(smoothedL1(violaTheta, obj.smoothEps_, p_t, dp_t)) {
                        gradQuat += obj.penaltyWt_(3) * dp_t / sqrt(1.0 - cos_theta*cos_theta) * 4.0 * Eigen::Vector4d(0, quat(1), quat(2), 0);
                        pena += obj.penaltyWt_(3) * p_t;
                    }
                    if(smoothedL1(violaThrust, obj.smoothEps_, p_f, dp_f)) {
                        gradThr += obj.penaltyWt_(4) * dp_f * 2.0 * (thr - thrustMean);
                        pena += obj.penaltyWt_(4) * p_f;
                    }

                    cost += pena;

                    // 若被惩罚，执行 FlatnessMap 反向链式求导 -> 映射回 C_i 控制点
                    if (gdC && pena > 0) {
                        Eigen::Vector3d gPos, gVel, gAcc, gJer;
                        double gPsi, gPsiD;
                        obj.flatmap_.backward(gradPos, gradVel, gradThr, gradQuat, gradOmg,
                                              gPos, gVel, gAcc, gJer, gPsi, gPsiD);

                        // 根据差分法则反向累加
                        Eigen::Vector3d dJ_dA_ip1 = ((p_deg-2) / dt3_i) * gJer;
                        Eigen::Vector3d dJ_dA_i   = -dJ_dA_ip1 + gAcc;

                        Eigen::Vector3d dJ_dV_ip2 = ((p_deg-1) / dt2_ip1) * dJ_dA_ip1;
                        Eigen::Vector3d dJ_dV_ip1 = -dJ_dV_ip2 + ((p_deg-1) / dt2_i) * dJ_dA_i + gVel;
                        Eigen::Vector3d dJ_dV_i   = -((p_deg-1) / dt2_i) * dJ_dA_i;

                        Eigen::Vector3d dJ_dC_ip3 = (p_deg / dt1_ip2) * dJ_dV_ip2;
                        Eigen::Vector3d dJ_dC_ip2 = -dJ_dC_ip3 + (p_deg / dt1_ip1) * dJ_dV_ip1;
                        Eigen::Vector3d dJ_dC_ip1 = -(p_deg / dt1_ip1) * dJ_dV_ip1 + (p_deg / dt1_i) * dJ_dV_i;
                        Eigen::Vector3d dJ_dC_i   = -(p_deg / dt1_i) * dJ_dV_i;

                        gdC->row(i+3) += dJ_dC_ip3.transpose();
                        gdC->row(i+2) += dJ_dC_ip2.transpose();
                        gdC->row(i+1) += dJ_dC_ip1.transpose();
                        gdC->row(i)   += dJ_dC_i.transpose();
                    }
                }
                return cost;
            };

            // 3. 运行 NUBSEvaluate
            double total_cost = obj.optimizer_.evaluate(x, g, time_cost, cp_cost);

            // 4. 容错处理
            if (!std::isfinite(total_cost) || !g.allFinite()) {
                g.setZero();
                return 1.0e20;
            }
            return total_cost;
        }

        static inline double costDistance(void *ptr,
                                          const Eigen::VectorXd &xi,
                                          Eigen::VectorXd &gradXi)
        {
            void **dataPtrs = (void **)ptr;
            const double &dEps = *((const double *)(dataPtrs[0]));
            const Eigen::Vector3d &ini = *((const Eigen::Vector3d *)(dataPtrs[1]));
            const Eigen::Vector3d &fin = *((const Eigen::Vector3d *)(dataPtrs[2]));
            const PolyhedraV &vPolys = *((PolyhedraV *)(dataPtrs[3]));

            double cost = 0.0;
            const int overlaps = vPolys.size() / 2;

            Eigen::Matrix3Xd gradP = Eigen::Matrix3Xd::Zero(3, overlaps);
            Eigen::Vector3d a, b, d;
            Eigen::VectorXd r;
            double smoothedDistance;
            for (int i = 0, j = 0, k = 0; i <= overlaps; i++, j += k)
            {
                a = i == 0 ? ini : b;
                if (i < overlaps)
                {
                    k = vPolys[2 * i + 1].cols();
                    Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
                    r = q.normalized().head(k - 1);
                    b = vPolys[2 * i + 1].rightCols(k - 1) * r.cwiseProduct(r) +
                        vPolys[2 * i + 1].col(0);
                }
                else
                {
                    b = fin;
                }

                d = b - a;
                smoothedDistance = sqrt(d.squaredNorm() + dEps);
                cost += smoothedDistance;

                if (i < overlaps)
                {
                    gradP.col(i) += d / smoothedDistance;
                }
                if (i > 0)
                {
                    gradP.col(i - 1) -= d / smoothedDistance;
                }
            }

            Eigen::VectorXd unitQ;
            double sqrNormQ, invNormQ, sqrNormViolation, c, dc;
            for (int i = 0, j = 0, k; i < overlaps; i++, j += k)
            {
                k = vPolys[2 * i + 1].cols();
                Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
                Eigen::Map<Eigen::VectorXd> gradQ(gradXi.data() + j, k);
                sqrNormQ = q.squaredNorm();
                invNormQ = 1.0 / sqrt(sqrNormQ);
                unitQ = q * invNormQ;
                gradQ.head(k - 1) = (vPolys[2 * i + 1].rightCols(k - 1).transpose() * gradP.col(i)).array() *
                                    unitQ.head(k - 1).array() * 2.0;
                gradQ(k - 1) = 0.0;
                gradQ = (gradQ - unitQ * unitQ.dot(gradQ)).eval() * invNormQ;

                sqrNormViolation = sqrNormQ - 1.0;
                if (sqrNormViolation > 0.0)
                {
                    c = sqrNormViolation * sqrNormViolation;
                    dc = 3.0 * c;
                    c *= sqrNormViolation;
                    cost += c;
                    gradQ += dc * 2.0 * q;
                }
            }

            return cost;
        }

        static inline void getShortestPath(const Eigen::Vector3d &ini,
                                           const Eigen::Vector3d &fin,
                                           const PolyhedraV &vPolys,
                                           const double &smoothD,
                                           Eigen::Matrix3Xd &path)
        {
            const int overlaps = vPolys.size() / 2;
            Eigen::VectorXi vSizes(overlaps);
            for (int i = 0; i < overlaps; i++)
            {
                vSizes(i) = vPolys[2 * i + 1].cols();
            }
            Eigen::VectorXd xi(vSizes.sum());
            for (int i = 0, j = 0; i < overlaps; i++)
            {
                xi.segment(j, vSizes(i)).setConstant(sqrt(1.0 / vSizes(i)));
                j += vSizes(i);
            }

            double minDistance;
            void *dataPtrs[4];
            dataPtrs[0] = (void *)(&smoothD);
            dataPtrs[1] = (void *)(&ini);
            dataPtrs[2] = (void *)(&fin);
            dataPtrs[3] = (void *)(&vPolys);
            lbfgs::lbfgs_parameter_t shortest_path_params;
            shortest_path_params.past = 3;
            shortest_path_params.delta = 1.0e-3;
            shortest_path_params.g_epsilon = 1.0e-5;

            lbfgs::lbfgs_optimize(xi,
                                  minDistance,
                                  &NUBS_SFC_Optimizer::costDistance,
                                  nullptr,
                                  nullptr,
                                  dataPtrs,
                                  shortest_path_params);

            path.resize(3, overlaps + 2);
            path.leftCols<1>() = ini;
            path.rightCols<1>() = fin;
            Eigen::VectorXd r;
            for (int i = 0, j = 0, k; i < overlaps; i++, j += k)
            {
                k = vPolys[2 * i + 1].cols();
                Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
                r = q.normalized().head(k - 1);
                path.col(i + 1) = vPolys[2 * i + 1].rightCols(k - 1) * r.cwiseProduct(r) +
                                  vPolys[2 * i + 1].col(0);
            }

            return;
        }

        static inline bool processCorridor(const PolyhedraH &hPs,
                                           PolyhedraV &vPs)
        {
            const int sizeCorridor = hPs.size() - 1;

            vPs.clear();
            vPs.reserve(2 * sizeCorridor + 1);

            int nv;
            PolyhedronH curIH;
            PolyhedronV curIV, curIOB;
            for (int i = 0; i < sizeCorridor; i++)
            {
                if (!geo_utils::enumerateVs(hPs[i], curIV))
                {
                    return false;
                }
                nv = curIV.cols();
                curIOB.resize(3, nv);
                curIOB.col(0) = curIV.col(0);
                curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
                vPs.push_back(curIOB);

                curIH.resize(hPs[i].rows() + hPs[i + 1].rows(), 4);
                curIH.topRows(hPs[i].rows()) = hPs[i];
                curIH.bottomRows(hPs[i + 1].rows()) = hPs[i + 1];
                if (!geo_utils::enumerateVs(curIH, curIV))
                {
                    return false;
                }
                nv = curIV.cols();
                curIOB.resize(3, nv);
                curIOB.col(0) = curIV.col(0);
                curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
                vPs.push_back(curIOB);
            }

            if (!geo_utils::enumerateVs(hPs.back(), curIV))
            {
                return false;
            }
            nv = curIV.cols();
            curIOB.resize(3, nv);
            curIOB.col(0) = curIV.col(0);
            curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
            vPs.push_back(curIOB);

            return true;
        }

        static inline void setInitial(const Eigen::Matrix3Xd &path,
                                      const double &speed,
                                      const Eigen::VectorXi &intervalNs,
                                      Eigen::Matrix3Xd &innerPoints,
                                      Eigen::VectorXd &timeAlloc)
        {
            const int sizeM = intervalNs.size();
            const int sizeN = intervalNs.sum();
            innerPoints.resize(3, sizeN - 1);
            timeAlloc.resize(sizeN);

            Eigen::Vector3d a, b, c;
            for (int i = 0, j = 0, k = 0, l; i < sizeM; i++)
            {
                l = intervalNs(i);
                a = path.col(i);
                b = path.col(i + 1);
                c = (b - a) / l;
                timeAlloc.segment(j, l).setConstant(c.norm() / speed);
                j += l;
                for (int m = 0; m < l; m++)
                {
                    if (i > 0 || m > 0)
                    {
                        innerPoints.col(k++) = a + c * m;
                    }
                }
            }
        }

    public:
        // --------------------------------------------------------------------
        // Setup 接口：完全对标 SplineSFCOptimizer
        // --------------------------------------------------------------------
        bool setup(const double &timeWeight,
                   const Eigen::Matrix3d &initialPVA,
                   const Eigen::Matrix3d &terminalPVA,
                   const std::vector<Eigen::MatrixX4d> &safeCorridor,
                   const double &lengthPerPiece,
                   const double &smoothingFactor,
                   const Eigen::VectorXd &magnitudeBounds,
                   const Eigen::VectorXd &penaltyWeights,
                   const Eigen::VectorXd &physicalParams)
        {
            timeWeight_ = timeWeight;
            headPVA_ = initialPVA;
            tailPVA_ = terminalPVA;
            hPolytopes_ = safeCorridor;
            for (size_t i = 0; i < hPolytopes_.size(); i++)
            {
                const Eigen::ArrayXd norms =
                    hPolytopes_[i].leftCols<3>().rowwise().norm();
                hPolytopes_[i].array().colwise() /= norms;
            }
            if (!processCorridor(hPolytopes_, vPolytopes_))
            {
                return false;
            }

            polyN_ = hPolytopes_.size();
            smoothEps_ = smoothingFactor;
            magnitudeBd_ = magnitudeBounds;
            penaltyWt_ = penaltyWeights;
            physicalPm_ = physicalParams;
            allocSpeed_ = magnitudeBd_(0) * 3.0;

            getShortestPath(headPVA_.col(0), tailPVA_.col(0),
                            vPolytopes_, smoothEps_, shortPath_);
            const Eigen::Matrix3Xd deltas = shortPath_.rightCols(polyN_) - shortPath_.leftCols(polyN_);
            pieceIdx_ = (deltas.colwise().norm() / lengthPerPiece).cast<int>().transpose();
            pieceIdx_.array() += 1;
            pieceN_ = pieceIdx_.sum();

            vPolyIdx_.resize(pieceN_ - 1);
            hPolyIdx_.resize(pieceN_);
            for (int i = 0, j = 0, k; i < polyN_; i++)
            {
                k = pieceIdx_(i);
                for (int l = 0; l < k; l++, j++)
                {
                    if (l < k - 1)
                    {
                        vPolyIdx_(j) = 2 * i;
                    }
                    else if (i < polyN_ - 1)
                    {
                        vPolyIdx_(j) = 2 * i + 1;
                    }
                    hPolyIdx_(j) = i;
                }
            }

            
            spatial_map_.reset(&vPolytopes_, &vPolyIdx_, pieceN_);
            optimizer_.setSpatialMap(spatial_map_);
            optimizer_.setTimeMap(time_map_);
            optimizer_.setEnergyWeights(1.0);

            flatmap_.reset(physicalParams(0), physicalParams(1), physicalParams(2),
                           physicalParams(3), physicalParams(4), physicalParams(5));

           
            Eigen::Matrix3Xd innerPoints;
            Eigen::VectorXd timeAlloc;
            setInitial(shortPath_, allocSpeed_, pieceIdx_, innerPoints, timeAlloc);

            Eigen::MatrixXd p_inner = innerPoints.transpose();
            std::vector<double> T_init(timeAlloc.data(), timeAlloc.data() + timeAlloc.size());

            return optimizer_.setInitState(T_init, p_inner, headPVA_.transpose(), tailPVA_.transpose());
        }

        double optimize(SplineType &spline, const double &relCostTol)
        {
            Eigen::VectorXd x = optimizer_.generateInitialGuess();

            double minCostFunctional = 0.0;
            lbfgs_params_.mem_size = 256;
            lbfgs_params_.past = 3;
            lbfgs_params_.min_step = 1.0e-32;
            lbfgs_params_.g_epsilon = 0.0;
            lbfgs_params_.delta = relCostTol;

            const int ret = lbfgs::lbfgs_optimize(x, minCostFunctional,
                                                  &NUBS_SFC_Optimizer::costFunctional,
                                                  nullptr, nullptr, this, lbfgs_params_);

            if (ret >= 0) {
                const SplineType *spline_ptr = optimizer_.getOptimalSpline();
                if (spline_ptr) spline = *spline_ptr;
            } else {
                spline = SplineType();
                minCostFunctional = INFINITY;
                std::cout << "NUBS Optimization Failed: " << lbfgs::lbfgs_strerror(ret) << std::endl;
            }

            return minCostFunctional;
        }
    };
}
#endif