#ifndef NUBS_OPT_UTILS_HPP
#define NUBS_OPT_UTILS_HPP

#include <Eigen/Eigen>
#include <vector>

namespace nubs 
{
    inline bool smoothedL1(const double &x, const double &mu, double &f, double &df) {
        if (x < 0.0) {
            return false;
        } else if (x > mu) {
            f = x - 0.5 * mu;
            df = 1.0;
            return true;
        } else {
            const double xdmu = x / mu;
            const double sqrxdmu = xdmu * xdmu;
            const double mumxd2 = mu - 0.5 * x;
            f = mumxd2 * sqrxdmu * xdmu;
            df = sqrxdmu * ((-0.5) * xdmu + 3.0 * mumxd2 / mu);
            return true;
        }
    }

    struct LinearTimeCost 
    {
        double weight = 0.0;
        double operator()(const Eigen::VectorXd &Ts, Eigen::VectorXd &grad) const 
        {
            double cost = 0.0;
            grad.setZero(Ts.size());
            for (int i = 0; i < Ts.size(); ++i) {
                cost += weight * Ts(i);
                grad(i) += weight;
            }
            return cost;
        }
    };
}
#endif