#ifndef LINEAR_TIME_COST_HPP
#define LINEAR_TIME_COST_HPP

#include<vector>
#include<Eigen/Eigen>

namespace gcopter
{
    struct NUBSTimeCost
    {
        double weight = 1.0;

        double operator()(const std::vector<double> &T, Eigen::VectorXd &gdT) const
        {
            double cost = 0.0;
            gdT.setZero(T.size());
            for (size_t i = 0; i < T.size(); ++i)
            {
                cost += weight * T[i];
                gdT(i) = weight;
            }
            return cost;
        }
    };

};

#endif