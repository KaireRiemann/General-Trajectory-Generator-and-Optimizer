#ifndef SFC_COMMON_TYPES_HPP
#define SFC_COMMON_TYPES_HPP

#include <vector>
#include <Eigen/Eigen>

namespace gcopter
{
    template<int Dim>
    struct SFCCommonTypes
    {
        using PolyhedronV = Eigen::Matrix<double,Dim,-1>;
        using PolyhedronH = Eigen::Matrix<double,Dim + 1, -1>;
        using PolyhedraV = std::vector<PolyhedronV>;
        using PolyhedraH = std::vector<PolyhedronH>;
    };
    
}

#endif