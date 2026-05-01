//
// Created by User on 1/05/2026.
//

#ifndef PF_EPIC1_FICTURE1_TENSOR_OPS_H
#define PF_EPIC1_FICTURE1_TENSOR_OPS_H

#pragma once
#include <stdexcept>
#include "shape.h"
#include "tensor_backend.h"

namespace utec::tf::algebra {

    //Multiplicacion elemento a elemento
    template <typename T>
    Tensor<T> multiply(const Tensor<T>& a, const Tensor<T>& b) {
        return a*b;
    }

    //Transpose2D
    template <typename T>
    Tensor<T> transpose2d(const Tensor<T>& m) {
        if (m.rank()!= 2) {
            throw std::invalid_argument("transpose2d solo acepta tensores de rank 2");
        }

        int rows= m.shape()[0];
        int cols= m.shape()[1];

        auto out= Tensor<T>::zeros(Shape{cols, rows});

        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                //Usamos operator() que ya tiene la lógica del flat_index
                out(j, i)= m(i, j);
            }
        }
        return out;
    }

    //MatMul con validaciones
    template <typename T>
    Tensor<T> matmul(const Tensor<T>& a, const Tensor<T>& b) {
        if (a.rank()!= 2 || b.rank()!= 2) {
            throw std::invalid_argument("matmul requiere tensores de rank 2");
        }

        int m= a.shape()[0];
        int k_a= a.shape()[1];
        int k_b= b.shape()[0];
        int n= b.shape()[1];

        if (k_a!=k_b) {
            throw std::invalid_argument("dimensiones internas incompatibles para matmul");
        }

        auto c= Tensor<T>::zeros(Shape{m, n});

        for (int i = 0;i < m; ++i) {
            for (int j = 0;j < n; ++j) {
                T sum= 0;
                for (int k = 0;k < k_a; ++k) {
                    sum+= a(i, k) *b(k, j);
                }
                c(i, j)= sum;
            }
        }
        return c;
    }

}
#endif //PF_EPIC1_FICTURE1_TENSOR_OPS_H