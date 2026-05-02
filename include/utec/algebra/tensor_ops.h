#ifndef PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_ALGEBRA_TENSOR_OPS_H
#define PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_ALGEBRA_TENSOR_OPS_H

#include <stdexcept>
#include "shape.h"
#include "tensor_backend.h"

//ojo: todo va en utec::tf::ops porque los tests lo buscan ahi
namespace utec::tf::ops {

    //multiply elemento a elemento, delega al operator* del tensor
    template <typename T>
    Tensor<T> multiply(const Tensor<T>& a, const Tensor<T>& b) {
        return a * b;
    }


    //transponer una matriz 2D
    template <typename T>
    Tensor<T> transpose2d(const Tensor<T>& m) {
        if (m.rank()!= 2) {
            throw std::invalid_argument("transpose2d solo acepta tensores de rank 2");
        }

        int filas= m.shape()[0];
        int cols = m.shape()[1];

        auto out= Tensor<T>::zeros(Shape{cols, filas});

        for (int i = 0; i < filas; ++i) {
            for (int j = 0; j < cols; ++j) {
                out(j, i)= m(i, j);
            }
        }
        return out;
    }


    // multiplicacion de matrices (m x k) * (k x n) = (m x n)
    template <typename T>
    Tensor<T> matmul(const Tensor<T>& a, const Tensor<T>& b) {
        if (a.rank()!=2 || b.rank()!=2) {
            throw std::invalid_argument("matmul requiere tensores de rank 2");
        }
        int m= a.shape()[0];
        int k_a= a.shape()[1];
        int k_b= b.shape()[0];
        int n= b.shape()[1];

        if (k_a!= k_b) {
            throw std::invalid_argument("dimensiones internas incompatibles para matmul");
        }

        auto c= Tensor<T>::zeros(Shape{m, n});

        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                T suma = 0;
                for (int k = 0; k < k_a; ++k) {
                    suma += a(i, k) * b(k, j);
                }

                c(i, j)= suma;
            }
        }
        return c;
    }

}

#endif //PROG3_PF_EPIC1_FEATURE2_V2026_1_UTEC_ALGEBRA_TENSOR_OPS_H