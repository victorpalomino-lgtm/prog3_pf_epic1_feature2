//
// Created by User on 1/05/2026.
//

#ifndef PF_EPIC1_FICTURE1_NN_OPS_H
#define PF_EPIC1_FICTURE1_NN_OPS_H
#pragma once
#include <stdexcept>
#include "utec/algebra/shape.h"
#include "utec/algebra/tensor_backend.h"

namespace utec::tf {

enum class Padding { Valid };


struct Strides {
    int h;
    int w;

};


namespace ops {

//Flatten Batch
template <typename T>
Tensor<T> flatten_batch(const Tensor<T>& x) {
    if (x.rank() < 2) {
        throw std::invalid_argument("flatten_batch requiere un rank >= 2");
    }

    int batch_size= x.shape()[0];

    int remaining_elements= x.numel()/ batch_size;

    return x.reshape(Shape{batch_size, remaining_elements});

}


//Conv2D con validaciones
template <typename T>
Tensor<T> conv2d(const Tensor<T>& input, const Tensor<T>& kernel, Strides strides, Padding padding) {
    if (strides.h<=0 || strides.w<=0) {
        throw std::invalid_argument("stride invalido");
    }


    if (input.rank()!=4 || kernel.rank()!=4) {
        throw std::invalid_argument("rank invalido para conv2d (debe ser 4)");
    }

    int batch= input.shape()[0];
    int in_h= input.shape()[1];

    int in_w= input.shape()[2];

    int in_c= input.shape()[3];


    int k_h= kernel.shape()[0];
    int k_w= kernel.shape()[1];

    int k_in_c= kernel.shape()[2];

    int out_c= kernel.shape()[3];

    if (in_c!= k_in_c) {
        throw std::invalid_argument("canales incompatibles entre input y kernel");
    }


    if (k_h>in_h || k_w>in_w) {
        throw std::invalid_argument("kernel mas grande que la entrada");
    }

    int out_h= (in_h- k_h)/ strides.h+ 1;

    int out_w= (in_w- k_w)/ strides.w+ 1;

    auto out= Tensor<T>::zeros(Shape{batch, out_h, out_w, out_c});

    for (int b = 0; b < batch; ++b) {
        for (int oh = 0; oh < out_h; ++oh) {
            for (int ow = 0; ow < out_w; ++ow) {

                for (int oc = 0; oc < out_c; ++oc) {
                    T sum= 0;
                    int in_start_h= oh*strides.h;

                    int in_start_w= ow*strides.w;

                    for (int kh = 0; kh < k_h; ++kh) {
                        for (int kw = 0; kw < k_w; ++kw) {
                            for (int ic = 0; ic < in_c; ++ic) {

                                sum+= input(b, in_start_h+ kh, in_start_w+ kw, ic) *kernel(kh, kw, ic, oc);
                            }
                        }
                    }

                    out(b, oh, ow, oc)= sum;
                }
            }
        }
    }
    return out;
}

}
}

#endif //PF_EPIC1_FICTURE1_NN_OPS_H